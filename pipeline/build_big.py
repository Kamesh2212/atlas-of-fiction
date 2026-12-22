"""Step 1: all CMU fiction books (~8k). Chunked hybrid similarity -> sparse graph -> Leiden -> <out>/data.json
Run from the repo root: python pipeline/build_big.py [--config c.json] [--out build] [--no-layout]
Writes <out>/data.json (see design/SCHEMA.md) and <out>/metrics.json.
Tunables are in pipeline/config.py; embeddings are cached in pipeline/cache/<model>/."""
import argparse, json, random, re, sys, time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, scipy.sparse as sp
import igraph as ig, leidenalg as la
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(HERE))
import communities
from config import Config, load_config
from motifs import motif_tags
from taxonomy import (parse_genres_cell, extract_tags, clean_text, classify_genres, hier_lc,
                      build_tertiary_to_primary_map as build_t2p, choose_dominant_primary as choose_dom)

DATA = REPO / "data" / "fiction_only_books.csv"
CACHE = HERE / "cache"
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


def load(cfg):
    """Filtered, de-duplicated books plus their genre tags, dominant genre and input texts."""
    df = pd.read_csv(DATA).dropna(subset=["Title", "Plot_Summary", "Genres"]).copy()
    df["wc"] = df.Plot_Summary.astype(str).str.split().str.len()
    df = df[df.wc >= cfg.min_words]
    df["tk"] = df.Title.astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df["ak"] = df.Author.fillna("").astype(str).str.lower().str.strip()
    df = df.drop_duplicates(["tk", "ak"]).reset_index(drop=True)
    df["year"] = pd.to_numeric(df.Pub_Date.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    log("books", len(df))

    gsets = df.Genres.map(parse_genres_cell)
    prim, _, tert = zip(*gsets.map(classify_genres))
    t2p = build_t2p(hier_lc)
    dom = [choose_dom(p, ", ".join(t), t2p)[0] for p, t in zip(prim, tert)]
    tags = [sorted(t) for t in tert]
    texts = (df.Title.astype(str) + ". " + df.Plot_Summary.astype(str).str.slice(0, cfg.max_chars)).map(clean_text).tolist()
    return df, tags, dom, texts


def _cache_path(n, cfg):
    """pipeline/cache/<model>/ file for n books: one per mode (and per window/stride, or non-default max_chars)."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", cfg.model)
    if cfg.embed_mode == "chunked":
        tail = f"_chunked_w{cfg.embed_window}s{cfg.embed_stride}"
    else:
        tail = "" if cfg.max_chars == Config.max_chars else f"_c{cfg.max_chars}"
    return CACHE / slug / f"emb_{n}{tail}.npy"


def _windows(tokenizer, text, size, stride):
    """text cut into substrings of `size` tokens whose starts are `stride` tokens apart."""
    offs = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
    if len(offs) <= size:
        return [text]
    out = []
    for s in range(0, len(offs), stride):
        out.append(text[offs[s][0]:offs[min(s + size, len(offs)) - 1][1]])
        if s + size >= len(offs):
            break
    return out


def _encode_chunked(model, texts, cfg):
    """Mean of the window embeddings of each text, re-normalised; also the number of windows."""
    size = min(cfg.embed_window, model.max_seq_length) - model.tokenizer.num_special_tokens_to_add()
    parts = [_windows(model.tokenizer, t, size, min(cfg.embed_stride, size)) for t in texts]
    owner = np.repeat(np.arange(len(texts)), [len(p) for p in parts])
    log("windows", len(owner))
    W = model.encode([w for p in parts for w in p], batch_size=cfg.batch_size, normalize_embeddings=True,
                     show_progress_bar=True).astype(np.float32)
    E = np.zeros((len(texts), W.shape[1]), np.float32)
    np.add.at(E, owner, W)
    return normalize(E).astype(np.float32), len(owner)


def _peak_ram_mb():
    """Peak memory of this process so far."""
    if sys.platform == "win32":
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2**20)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10))


def embed_info(n, cfg):
    """Encode time and peak memory recorded when the cached embeddings were built (None if not recorded)."""
    path = _cache_path(n, cfg).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def embed(texts, cfg):
    """Normalised embeddings, cached per model and mode."""
    path = _cache_path(len(texts), cfg)
    if path.exists():
        E = np.load(path)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(cfg.model, trust_remote_code=False)
        start = time.time()
        if cfg.embed_mode == "chunked":
            full = load(replace(cfg, max_chars=10**9))[3]           # same books, summaries not cut at max_chars
            assert len(full) == len(texts)
            E, windows = _encode_chunked(model, full, cfg)
        else:
            E = model.encode(texts, batch_size=cfg.batch_size, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float32)
            windows = len(texts)
        info = dict(encode_seconds=round(time.time() - start, 1), peak_ram_mb=_peak_ram_mb(),
                    device=str(model.device), windows=windows, batch_size=cfg.batch_size)
        if model.device.type == "cuda":
            import torch
            info["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, E)
        path.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
        log("encoded", info)
    log("embeddings", E.shape)
    return E


def plot_weight(df, tags, cfg):
    """a per book: the share of the score that comes from the plot text."""
    ntag = np.array([len(t) for t in tags])
    return np.where(ntag == 0, cfg.a_no_tags,
                    np.where(df.wc.values < cfg.short_words, cfg.a_short, cfg.a_default)).astype(np.float32)


def _features(df, tags, texts, E, cfg):
    """Per-book signals used by the similarity score, and the cosine rescale range."""
    N = len(df)
    vocab = {t: i for i, t in enumerate(sorted({t for ts in tags for t in ts}))}
    rows, cols = zip(*[(i, vocab[t]) for i, ts in enumerate(tags) for t in ts]) if vocab else ([], [])
    Xg = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, len(vocab)))
    Xg = normalize(TfidfTransformer(sublinear_tf=True).fit_transform(Xg)).astype(np.float32)   # IDF-weighted genre cosine
    mt = motif_tags(texts, cfg); mv = {m: i for i, m in enumerate(cfg.motifs)}
    r2, c2 = zip(*[(i, mv[m]) for i, ms in enumerate(mt) for m in ms]) if any(mt) else ([], [])
    Xm = sp.csr_matrix((np.ones(len(r2), np.float32), (r2, c2)), shape=(N, len(mv))); msz = np.asarray(Xm.sum(1)).ravel()
    era = np.full(N, -1)
    for k, (lo, hi) in enumerate(cfg.eras): era[(df.year >= lo) & (df.year < hi)] = k
    yr = pd.to_numeric(df.year, errors="coerce").to_numpy(np.float32)
    yr[yr <= 0] = np.nan                       # year 0 / NaN = missing
    auth = df.ak.values

    # cosine rescale from a random sample (robust to near-duplicate outliers)
    rng = np.random.default_rng(cfg.cos_seed)
    ii, jj = rng.integers(0, N, cfg.cos_samples), rng.integers(0, N, cfg.cos_samples)
    smp = np.concatenate([np.einsum("ij,ij->i", E[i], E[j])           # in parts: E[ii] at once can take 12 GB
                          for i, j in zip(np.array_split(ii, 30), np.array_split(jj, 30))])[ii != jj]
    lo, hi = np.percentile(smp, cfg.cos_percentiles)
    log("cos range", round(lo, 3), round(hi, 3))
    return SimpleNamespace(N=N, vocab=vocab, Xg=Xg, Xm=Xm, msz=msz, era=era, year=yr, auth=auth, a_item=plot_weight(df, tags, cfg), lo=lo, hi=hi)


def _score(f, cfg, a, b, cos, G, inter, parts=False):
    """S for books a vs b, given their raw cosine, genre cosine and shared-motif count.
    a and b are index arrays that broadcast together: a block (rows, 1) x (1, N), or two lists of pairs.
    With parts=True returns the five contributions to S instead (plot, genre, motif, era, author); they sum to S."""
    cos = np.clip((cos - f.lo) / (f.hi - f.lo), 0, 1)
    uni = f.msz[a] + f.msz[b] - inter
    M = np.divide(inter, uni, out=np.zeros_like(inter), where=uni > 0)
    if cfg.era_mode == "kernel":
        Er = np.nan_to_num(np.exp(-(((f.year[a] - f.year[b]) / cfg.era_sigma) ** 2)), nan=0.0).astype(np.float32)  # NaN year -> 0
    else:
        Er = ((f.era[a] == f.era[b]) & (f.era[a] >= 0)).astype(np.float32)
    Jf = cfg.genre_weight * G + cfg.motif_weight * M + cfg.era_weight * Er
    ap = (f.a_item[a] + f.a_item[b]) / 2
    bonus = cfg.author_bonus * ((f.auth[a] == f.auth[b]) & (f.auth[a] != ""))
    if parts:
        return np.stack([ap * cos, (1 - ap) * cfg.genre_weight * G, (1 - ap) * cfg.motif_weight * M,
                         (1 - ap) * cfg.era_weight * Er, bonus], -1)
    return ap * cos + (1 - ap) * Jf + bonus


def similarity(df, tags, texts, E, cfg, f=None):
    """Top k_neigh neighbours and scores per book; also the genre-tag vocabulary. f: _features() output, if at hand."""
    f = f or _features(df, tags, texts, E, cfg)
    N, K = f.N, cfg.k_neigh
    topi = np.zeros((N, K), np.int32); tops = np.zeros((N, K), np.float32)
    for s in range(0, N, cfg.block):
        e = min(N, s + cfg.block)
        S = _score(f, cfg, np.arange(s, e)[:, None], np.arange(N)[None, :],
                   E[s:e] @ E.T, (f.Xg[s:e] @ f.Xg.T).toarray(), (f.Xm[s:e] @ f.Xm.T).toarray())
        S[np.arange(e - s), np.arange(s, e)] = -1
        idx = np.argpartition(-S, K, axis=1)[:, :K]
        sv = np.take_along_axis(S, idx, 1); o = np.argsort(-sv, 1)
        topi[s:e] = np.take_along_axis(idx, o, 1); tops[s:e] = np.take_along_axis(sv, o, 1)
        log("similarity rows", e)
    return topi, tops, f.vocab


def pair_scores(df, tags, texts, E, cfg, a, b, parts=False, f=None):
    """S for the book pairs (a[i], b[i]) (row indices), by the same formula as similarity().
    With parts=True an (n, 5) array of the contributions (plot, genre, motif, era, author) instead."""
    f = f or _features(df, tags, texts, E, cfg)
    a, b = np.asarray(a, np.intp), np.asarray(b, np.intp)
    return _score(f, cfg, a, b, np.einsum("ij,ij->i", E[a], E[b]),
                  np.asarray(f.Xg[a].multiply(f.Xg[b]).sum(1)).ravel(),
                  np.asarray(f.Xm[a].multiply(f.Xm[b]).sum(1)).ravel(), parts)


def split_weights(parts, total):
    """(n, 5) contributions -> ints (x100) that add up to the int `total` (largest-remainder rounding)."""
    x = np.maximum(parts, 0) * 100
    out = np.floor(x).astype(int)
    rem = np.clip(np.asarray(total) - out.sum(1), 0, x.shape[1])
    frac = x - out
    rank = np.argsort(np.argsort(-frac, axis=1, kind="stable"), axis=1)
    return out + (rank < rem[:, None])


def components(df, tags, texts, E, cfg, topi, tops, E_list, W):
    """Five-part split (ints x100, adding up to the exported score) of every edge and of every top-similar entry.
    Returns (edge parts (n_edges, 5), similar parts (N, top_similar, 5)). Only the exported pairs are recomputed."""
    ea, eb = np.array(E_list, np.intp).T
    K = cfg.top_similar; si = np.repeat(np.arange(len(topi)), K); sj = topi[:, :K].ravel()
    P = pair_scores(df, tags, texts, E, cfg, np.r_[ea, si], np.r_[eb, sj], parts=True)
    tot = np.r_[np.rint(np.asarray(W) * 100), np.rint(tops[:, :K].ravel() * 100)].astype(int)
    out = split_weights(P, tot); n = len(ea)
    return out[:n], out[n:].reshape(len(topi), K, 5)


def build_graph(topi, tops, cfg):
    """Mutual k_keep-NN edges plus each book's best neighbour."""
    N, k = len(topi), cfg.k_keep
    nb = topi[:, :k]
    isnb = sp.csr_matrix((np.ones(N * k, np.int8), (np.repeat(np.arange(N), k), nb.ravel())), shape=(N, N))
    mutual = isnb.multiply(isnb.T).tocoo()
    edges = {(min(a, b), max(a, b)) for a, b in zip(mutual.row, mutual.col) if a != b}
    for i in range(N): edges.add((min(i, topi[i, 0]), max(i, topi[i, 0])))
    E_list = sorted(edges); W = []
    for a, b in E_list:
        pos = np.where(topi[a] == b)[0]
        W.append(float(tops[a, pos[0]]) if len(pos) else float(tops[b, np.where(topi[b] == a)[0][0]]))
    g = ig.Graph(n=N, edges=E_list, directed=False); g.es["weight"] = W
    log("graph edges", g.ecount(), "components", len(g.connected_components()))
    return g, E_list, W


def _leiden(g, res, seed):
    return la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=res, seed=seed)


def _consensus(g, res, block, cfg):
    """One consensus partition and the runs behind it. Each block uses its own seeds (after the ari_seeds range)."""
    first = cfg.ari_seeds + block * cfg.consensus_runs
    runs = np.array([_leiden(g, res, first + s).membership for s in range(cfg.consensus_runs)])
    a, b = np.array(g.get_edgelist()).T
    h = g.copy(); h.es["weight"] = (runs[:, a] == runs[:, b]).mean(0).tolist()      # share of runs joining the ends
    return np.array(_leiden(h, res, cfg.seed + block).membership), runs


def _confidence(memb, runs):
    """Per book, the share of runs (int 0-100) that put it in the run community best overlapping (Jaccard)
    its community in memb."""
    N = len(memb); final = np.unique(memb, return_inverse=True)[1]; size_f = np.bincount(final)
    hits = np.zeros(N)
    for run in runs:
        run = np.unique(run, return_inverse=True)[1]; size_r = np.bincount(run)
        both = sp.csr_matrix((np.ones(N), (final, run)), shape=(len(size_f), len(size_r))).tocoo()   # overlap counts
        jac = both.data / (size_f[both.row] + size_r[both.col] - both.data)
        best = np.asarray(sp.csr_matrix((jac, (both.row, both.col)), shape=both.shape).argmax(1)).ravel()
        hits += run == best[final]
    return np.rint(100 * hits / len(runs)).astype(int)


def cluster(g, cfg):
    """Leiden over the resolution grid; returns membership (0 = largest), modularity, ARI, resolution and sweep.
    With cfg.consensus the membership is the consensus partition at the resolution the sweep chose.
    Per-book confidence (and consensus_ari) are left on the graph, as g["conf"], for metrics()."""
    N = g.vcount()
    leiden = lambda res, seed: _leiden(g, res, seed)
    best = None; sweep = []
    for res in cfg.resolutions:
        p = leiden(res, cfg.seed)
        sz = sorted((len(c) for c in p), reverse=True); mod = g.modularity(p.membership, weights="weight")
        big = sum(s >= cfg.big_cluster for s in sz)
        ok = big >= cfg.min_big_clusters and sz[0] <= cfg.max_top_share * N
        sweep.append(dict(res=res, k=len(sz), big=big, mod=round(mod, 3), top=sz[0]))
        if ok and (best is None or mod > best[0]): best = (mod, res, p.membership)
    log("sweep", sweep)
    if best is None:
        p = leiden(cfg.fallback_resolution, cfg.seed)
        best = (g.modularity(p.membership, weights="weight"), cfg.fallback_resolution, p.membership)
    mod, res, memb = best; memb = np.array(memb)
    plain = [leiden(res, s).membership for s in range(cfg.ari_seeds)]
    if cfg.consensus:
        memb, runs = _consensus(g, res, 0, cfg)
        mod = g.modularity(memb.tolist(), weights="weight")      # on the similarity weights, comparable with off
        others = [_consensus(g, res, b, cfg)[0] for b in range(1, cfg.consensus_checks)]
        parts = [memb] + others
        g["consensus_ari"] = float(np.mean([adjusted_rand_score(p, q) for i, p in enumerate(parts) for q in parts[i + 1:]]))
        top = int(np.bincount(memb).max())
        log("consensus ARI", round(g["consensus_ari"], 3), "largest", top,
            "" if top <= cfg.max_top_share * N else "(over max_top_share)")
    else:
        runs = plain
    ari = float(np.mean([adjusted_rand_score(memb, p) for p in plain]))
    g["conf"] = _confidence(memb, runs)
    log("confidence percentiles 10/25/50/75/90", np.percentile(g["conf"], [10, 25, 50, 75, 90]).tolist())
    # re-number clusters by size
    remap = {c: i for i, (c, _) in enumerate(Counter(memb).most_common())}; memb = np.array([remap[c] for c in memb])
    log("clusters", len(remap), "modularity", round(mod, 3), "ARI", round(ari, 3), "res", res)
    return memb, mod, ari, res, sweep


def metrics(g, memb, mod, ari, tags, dom, cfg):
    """Per-book degree, bridge score and betweenness; cluster names; headline stats."""
    N, K = g.vcount(), len(set(memb))
    deg = np.array(g.degree())
    btw = np.array(g.betweenness(directed=False)); btw = btw / max(btw.max(), 1)
    neigh = g.get_adjlist(); bridge = np.zeros(N)
    for i in range(N):
        if neigh[i]:
            c = Counter(memb[j] for j in neigh[i]); d = len(neigh[i]); bridge[i] = 1 - sum((v / d) ** 2 for v in c.values())
    dom = np.array(dom, dtype=object)
    pur = float(np.mean([Counter(dom[memb == c]).most_common(1)[0][1] / (memb == c).sum() for c in range(K)]))

    # cluster names: distinctive genre tags (count * idf)
    dfreq = Counter(t for ts in tags for t in set(ts)); names = []
    generic = set(cfg.generic_tags)
    for c in range(K):
        cnt = Counter(t for i in np.where(memb == c)[0] for t in set(tags[i]) if t not in generic)
        sc = sorted(((v * np.log(N / (1 + dfreq[t])), t) for t, v in cnt.items() if v >= cfg.name_min_count),
                    reverse=True)[:cfg.name_terms]
        names.append(", ".join(t for _, t in sc) or "mixed")

    stats = dict(N=N, edges=g.ecount(), clusters=K, modularity=round(mod, 3), ari=round(ari, 3), purity=round(pur, 3))
    if "consensus_ari" in g.attributes():
        stats["consensus_ari"] = round(g["consensus_ari"], 3)
    return dict(deg=deg, bridge=bridge, btw=btw, names=names, stats=stats, conf=g["conf"])


def layout(g, cfg):
    """Seeded 3D DrL layout."""
    log("layout (DrL 3D)...")
    ig.set_random_number_generator(random.Random(cfg.layout_seed))
    pos = np.array(g.layout_drl(weights="weight", dim=3).coords, dtype=np.float32)
    ig.set_random_number_generator(random)          # back to igraph's default source
    pos -= np.median(pos, 0); pos *= cfg.layout_radius / np.percentile(np.linalg.norm(pos, axis=1), cfg.radius_percentile)
    log("layout done")
    return pos


def export(path, df, tags, vocab, topi, tops, E_list, W, memb, m, pos, cfg, comp=None):
    """Write data.json; the field order is documented in design/SCHEMA.md. comp = components() output, optional."""
    ecomp, scomp = comp if comp is not None else (None, None)
    tag_list = sorted(vocab, key=vocab.get); tmap = {t: i for i, t in enumerate(tag_list)}
    clusters = []
    centre = lambda idx: [round(float(v), 1) for v in np.median(pos[idx], 0)]
    sub = m.get("sub")                  # sub-communities and central books: only with communities.name_all()
    for c, name in enumerate(m["names"]):
        idx = np.where(memb == c)[0]
        clusters.append(dict(id=c, name=name, size=int(len(idx)), c=centre(idx)))
        if sub is not None:
            clusters[c]["central"] = m["central"][c]
            if c in m["subs"]:
                clusters[c]["subs"] = [dict(id=s, name=p["name"], size=p["size"], c=centre(idx[sub[idx] == s]), central=p["central"])
                                       for s, p in enumerate(m["subs"][c])]
    nodes = []
    for i in range(len(df)):
        yr = 0 if pd.isna(df.year[i]) else int(df.year[i])
        nodes.append([str(df.Title[i]).strip(), "" if pd.isna(df.Author[i]) else str(df.Author[i]).strip(), yr,
                      [tmap[t] for t in tags[i][:cfg.max_tags]], int(memb[i]), int(m["deg"][i]),
                      round(float(m["bridge"][i]), 2), round(float(m["btw"][i]), 3),
                      [round(float(v), 1) for v in pos[i]],
                      [[int(j), int(round(float(s) * 100))] + ([] if scomp is None else scomp[i, r].tolist())
                       for r, (j, s) in enumerate(zip(topi[i, :cfg.top_similar], tops[i, :cfg.top_similar]))],
                      int(df.Wikipedia_ID[i]), int(m["conf"][i])] + ([] if sub is None else [int(sub[i])]))
    payload = dict(schema=2, tags=tag_list, clusters=clusters, nodes=nodes,
                   edges=[[int(a), int(b), int(round(w * 100))] + ([] if ecomp is None else ecomp[k].tolist())
                          for k, ((a, b), w) in enumerate(zip(E_list, W))], stats=m["stats"])
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log("wrote", path, f"{path.stat().st_size/1e6:.1f} MB", m["stats"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="JSON file overriding fields of pipeline/config.py")
    ap.add_argument("--out", type=Path, default=REPO / "build", help="output folder (default: build/)")
    ap.add_argument("--no-layout", action="store_true", help="skip the 3D layout; all positions are 0")
    args = ap.parse_args()
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    df, tags, dom, texts = load(cfg)
    E = embed(texts, cfg)
    topi, tops, vocab = similarity(df, tags, texts, E, cfg)
    g, E_list, W = build_graph(topi, tops, cfg)
    memb, mod, ari, res, sweep = cluster(g, cfg)
    m = metrics(g, memb, mod, ari, tags, dom, cfg)
    sub, quality = communities.split(g, memb, cfg, _consensus if cfg.consensus else None)
    top, subs = communities.name_all(g, memb, sub, tags, df.Title.astype(str).str.strip().to_numpy(), df.Author.fillna("").astype(str).str.strip().to_numpy(), df.Wikipedia_ID.to_numpy(), cfg)
    m.update(names=[t["name"] for t in top], central=[t["central"] for t in top], sub=sub, subs=subs)
    log("split", len(subs), "communities into", sum(map(len, subs.values())), "parts; modularity inside each", quality)
    pos = np.zeros((len(df), 3), np.float32) if args.no_layout else layout(g, cfg)
    comp = components(df, tags, texts, E, cfg, topi, tops, E_list, W)
    export(args.out / "data.json", df, tags, vocab, topi, tops, E_list, W, memb, m, pos, cfg, comp)
    report = dict(stats=m["stats"], resolution=res, sweep=sweep, config=asdict(cfg), embedding=embed_info(len(df), cfg))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
