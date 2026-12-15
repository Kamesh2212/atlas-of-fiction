"""Step 1: all CMU fiction books (~8k). Chunked hybrid similarity -> sparse graph -> Leiden -> build/data.json
Run from the repo root: python pipeline/build_big.py   (embeddings cached in pipeline/cache/emb_<N>.npy)"""
import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, scipy.sparse as sp
import igraph as ig, leidenalg as la
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(HERE))
from taxonomy import (parse_genres_cell, extract_tags, clean_text, classify_genres, hier_lc,
                      build_tertiary_to_primary_map as build_t2p, choose_dominant_primary as choose_dom)

DATA = REPO / "data" / "fiction_only_books.csv"
OUT = HERE / "cache"; OUT.mkdir(exist_ok=True)
WEB = REPO / "build"; WEB.mkdir(exist_ok=True)
K_NEIGH, K_KEEP, SEED = 30, 10, 42
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

MOTIFS = {
    "coming-of-age": [r"\bcoming of age\b", r"\bbildungsroman\b", r"\bboarding school\b", r"\bschool\b"],
    "detective": [r"\bdetective\b", r"\binvestigat\w*", r"\bwhodunit\b", r"\bmurder\b"],
    "revenge": [r"\brevenge\b", r"\bvengeance\b"],
    "haunted/horror": [r"\bhaunted\b", r"\bghost\b", r"\bpossess\w*", r"\bvampire\w*", r"\bmonster\b"],
    "plague/apocalypse": [r"\bplague\b", r"\bpandemic\b", r"\bapocalyp\w*", r"\bepidemic\b"],
    "quest": [r"\bquest\b", r"\bprophecy\b", r"\bwizard\b", r"\bmagic\w*"],
    "love": [r"\bforbidden love\b", r"\bstar[- ]crossed\b", r"\bmarriage\b", r"\bromance\b", r"\bfall\w* in love\b"],
    "war/space": [r"\bwar\b", r"\bfleet\b", r"\bspace\b", r"\balien\w*", r"\bplanet\b"],
}
ERAS = [(0, 1850), (1850, 1900), (1900, 1945), (1945, 1980), (1980, 2000), (2000, 3000)]

# ---------------- load ----------------
df = pd.read_csv(DATA).dropna(subset=["Title", "Plot_Summary", "Genres"]).copy()
df["wc"] = df.Plot_Summary.astype(str).str.split().str.len()
df = df[df.wc >= 25]
df["tk"] = df.Title.astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
df["ak"] = df.Author.fillna("").astype(str).str.lower().str.strip()
df = df.drop_duplicates(["tk", "ak"]).reset_index(drop=True)
df["year"] = pd.to_numeric(df.Pub_Date.astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
N = len(df); log("books", N)

gsets = df.Genres.map(parse_genres_cell)
prim, sec, tert = zip(*gsets.map(classify_genres))
t2p = build_t2p(hier_lc)
dom = [choose_dom(p, ", ".join(t), t2p)[0] for p, t in zip(prim, tert)]
df["dominant_primary"] = dom
tags = [sorted(t) for t in tert]
texts = (df.Title.astype(str) + ". " + df.Plot_Summary.astype(str).str.slice(0, 3000)).map(clean_text).tolist()

# ---------------- layers ----------------
emb_path = OUT / f"emb_{N}.npy"
if emb_path.exists(): E = np.load(emb_path)
else:
    from sentence_transformers import SentenceTransformer
    E = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.save(emb_path, E)
log("embeddings", E.shape)

vocab = {t: i for i, t in enumerate(sorted({t for ts in tags for t in ts}))}
rows, cols = zip(*[(i, vocab[t]) for i, ts in enumerate(tags) for t in ts]) if vocab else ([], [])
Xg = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, len(vocab)))
Xg = normalize(TfidfTransformer(sublinear_tf=True).fit_transform(Xg)).astype(np.float32)        # IDF-weighted genre cosine
mt = [extract_tags(t, MOTIFS) for t in texts]; mv = {m: i for i, m in enumerate(MOTIFS)}
r2, c2 = zip(*[(i, mv[m]) for i, ms in enumerate(mt) for m in ms]) if any(mt) else ([], [])
Xm = sp.csr_matrix((np.ones(len(r2), np.float32), (r2, c2)), shape=(N, len(mv))); msz = np.asarray(Xm.sum(1)).ravel()
era = np.full(N, -1)
for k, (lo, hi) in enumerate(ERAS): era[(df.year >= lo) & (df.year < hi)] = k
auth = df.ak.values
ntag = np.array([len(t) for t in tags])
a_item = np.where(ntag == 0, .92, np.where(df.wc.values < 80, .62, .70)).astype(np.float32)

# cosine rescale from a random sample (robust to near-duplicate outliers)
rng = np.random.default_rng(1); ii, jj = rng.integers(0, N, 3_000_000), rng.integers(0, N, 3_000_000)
smp = np.einsum("ij,ij->i", E[ii], E[jj])[ii != jj]; lo, hi = np.percentile(smp, [1, 99.95]); log("cos range", round(lo, 3), round(hi, 3))

topi = np.zeros((N, K_NEIGH), np.int32); tops = np.zeros((N, K_NEIGH), np.float32)
B = 700
for s in range(0, N, B):
    e = min(N, s + B)
    cos = np.clip((E[s:e] @ E.T - lo) / (hi - lo), 0, 1)
    G = (Xg[s:e] @ Xg.T).toarray()
    inter = (Xm[s:e] @ Xm.T).toarray(); uni = msz[s:e, None] + msz[None, :] - inter
    M = np.divide(inter, uni, out=np.zeros_like(inter), where=uni > 0)
    Er = ((era[s:e, None] == era[None, :]) & (era[s:e, None] >= 0)).astype(np.float32)
    Jf = .65 * G + .20 * M + .15 * Er
    ap = (a_item[s:e, None] + a_item[None, :]) / 2
    S = ap * cos + (1 - ap) * Jf + .06 * ((auth[s:e, None] == auth[None, :]) & (auth[s:e, None] != ""))
    S[np.arange(e - s), np.arange(s, e)] = -1
    idx = np.argpartition(-S, K_NEIGH, axis=1)[:, :K_NEIGH]
    sv = np.take_along_axis(S, idx, 1); o = np.argsort(-sv, 1)
    topi[s:e] = np.take_along_axis(idx, o, 1); tops[s:e] = np.take_along_axis(sv, o, 1)
    log("similarity rows", e)

# ---------------- graph ----------------
nb = topi[:, :K_KEEP]; isnb = sp.csr_matrix((np.ones(N * K_KEEP, np.int8), (np.repeat(np.arange(N), K_KEEP), nb.ravel())), shape=(N, N))
mutual = isnb.multiply(isnb.T).tocoo()
edges = {(min(a, b), max(a, b)) for a, b in zip(mutual.row, mutual.col) if a != b}
for i in range(N): edges.add((min(i, topi[i, 0]), max(i, topi[i, 0])))
wmap = {}
for a, b in edges:
    pos = np.where(topi[a] == b)[0]; wmap[(a, b)] = float(tops[a, pos[0]]) if len(pos) else float(tops[b, np.where(topi[b] == a)[0][0]])
E_list = sorted(edges); W = [wmap[e] for e in E_list]
g = ig.Graph(n=N, edges=E_list, directed=False); g.es["weight"] = W
log("graph edges", g.ecount(), "components", len(g.connected_components()))

best = None; sweep = []
for res in [.4, .6, .8, 1.0, 1.3, 1.7, 2.2]:
    p = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=res, seed=SEED)
    sz = sorted((len(c) for c in p), reverse=True); mod = g.modularity(p.membership, weights="weight")
    ok = sum(s >= 25 for s in sz) >= 8 and sz[0] <= .12 * N
    sweep.append(dict(res=res, k=len(sz), big=sum(s >= 25 for s in sz), mod=round(mod, 3), top=sz[0]))
    if ok and (best is None or mod > best[0]): best = (mod, res, p.membership)
log("sweep", sweep)
if best is None: best = max(((g.modularity(p.membership, weights="weight"), r, p.membership) for r in [1.0] for p in [la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=r, seed=SEED)]))
mod, res, memb = best; memb = np.array(memb)
ms = [la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=res, seed=s).membership for s in range(5)]
ari = float(np.mean([adjusted_rand_score(memb, m) for m in ms]))
# re-number clusters by size
order = [c for c, _ in Counter(memb).most_common()]; remap = {c: i for i, c in enumerate(order)}; memb = np.array([remap[c] for c in memb])
log("clusters", len(order), "modularity", round(mod, 3), "ARI", round(ari, 3), "res", res)

# ---------------- metrics ----------------
deg = np.array(g.degree()); strength = np.array(g.strength(weights="weight"))
btw = np.array(g.betweenness(directed=False)); btw = btw / max(btw.max(), 1)
neigh = g.get_adjlist(); bridge = np.zeros(N)
for i in range(N):
    if neigh[i]:
        c = Counter(memb[j] for j in neigh[i]); d = len(neigh[i]); bridge[i] = 1 - sum((v / d) ** 2 for v in c.values())
pur = float(np.mean([Counter(np.array(dom, dtype=object)[memb == c]).most_common(1)[0][1] / (memb == c).sum() for c in set(memb)]))

# cluster names: distinctive genre tags (count * idf)
dfreq = Counter(t for ts in tags for t in set(ts)); names = {}
generic = {"fiction", "novel", "speculative fiction", "children's literature"}
for c in set(memb):
    cnt = Counter(t for i in np.where(memb == c)[0] for t in set(tags[i]) if t not in generic)
    sc = sorted(((v * np.log(N / (1 + dfreq[t])), t) for t, v in cnt.items() if v >= 3), reverse=True)[:2]
    names[c] = ", ".join(t for _, t in sc) or "mixed"

# ---------------- 3D layout ----------------
log("layout (DrL 3D)...")
pos = np.array(g.layout_drl(weights="weight", dim=3, seed=None).coords, dtype=np.float32)
pos -= np.median(pos, 0); pos *= 520 / np.percentile(np.linalg.norm(pos, axis=1), 97)
log("layout done")

# ---------------- export ----------------
tag_list = sorted(vocab, key=vocab.get); tmap = {t: i for i, t in enumerate(tag_list)}
clusters = []
for c in range(len(order)):
    m = np.where(memb == c)[0]
    clusters.append(dict(id=c, name=names[c], size=int(len(m)), c=[round(float(v), 1) for v in np.median(pos[m], 0)]))
nodes = []
for i in range(N):
    yr = 0 if pd.isna(df.year[i]) else int(df.year[i])
    nodes.append([str(df.Title[i]).strip(), "" if pd.isna(df.Author[i]) else str(df.Author[i]).strip(), yr,
                  [tmap[t] for t in tags[i][:8]], int(memb[i]), int(deg[i]), round(float(bridge[i]), 2), round(float(btw[i]), 3),
                  [round(float(v), 1) for v in pos[i]], [[int(j), int(round(float(s) * 100))] for j, s in zip(topi[i, :5], tops[i, :5])]])
payload = dict(tags=tag_list, clusters=clusters, nodes=nodes, edges=[[int(a), int(b), int(round(w * 100))] for (a, b), w in zip(E_list, W)],
               stats=dict(N=N, edges=g.ecount(), clusters=len(order), modularity=round(mod, 3), ari=round(ari, 3), purity=round(pur, 3)))
(WEB / "data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
(OUT / "summary.json").write_text(json.dumps(dict(payload["stats"], sweep=sweep), indent=1))
log("wrote", WEB / "data.json", f"{(WEB/'data.json').stat().st_size/1e6:.1f} MB", payload["stats"])
