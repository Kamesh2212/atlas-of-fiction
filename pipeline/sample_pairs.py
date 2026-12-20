"""Draw the book pairs for the human benchmark (T3): 200 stratified pairs plus 20 repeats.
Run from the repo root: python pipeline/sample_pairs.py
Writes build/label/pairs_todo.json, which contains plot summaries: keep it local, never commit it."""
import hashlib, html, json
import numpy as np

from build_big import REPO, load, embed, similarity, pair_scores, build_graph, cluster, log
from config import load_config

OUT = REPO / "build" / "label" / "pairs_todo.json"
SEED = 20261216
PER_STRATUM = 40
POOL_PER_KIND = 20_000      # pairs of each kind in the pool the mid-score stratum is drawn from
MID_PERCENTILES = (40, 80)
REPEATS_PER_STRATUM = 4
REPEAT_FROM = 110      # originals of the repeats sit in the first 110 pairs ...
REPEAT_AFTER = 160     # ... and the repeats come after pair 160, so they are not fresh in memory


def draw_strata(topi, E_list, memb, score, rng):
    """{stratum: PER_STRATUM pairs of row indices}; no pair appears twice.
    score(pairs) returns their S."""
    N = len(memb)
    key = lambda a, b: (int(min(a, b)), int(max(a, b)))
    edges = {key(a, b) for a, b in E_list}
    near = {key(i, j) for i in range(N) for j in topi[i]}            # top k_neigh of either book
    members = {c: np.flatnonzero(memb == c) for c in np.unique(memb)}
    used = set()

    def from_list(pairs):
        pairs = sorted(pairs)
        got = [pairs[k] for k in rng.choice(len(pairs), PER_STRATUM, replace=False)]
        used.update(got)
        return got

    def by_rejection(partner, ok, n=PER_STRATUM, used=used):
        got = []
        while len(got) < n:
            a = int(rng.integers(N)); b = int(partner(a))
            p = key(a, b)
            if a != b and p not in used and ok(p):
                got.append(p); used.add(p)
        return got

    anyone = lambda a: rng.integers(N)
    same = (lambda a: rng.choice(members[memb[a]])), (lambda p: p not in near and p not in edges)
    other = anyone, (lambda p: memb[p[0]] != memb[p[1]] and p not in near and p not in edges)
    strata = {
        "edge": from_list(edges),
        "top-30 non-edge": from_list(near - edges),
        "same cluster, not neighbours": by_rejection(*same),
        "different cluster": by_rejection(*other),
    }
    # Mid-score: an equal share of each kind of non-edge pair, so the pool spans the range; all pairs
    # taken together would be almost only different-cluster ones, and their middle is low.
    top = sorted(near - edges)
    pool = [top[k] for k in rng.choice(len(top), POOL_PER_KIND, replace=False)]
    for kind in (same, other):
        pool += by_rejection(*kind, n=POOL_PER_KIND, used=set(used))
    pool = sorted(set(pool) - used)
    S = score(pool)
    lo, hi = np.percentile(S, MID_PERCENTILES)
    log(f"mid-score pool {len(pool)} pairs, S between {lo:.2f} and {hi:.2f}")
    mid = np.flatnonzero((S >= lo) & (S <= hi))
    strata["mid-score"] = [pool[k] for k in rng.choice(mid, PER_STRATUM, replace=False)]
    return strata


def order_pairs(strata, rng):
    """Shuffled (a, b, repeat, stratum) list; repeats swap sides."""
    flat = [(a, b, name) for name, pairs in strata.items() for a, b in pairs]
    flat = [flat[k] for k in rng.permutation(len(flat))]
    items = [(b, a, False, s) if rng.random() < 0.5 else (a, b, False, s) for a, b, s in flat]
    repeats = []
    for name in strata:
        early = [x for x in items[:REPEAT_FROM] if x[3] == name]
        repeats += [(early[k][1], early[k][0], True, name)
                    for k in rng.choice(len(early), REPEATS_PER_STRATUM, replace=False)]
    tail = items[REPEAT_AFTER:] + repeats
    return items[:REPEAT_AFTER] + [tail[k] for k in rng.permutation(len(tail))]


def main():
    cfg = load_config(REPO / "experiments" / "pre_t7.json")   # the defaults when the benchmark was drawn; keeps the set unchanged
    df, tags, _, texts = load(cfg)
    E = embed(texts, cfg)
    topi, tops, _ = similarity(df, tags, texts, E, cfg)
    g, E_list, _ = build_graph(topi, tops, cfg)
    memb = cluster(g, cfg)[0]

    rng = np.random.default_rng(SEED)
    score = lambda pairs: pair_scores(df, tags, texts, E, cfg, [p[0] for p in pairs], [p[1] for p in pairs])
    items = order_pairs(draw_strata(topi, E_list, memb, score, rng), rng)

    S = score(items)
    for name in dict.fromkeys(x[3] for x in items):
        v = S[[x[3] == name and not x[2] for x in items]]
        log(f"{name:30s} n={len(v)} S min {v.min():.2f} mean {v.mean():.2f} max {v.max():.2f}")

    wid = df.Wikipedia_ID.astype(int).tolist()
    pairs = [dict(a_wid=wid[a], b_wid=wid[b], repeat=rep) for a, b, rep, _ in items]
    books = {str(wid[i]): dict(title=str(df.Title[i]).strip(), summary=html.unescape(str(df.Plot_Summary[i])).strip())
             for i in sorted({i for x in items for i in x[:2]})}
    set_id = hashlib.sha1(json.dumps(pairs).encode()).hexdigest()[:12]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(set_id=set_id, books=books, pairs=pairs), ensure_ascii=False), encoding="utf-8")
    log("wrote", OUT, f"{len(pairs)} items, set {set_id}")


if __name__ == "__main__":
    main()
