"""Test the map against outside evidence (design/DESIGN.md, validation). No layout.
Run from the repo root: python pipeline/validate.py      (needs data/ and the cached embeddings)
Evidence: eval/evidence_pairs.json, book pairs linked in Wikidata (CC0) or in literary history, made by tools/validate/
(fetch.py, then pairs.py; see eval/VALIDATION.md). For each kind of evidence and each config: where the partner ranks among all 8,242
other books, how often it is in the top 10, and, for the live map, how often the two share a community or an edge.
Baseline: random pairs of books that share a genre tag, so the test asks what the map adds beyond genre."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np

import build_big as bb
from config import load_config

EVID = bb.REPO / "eval" / "evidence_pairs.json"
CONFIGS = {"live map": {}, "live map, no author bonus": {"author_bonus": 0.0}, "plot text only": json.loads((bb.REPO / "experiments" / "plot_only.json").read_text()),
           "genre, motif, era only": {"a_default": 0.0, "a_short": 0.0, "a_no_tags": 0.0, "author_bonus": 0.0},
           "before T7": json.loads((bb.REPO / "experiments" / "pre_t7.json").read_text())}


def ranks(df, tags, texts, cfg, pairs):
    """Rank (1 = most similar) of b among all other books, as seen from a, for every (a, b) row-index pair."""
    E = bb.embed(texts, cfg); f = bb._features(df, tags, texts, E, cfg); N = len(df)
    by = {}
    for k, (a, b) in enumerate(pairs):
        by.setdefault(a, []).append((k, b))
    out = np.zeros(len(pairs), int); src = np.array(sorted(by))
    for s in range(0, len(src), cfg.block):
        rows = src[s:s + cfg.block]
        S = bb._score(f, cfg, rows[:, None], np.arange(N)[None, :], E[rows] @ E.T, (f.Xg[rows] @ f.Xg.T).toarray(), (f.Xm[rows] @ f.Xm.T).toarray())
        S[np.arange(len(rows)), rows] = -np.inf
        for r, a in enumerate(rows):
            for k, b in by[a]:
                out[k] = int((S[r] > S[r, b]).sum()) + 1
    return out


def components(pairs):
    """Group id per pair: pairs that share a book are in one group (a series is one group), for a bootstrap that respects them."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in pairs:
        parent[find(a)] = find(b)
    return np.array([find(a) for a, _ in pairs])


def interval(stat, groups, rng, n=2000):
    """95% interval of stat(index array) by resampling whole groups."""
    ids, inv = np.unique(groups, return_inverse=True); members = [np.where(inv == k)[0] for k in range(len(ids))]
    vals = [stat(np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])) for _ in range(n)]
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ev = json.loads(EVID.read_text(encoding="utf-8"))
    base = load_config(); df, tags, _, texts = bb.load(base)
    row = {int(w): i for i, w in enumerate(df.Wikipedia_ID)}
    groups = {}
    for p in ev["pairs"]:
        if p["a"] in row and p["b"] in row:
            groups.setdefault(p["kind"], []).append((row[p["a"]], row[p["b"]]))
    rng = np.random.default_rng(0); N = len(df); tagset = [set(t) for t in tags]; rand = []
    while len(rand) < 5000:
        a, b = rng.integers(0, N, 2)
        if a != b and tagset[a] & tagset[b] - {"fiction", "novel", "speculative fiction"}:
            rand.append((a, b))
    groups["random pairs sharing a genre tag"] = rand
    allpairs = [(a, b) for g in groups.values() for p in g for a, b in (p, p[::-1])]
    D = json.loads((bb.REPO / "docs" / "data.json").read_text(encoding="utf-8"))
    assert [n[10] for n in D["nodes"]] == df.Wikipedia_ID.tolist()
    cl = np.array([n[4] for n in D["nodes"]]); edge = {(min(a, b), max(a, b)) for a, b, *_ in D["edges"]}
    res, per = {}, {}
    for name, over in CONFIGS.items():
        cfg = replace(base, **over); r = ranks(df, tags, texts, cfg, allpairs); k = 0
        for g, pairs in groups.items():
            rr = r[k:k + 2 * len(pairs)]; k += 2 * len(pairs); per.setdefault(g, {})[name] = rr.reshape(-1, 2)
            res.setdefault(g, {"pairs": len(pairs)})[name] = dict(median_rank=float(np.median(rr)), top10=round(float(np.mean(rr <= 10)), 3),
                                                                 top100=round(float(np.mean(rr <= 100)), 3))
        bb.log("scored", name)
    for g, pairs in groups.items():
        res[g]["same community"] = round(float(np.mean([cl[a] == cl[b] for a, b in pairs])), 3)
        res[g]["edge"] = round(float(np.mean([(min(a, b), max(a, b)) in edge for a, b in pairs])), 3)
    rng = np.random.default_rng(1); top = lambda g, n, i: float(np.mean(per[g][n][i] <= 10))
    for g, pairs in groups.items():                         # top-10 share: interval, and difference from the live map
        grp = components(pairs) if not g.startswith("random") else np.arange(len(pairs))
        res[g]["groups"] = int(len(np.unique(grp)))
        for name in CONFIGS:
            res[g][name]["top10_ci"] = interval(lambda i: top(g, name, i), grp, rng)
            if name != "live map":
                res[g][name]["top10_minus_live_ci"] = interval(lambda i: top(g, name, i) - top(g, "live map", i), grp, rng)
        res[g]["same community_ci"] = interval(lambda i: np.mean([cl[pairs[j][0]] == cl[pairs[j][1]] for j in i]), grp, rng)
    wid = df.Wikipedia_ID.to_numpy()
    detail = {g: [dict(a=int(wid[a]), b=int(wid[b]), **{n: per[g][n][j].tolist() for n in CONFIGS}) for j, (a, b) in enumerate(pairs)]
              for g, pairs in groups.items() if not g.startswith("random")}
    (bb.REPO / "build" / "validation_pairs.json").write_text(json.dumps(detail), encoding="utf-8")
    out = bb.REPO / "eval" / "validation.json"
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for g, v in res.items():
        print(f"{g} ({v['pairs']}): community {v['same community']}, edge {v['edge']}; " +
              "; ".join(f"{n}: median {v[n]['median_rank']:.0f}, top10 {v[n]['top10']}" for n in CONFIGS))


if __name__ == "__main__":
    main()
