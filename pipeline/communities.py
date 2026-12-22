"""Sub-communities and community names (design/DESIGN.md, T9). Used by build_big.py."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import leidenalg as la

OVERRIDES = Path(__file__).resolve().parent / "cluster_names.json"


def split(g, memb, cfg, consensus=None):
    """Leiden inside every community with more than cfg.sub_split books.
    The resolution with the best modularity wins; with consensus (build_big._consensus) the split is then the consensus of
    cfg.consensus_runs runs at that resolution. Returns sub (per book: 0 = largest part, -1 = community not split) and the modularity of each split, by community."""
    memb = np.asarray(memb); sub = np.full(len(memb), -1); quality = {}
    for c in np.unique(memb):
        idx = np.where(memb == c)[0]
        if len(idx) <= cfg.sub_split:
            continue
        h = g.induced_subgraph(idx.tolist()); best = None           # keeps the vertex order of idx
        for res in cfg.resolutions:
            p = la.find_partition(h, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=res, seed=cfg.seed)
            m = merge_small(h, np.array(p.membership), cfg.sub_min)
            q = h.modularity(m.tolist(), weights="weight")
            if m.max() > 0 and (best is None or q > best[0]):
                best = (q, m, res)
        if best:
            if consensus:
                m = merge_small(h, consensus(h, best[2], 0, cfg)[0], cfg.sub_min)
                best = (h.modularity(m.tolist(), weights="weight"), m, best[2])
            rank = {s: i for i, (s, _) in enumerate(Counter(best[1].tolist()).most_common())}
            sub[idx] = [rank[s] for s in best[1]]; quality[int(c)] = round(float(best[0]), 3)
    return sub, quality


def merge_small(h, m, smallest):
    """Join parts under `smallest` books to the part they are linked to most strongly (the largest part if to none)."""
    edges = np.array(h.get_edgelist()).reshape(-1, 2); w = np.array(h.es["weight"])
    while True:
        m = np.unique(m, return_inverse=True)[1]; size = np.bincount(m)
        s = int(size.argmin())
        if size[s] >= smallest or len(size) == 1:
            return m
        a, b = m[edges[:, 0]], m[edges[:, 1]]
        link = np.bincount(b[a == s], w[a == s], len(size)) + np.bincount(a[b == s], w[b == s], len(size))
        link[s] = 0
        into = int(link.argmax()) if link.max() > 0 else int(np.argmax(np.where(np.arange(len(size)) == s, -1, size)))
        m = np.where(m == s, into, m)


def central_books(g, groups):
    """The book with the highest weighted degree inside each group (a list of index arrays)."""
    out = []
    for idx in groups:
        deg = g.induced_subgraph(idx.tolist()).strength(weights="weight")
        out.append(int(idx[int(np.argmax(deg))]))
    return out


def auto_name(idx, central, pool, tags, authors, titles, cfg, part):
    """A readable name for a group with no written name in cluster_names.json: "Genre · Author" when one author wrote at
    least half of its books (a series, mostly), else "Genre · like <its most central book>"; a pair is named by its two books."""
    if len(idx) == 2:
        return " and ".join(t if len(t) <= 36 else t[:35].rstrip(" ,:;") + "…" for t in titles[idx])
    tag = top_tags(tags, idx, np.setdiff1d(pool, idx), cfg, 1, .3 if part else .15)
    head = tag[0][0].upper() + tag[0][1:] if tag else ""
    who, n = Counter(a for a in authors[idx] if a).most_common(1)[0] if any(authors[idx]) else ("", 0)
    tail = who if n >= max(3, len(idx) / 2) else "like " + titles[central]
    return " · ".join(x for x in (head, tail) if x)


def top_tags(tags, idx, rest, cfg, n=1, least=0.0):
    """The genre tags that most set the books idx apart from the books rest; each on at least `least` of idx."""
    a = Counter(t for i in idx for t in set(tags[i])); b = Counter(t for i in rest for t in set(tags[i])); sc = []
    for t, v in a.items():
        q = (b[t] + .5) / (len(rest) + 50); p = (v + 10 * q) / (len(idx) + 10)
        if t not in cfg.generic_tags and v >= cfg.name_min_count and v / len(idx) >= least and p > q:
            sc.append((p * np.log(p / q), t))
    return [t for _, t in sorted(sc, reverse=True)[:n]]


def name_all(g, memb, sub, tags, titles, authors, wids, cfg, overrides=OVERRIDES):
    """Names and most central books of the communities, and of the parts of split ones:
    ([{name, central}], {community: [{name, central, size}]}). Names are written by hand in overrides (a JSON file:
    {"<central wid>": "name"} for a community, {"sub:<central wid>": "name"} for a part); a group without one gets
    auto_name(). The keys follow the central book, so a rebuild that changes a group's centre falls back to auto_name()."""
    own = json.loads(Path(overrides).read_text(encoding="utf-8")) if overrides and Path(overrides).exists() else {}
    memb, sub, everyone = np.asarray(memb), np.asarray(sub), np.arange(len(memb))
    titles, authors = np.asarray(titles, dtype=str), np.asarray(authors, dtype=str)

    def build(groups, pool, part):
        out = []
        for idx, c in zip(groups, central_books(g, groups)):
            key = ("sub:" if part else "") + str(wids[c])
            out.append(dict(name=own.pop(key, None) or auto_name(idx, c, pool, tags, authors, titles, cfg, part), central=int(wids[c])))
        return out

    groups = [np.where(memb == c)[0] for c in range(memb.max() + 1)]
    subs = {}
    for c, idx in enumerate(groups):
        if sub[idx].max() >= 0:
            parts = [idx[sub[idx] == s] for s in range(sub[idx].max() + 1)]
            subs[c] = [dict(p, size=len(q)) for p, q in zip(build(parts, idx, True), parts)]
    top = build(groups, everyone, False)
    if own:
        print("cluster_names.json: no community has these central books any more:", ", ".join(own))
    return top, subs
