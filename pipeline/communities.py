"""Sub-communities and community names (design/DESIGN.md, T9). Used by build_big.py."""
import json, re
from collections import Counter
from pathlib import Path
import numpy as np
import leidenalg as la
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

OVERRIDES = Path(__file__).resolve().parent / "cluster_names.json"
# words that describe the telling of a plot, not its subject
PLOT_WORDS = set("""novel novels book books story stories tale plot chapter narrator narrative reader author series character characters
begins begin ends end ending takes place finds tells told says said goes comes gets takes make makes named called eventually later
however meanwhile having does did new old time day days year years life lives man woman men women people way things thing help
meets meet return returns leaves leave decides tries trying try able learns discovers reveals revealed explains asks set way
different important known various soon just like don didn doesn wasn isn couldn using used use came went took taken gave given
main second protagonist fiction summary event events act section scene chapters first third one two three four five six
middle attempt attempts plan plans idea ideas fact facts course circumstances ability point deal sort sorts kind rest""".split())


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


DET = set("the a an his her their its this that of my your our one another".split())
NAME_MIN = 10       # communities under this many books are named by genre tags alone


class Terms:
    """Which nouns (and two-word phrases ending in one) each summary uses, without proper names and plot-telling words."""
    def __init__(self, texts, authors):
        caps, total, det, closed, plain = Counter(), Counter(), Counter(), Counter(), []
        function = ENGLISH_STOP_WORDS | {"."}
        for t in texts:
            t = re.sub(r"&\w+;", " ", t)
            words = re.findall(r"[A-Za-z]+|[.!?,;:()\"]", t) + ["."]
            for prev, w, nxt in zip(["."] + words, words, words[1:] + ["."]):
                if len(w) < 3 or not w[0].isalpha():
                    continue
                k = w.lower(); total[k] += 1
                caps[k] += w[0].isupper() and prev[0].isalpha()         # a capital that does not start a sentence
                det[k] += prev.lower() in DET
                closed[k] += not nxt[0].isalpha() or nxt.lower() in function
            plain.append(t)
        proper = {w for w, n in total.items() if caps[w] / n > .4}
        noun = {w for w, n in total.items() if det[w] / n >= .18 and closed[w] / n >= .45}     # "the murder of", not "he realizes"
        cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | PLOT_WORDS), ngram_range=(1, 2), min_df=3, binary=True,
                             token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
        X, vocab = cv.fit_transform(plain).tocsr(), cv.get_feature_names_out()
        ok = np.array([t.split()[-1] in noun and not any(w in proper for w in t.split()) for t in vocab])
        self.X, self.vocab, self.authors = X[:, ok], vocab[ok], np.asarray(authors)

    def top(self, groups, pool, n, skip):
        """The n terms that set each group (index array) apart from the other books of pool. Class-based TF-IDF on
        book counts: share of the group's books using the term x log(share in the group / share elsewhere), with the
        group's share pulled towards the pool's so that a few chance uses in a small group do not count.
        A group is also compared with the larger groups that have its genre tag (skip), so that their names differ.
        A term must be in a tenth of the group's books and not repeat the group's genre tag."""
        everywhere = np.asarray(self.X[pool].sum(0)).ravel().astype(float); out = []
        for idx, tag in zip(groups, skip):
            f = np.asarray(self.X[idx].sum(0)).ravel().astype(float)
            q = (everywhere - f + .5) / (len(pool) - len(idx) + 50)
            kin = [i for i, t in zip(groups, skip) if t == tag and len(i) >= len(idx) and i is not idx]
            if kin:
                kin = np.concatenate(kin)
                q = np.maximum(q, (np.asarray(self.X[kin].sum(0)).ravel() + 50 * q) / (len(kin) + 50))
            p = (f + 10 * q) / (len(idx) + 10)
            score = np.where(f >= max(3, .1 * len(idx)), p * np.log(p / q), 0); chosen = []
            for j in np.argsort(-score, kind="stable"):
                if score[j] <= 0 or len(chosen) == n:
                    break
                term = self.vocab[j]
                if any(stem(a) == stem(b) for c in chosen + tag for a in c.split() for b in term.split()):
                    continue
                rows = idx[self.X[idx][:, j].toarray().ravel() > 0]
                if len(set(self.authors[rows])) >= 3:                   # not just one author's series
                    chosen.append(term)
            out.append(chosen)
        return out


stem = lambda w: re.sub(r"(ies|es|s|ing|ed|y|e)$", "", w)[:6]


def top_tags(tags, idx, rest, cfg, n=1, least=0.0):
    """The genre tags that most set the books idx apart from the books rest; each on at least `least` of idx."""
    a = Counter(t for i in idx for t in set(tags[i])); b = Counter(t for i in rest for t in set(tags[i])); sc = []
    for t, v in a.items():
        q = (b[t] + .5) / (len(rest) + 50); p = (v + 10 * q) / (len(idx) + 10)
        if t not in cfg.generic_tags and v >= cfg.name_min_count and v / len(idx) >= least and p > q:
            sc.append((p * np.log(p / q), t))
    return [t for _, t in sorted(sc, reverse=True)[:n]]


def name_all(g, memb, sub, tags, texts, authors, wids, cfg, overrides=OVERRIDES):
    """Names and most central books of the communities, and of the parts of split ones:
    ([{name, central}], {community: [{name, central, size}]}). Automatic names are "genre tag · term, term, term";
    a part without a genre tag of its own gets the terms only. overrides (a JSON file) wins:
    {"<central wid>": "name"} for a community, {"sub:<central wid>": "name"} for a part."""
    own = json.loads(Path(overrides).read_text(encoding="utf-8")) if overrides and Path(overrides).exists() else {}
    memb, sub, everyone = np.asarray(memb), np.asarray(sub), np.arange(len(memb))
    terms = Terms(texts, authors)

    def build(groups, pool, part):
        out, small = [], [len(idx) < NAME_MIN for idx in groups]
        heads = [top_tags(tags, idx, np.setdiff1d(pool, idx), cfg, cfg.name_terms if s else 1, .3 if part else .15) for idx, s in zip(groups, small)]
        for s, tag, w, c in zip(small, heads, terms.top(groups, pool, cfg.name_words, heads), central_books(g, groups)):
            if s or not w:
                auto = ", ".join(tag) or "mixed"
            else:
                head = tag[0] if tag else "" if part else "general fiction"
                auto = " · ".join(x for x in (head, ", ".join(w)) if x)
            out.append(dict(name=own.pop(("sub:" if part else "") + str(wids[c]), None) or auto, central=int(wids[c])))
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
