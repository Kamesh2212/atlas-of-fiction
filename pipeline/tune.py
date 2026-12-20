"""Grid behind the similarity defaults (design/DESIGN.md, T7). No layout.
Run from the repo root: python pipeline/tune.py     (needs the cached embeddings and NLI motif scores)
Scores every config of GRID on the rated pairs, the graph and the clustering, then compares benchmark rho with the
pre-T7 defaults (experiments/pre_t7.json) by a paired bootstrap over the pairs. Prints a table; writes eval/grid.json.
--reuse keeps the graph metrics already in eval/grid.json and only runs the configs missing there."""
import argparse, json
from dataclasses import replace
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import adjusted_rand_score

import benchmark, build_big as bb
from config import Config, load_config
from evaluate import TOP, author_recall, overlap

BASE = bb.REPO / "experiments" / "pre_t7.json"
OUT = bb.REPO / "eval" / "grid.json"
GRAPH = ("ari", "ari20", "author_recall10", "overlap10", "edges", "clusters", "resolution", "modularity")
RESAMPLES = 4000
ARI_RUNS = 20               # Leiden reruns behind ari20, at the resolution the sweep chose

exp = lambda name: json.loads((bb.REPO / "experiments" / f"{name}.json").read_text(encoding="utf-8"))
EMB = {"minilm": {}, "chunked": exp("emb_minilm_chunked"), "bgem3": exp("emb_bgem3")}
MOTIF = {"regex": {}, "nli": exp("motifs_nli")}
ERA = {"bins": {}, "kernel15": exp("era_kernel_15")}
A_DEFAULT = (0.60, 0.70, 0.80)
A_SHORT = (0.52, 0.62, 0.72)                            # a_no_tags is left alone: every book has a genre tag
WEIGHTS = [(g, m, 10 - g - m) for g in range(5, 9) for m in range(4) if 0 <= 10 - g - m <= 3]       # tenths
CHOSEN = ("minilm", "regex", "bins")                    # settings used for the weight grid: best ARI of stage 1
LEAD = dict(a_default=0.60, genre_weight=0.8, motif_weight=0.1, era_weight=0.1)         # best rho and ARI of stages 1-3


def grid():
    """name -> (settings, config), all built on the pre-T7 defaults."""
    base = load_config(BASE)
    out = {}
    def add(emb, motif, era, **over):
        tail = "".join(f" {k}={v}" for k, v in over.items() if k.startswith("a_"))
        if "genre_weight" in over:
            tail += " w=" + "/".join(f"{over[k]:.1f}" for k in ("genre_weight", "motif_weight", "era_weight"))
        out[f"{emb}+{motif}+{era}{tail}"] = ((emb, motif), replace(base, **EMB[emb], **MOTIF[motif], **ERA[era], **over))
    for e in EMB:                                       # 1. settings, at the old weights
        for m in MOTIF:
            for r in ERA:
                add(e, m, r)
    for a in A_DEFAULT:                                 # 2. a_default x weights
        for g, m, r in WEIGHTS:
            add(*CHOSEN, a_default=a, genre_weight=g / 10, motif_weight=m / 10, era_weight=r / 10)
    for a in A_DEFAULT:                                 # 3. a_default x a_short, at the old weights
        for s in A_SHORT:
            if (a, s) != (base.a_default, base.a_short):
                add(*CHOSEN, a_default=a, a_short=s)
    for settings in (("bgem3", "regex", "bins"), ("chunked", "regex", "bins"),
                     ("minilm", "nli", "bins"), ("minilm", "regex", "kernel15")):       # 4. settings again, at the leading weights
        add(*settings, **LEAD)
    return out


def rhos(ratings, S, picks):
    """Spearman of the ratings with each column of S, per resample: (len(picks), n_configs)."""
    out = np.empty((len(picks), S.shape[1]))
    for i, p in enumerate(picks):
        x = rankdata(ratings[p]); Y = rankdata(S[p], axis=0)
        x = x - x.mean(); Y = Y - Y.mean(0)
        out[i] = x @ Y / np.sqrt((x @ x) * (Y * Y).sum(0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reuse", action="store_true", help="keep the graph metrics already in eval/grid.json")
    old = json.loads(OUT.read_text(encoding="utf-8"))["configs"] if ap.parse_args().reuse and OUT.exists() else {}
    configs = grid()
    bb.log(len(configs), "configs")
    df, tags, dom, texts = bb.load(Config())
    wid = df.Wikipedia_ID.to_numpy()
    row = {int(w): i for i, w in enumerate(wid)}
    path, raters = (benchmark.PAIRS, "human") if benchmark.PAIRS.exists() else (benchmark.PAIRS_AI, "AI")
    recs = [r for r in benchmark.load_pairs(path) if not r["repeat"] and r["a_wid"] in row and r["b_wid"] in row]
    ratings = np.array([r["rating"] for r in recs])
    a, b = [row[r["a_wid"]] for r in recs], [row[r["b_wid"]] for r in recs]

    feats, results, scores, base = {}, {}, [], None
    for name, (key, cfg) in configs.items():
        E = bb.embed(texts, cfg)
        if key not in feats:
            feats = {key: bb._features(df, tags, texts, E, cfg)}        # keep one in memory
        f = feats[key]; f.a_item = bb.plot_weight(df, tags, cfg)
        S = bb.pair_scores(df, tags, texts, E, cfg, a, b, f=f)
        scores.append(S)
        rho = float(spearmanr(ratings, S).statistic)
        if name in old and base:                                        # the old defaults are always run: overlap needs them
            results[name] = dict(rho=rho, **{k: old[name][k] for k in GRAPH})
            continue
        topi, tops, _ = bb.similarity(df, tags, texts, E, cfg, f)
        g, _, _ = bb.build_graph(topi, tops, cfg)
        memb, mod, ari, res, _ = bb.cluster(g, cfg)
        runs = [bb._leiden(g, res, 100 + s).membership for s in range(ARI_RUNS)]
        ari20 = np.mean([adjusted_rand_score(p, q) for i, p in enumerate(runs) for q in runs[i + 1:]])
        near = {int(wid[i]): set(wid[r].tolist()) for i, r in enumerate(topi[:, :TOP])}
        base = base or near                                             # the first config is the old defaults
        recall = author_recall(bb.similarity(df, tags, texts, E, replace(cfg, author_bonus=0.0), f)[0],
                               df.ak.to_numpy().astype(str))[0]
        results[name] = dict(rho=rho, ari=ari, ari20=float(ari20), author_recall10=recall,
                             overlap10=overlap(near, base), edges=g.ecount(), clusters=int(memb.max()) + 1,
                             resolution=res, modularity=mod)
        bb.log("===", name, {k: round(v, 3) for k, v in results[name].items()})

    names = list(results); S = np.stack(scores, 1); rng = np.random.default_rng(0)
    picks = rng.integers(0, len(recs), (RESAMPLES, len(recs)))
    R = rhos(ratings, S, picks)
    rho = np.array([results[n]["rho"] for n in names]); lead = int(rho.argmax())
    ci = lambda d: [float(v) for v in np.percentile(d, [2.5, 97.5])]
    for j, n in enumerate(names):
        results[n].update(rho_ci=ci(R[:, j]), vs_old=float(rho[j] - rho[0]), vs_old_ci=ci(R[:, j] - R[:, 0]),
                          vs_lead_ci=ci(R[:, j] - R[:, lead]))
    # what picking the best of the grid is worth on pairs it was not picked on
    pick = R.argmax(1); left = []
    for i, p in enumerate(picks):
        oob = np.setdiff1d(np.arange(len(recs)), p)
        r = rhos(ratings, S[:, [pick[i], 0]], [oob])[0]
        left.append(r[0] - r[1])
    results = {n: {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, list) else v)
                   for k, v in r.items()} for n, r in results.items()}
    summary = dict(raters=raters, pairs=len(recs), resamples=RESAMPLES, old_defaults=names[0], leader=names[lead],
                   in_sample_gain=round(float(rho[lead] - rho[0]), 4),
                   out_of_bag_gain=round(float(np.mean(left)), 4), out_of_bag_gain_ci=[round(v, 4) for v in ci(left)])
    OUT.write_text(json.dumps(dict(summary=summary, configs=results), indent=1) + "\n",
                   encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for n, r in sorted(results.items(), key=lambda x: -x[1]["rho"]):
        print(f"{n:58s} {r['rho']:.3f} {r['vs_old']:+.3f} [{r['vs_old_ci'][0]:+.3f},{r['vs_old_ci'][1]:+.3f}] "
              f"lead[{r['vs_lead_ci'][0]:+.3f},{r['vs_lead_ci'][1]:+.3f}] ari {r['ari']:.3f} {r['ari20']:.3f} "
              f"rec {r['author_recall10']:.3f} ov {r['overlap10']:.2f} k{r['clusters']} res{r['resolution']} mod {r['modularity']:.3f}")


if __name__ == "__main__":
    main()
