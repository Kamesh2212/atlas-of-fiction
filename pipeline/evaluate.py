"""Score experiment configs against the defaults (design/DESIGN.md, D5). No layout.
Run from the repo root: python pipeline/evaluate.py [config.json ...]     (default: experiments/*.json)
The defaults are always scored too. Writes build/eval/<name>/{data,metrics}.json, eval/REPORT.md and eval/results.json.
Text in eval/REPORT.md from the NOTES marker down is hand-written and is kept on reruns."""
import argparse, json, sys
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np

import build_big as bb
from config import load_config

try:
    from benchmark import spearman_for          # added by T3
except ImportError:
    spearman_for = lambda cfg: None

OUT = bb.REPO / "eval"
BUILD = bb.REPO / "build" / "eval"
TOP = 10
NOTES = "<!-- NOTES: hand-written below this line, kept by evaluate.py -->"

# (results key, table header, how to read it)
COLUMNS = [
    ("edges", "edges", "size of the sparse graph; more edges means fewer neighbour pairs were already mutual."),
    ("clusters", "clusters", "Leiden communities; context only, neither high nor low is better."),
    ("resolution", "resolution", "value picked from the sweep; rows that differ here are not like-for-like on clusters."),
    ("modularity", "modularity", "how separated the clusters are on that run's own graph; higher is tidier, not necessarily truer."),
    ("ari", "ARI", "agreement of the clustering across 5 Leiden seeds (1 = identical); higher is more stable."),
    ("purity", "purity", "mean share of a cluster's books with its commonest genre. **Circular** (marked †) wherever genre is in the score."),
    ("overlap10", "overlap@10", "share of each book's 10 nearest neighbours also found by the defaults (1 = map unchanged); distance moved, not quality."),
    ("author_recall10", "author recall@10", "share of an author's other books (out of at most 10) in a book's top 10, scored with the author bonus off; higher is better, a weak proxy."),
    ("benchmark_rho", "benchmark ρ", "Spearman correlation with the pair ratings; higher is better. \"AI\" means rated by Claude (`eval/pairs_ai.json`), not by a person; n/a without ratings."),
]


def author_recall(topi, authors):
    """Mean over books whose author has other books: hits in the top 10 / min(10, other books)."""
    _, code, count = np.unique(authors, return_inverse=True, return_counts=True)
    others = np.where(authors != "", count[code] - 1, 0)
    hits = ((code[topi[:, :TOP]] == code[:, None]) & (others[:, None] > 0)).sum(1)
    has = others > 0
    return float(np.mean(hits[has] / np.minimum(others[has], TOP))), int(has.sum())


def overlap(a, b):
    """Mean shared share of the top-10 lists; a and b map book id -> set of neighbour ids."""
    return float(np.mean([len(a[i] & b[i]) / TOP for i in a.keys() & b.keys()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="*", type=Path, help="config JSON files (default: experiments/*.json)")
    args = ap.parse_args()
    paths = args.configs or sorted((bb.REPO / "experiments").glob("*.json"))
    names = [p.stem for p in paths]
    if "defaults" in names or len(set(names)) != len(names):
        raise SystemExit("config file names must be unique and not 'defaults'")
    runs = [("defaults", load_config())] + [(p.stem, load_config(p)) for p in paths]

    books, embeddings, sims = {}, {}, {}        # shared between configs

    def similar(cfg):
        lk = (cfg.min_words, cfg.max_chars)
        if lk not in books:
            books[lk] = bb.load(cfg)
        df, tags, dom, texts = books[lk]
        ek = (*lk, cfg.model, cfg.embed_mode, cfg.embed_window, cfg.embed_stride)
        if ek not in embeddings:
            embeddings[ek] = bb.embed(texts, cfg)
        sk = json.dumps(asdict(cfg), sort_keys=True)
        if sk not in sims:
            sims[sk] = bb.similarity(df, tags, texts, embeddings[ek], cfg)
        return df, tags, dom, sims[sk]

    results, base = {}, None
    for name, cfg in runs:
        bb.log("=== config", name)
        df, tags, dom, (topi, tops, vocab) = similar(cfg)
        g, E_list, W = bb.build_graph(topi, tops, cfg)
        memb, mod, ari, res, sweep = bb.cluster(g, cfg)
        m = bb.metrics(g, memb, mod, ari, tags, dom, cfg)

        out = BUILD / name
        out.mkdir(parents=True, exist_ok=True)
        bb.export(out / "data.json", df, tags, vocab, topi, tops, E_list, W, memb, m, np.zeros((len(df), 3), np.float32), cfg)
        (out / "metrics.json").write_text(json.dumps(dict(stats=m["stats"], resolution=res, sweep=sweep, config=asdict(cfg),
                                                          embedding=bb.embed_info(len(df), cfg)),
                                                     indent=1), encoding="utf-8")

        wid = df.Wikipedia_ID.to_numpy()
        near = {int(wid[i]): set(wid[row].tolist()) for i, row in enumerate(topi[:, :TOP])}
        base = base or near
        no_bonus = similar(replace(cfg, author_bonus=0.0))[3][0]
        recall, n_recall = author_recall(no_bonus, df.ak.to_numpy().astype(str))
        bench = spearman_for(cfg)

        s = m["stats"]
        genre_in_score = cfg.genre_weight > 0 and min(cfg.a_default, cfg.a_short, cfg.a_no_tags) < 1
        results[name] = dict(books=s["N"], edges=s["edges"], clusters=s["clusters"], resolution=res,
                             modularity=s["modularity"], ari=s["ari"], purity=s["purity"],
                             purity_circular=genre_in_score, overlap10=round(overlap(near, base), 3),
                             author_recall10=round(recall, 3), author_recall_books=n_recall,
                             benchmark_rho=round(bench["rho"], 3) if bench else None,
                             benchmark_n=bench["n"] if bench else None,
                             benchmark_raters=bench["raters"] if bench else None)
    write(results)


def cell(key, r):
    v = r[key]
    if v is None:
        return "n/a"
    if key == "benchmark_rho":
        return f"{v:.3f} (n={r['benchmark_n']}, {r['benchmark_raters']})"
    if key == "purity":
        return f"{v:.3f}" + (" †" if r["purity_circular"] else "")
    if key == "resolution":
        return str(v)
    return f"{v:.3f}" if isinstance(v, float) else f"{v:,}"


def write(results):
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    head = ["config"] + [h for _, h, _ in COLUMNS]
    d = results["defaults"]
    lines = ["# Evaluation report", "",
             "Generated by `python pipeline/evaluate.py` (metrics: `design/DESIGN.md`, D5). Configs are in `experiments/`.",
             f"{d['books']:,} books; author recall is averaged over the {d['author_recall_books']:,} whose author has another book.", "",
             "| " + " | ".join(head) + " |", "|---" + "|--:" * (len(head) - 1) + "|"]
    lines += ["| " + " | ".join([name] + [cell(k, r) for k, _, _ in COLUMNS]) + " |" for name, r in results.items()]
    lines += ["", "† circular: genre is part of the similarity score.", "", "## How to read each metric", ""]
    lines += [f"- **{h}**: {note}" for _, h, note in COLUMNS]
    path = OUT / "REPORT.md"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    notes = old.split(NOTES, 1)[1] if NOTES in old else "\n"
    path.write_text("\n".join(lines) + "\n\n" + NOTES + notes, encoding="utf-8")
    bb.log("wrote", path)
    enc = sys.stdout.encoding or "utf-8"                     # Windows consoles may lack † and ρ
    print("\n".join(lines).encode(enc, "replace").decode(enc))


if __name__ == "__main__":
    main()
