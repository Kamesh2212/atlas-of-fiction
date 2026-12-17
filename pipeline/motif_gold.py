"""Motif tags vs the hand-labelled gold set (eval/motif_gold.json: 100 books, first 50 = dev, last 50 = test).
Run from the repo root: python pipeline/motif_gold.py [config.json]
Picks one NLI threshold per motif on dev (best F1, middle of the plateau when several tie; a motif with no dev positive
keeps the config threshold), then prints precision/recall per motif on test for the regex and the NLI tags."""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np

import build_big as bb
from config import load_config
from motifs import nli_scores
from taxonomy import extract_tags

GOLD = bb.REPO / "eval" / "motif_gold.json"


def prf(pred, gold):
    tp = int((pred & gold).sum()); fp = int((pred & ~gold).sum()); fn = int((~pred & gold).sum())
    return tp, fp, fn, tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan")


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    gold = json.loads(GOLD.read_text())
    df, _, _, texts = bb.load(cfg)
    row = {int(w): i for i, w in enumerate(df.Wikipedia_ID)}
    gt = [texts[row[g["wid"]]] for g in gold]
    names = list(cfg.motifs)
    Y = np.array([[m in g["motifs"] for m in names] for g in gold])
    R = np.array([[m in extract_tags(t, cfg.motifs) for m in names] for t in gt])
    S = nli_scores(gt, cfg)
    dev, test = slice(0, 50), slice(50, 100)
    grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
    best = {}
    for j, m in enumerate(names):
        if Y[dev, j].sum() == 0:
            best[m] = cfg.motif_threshold; continue
        f1 = []
        for t in grid:
            tp, fp, fn, p, r = prf(S[dev, j] >= t, Y[dev, j])
            f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        top = grid[np.isclose(f1, max(f1))]; best[m] = round(float(np.median(top)), 2)   # middle of the best-F1 plateau
    print("thresholds picked on dev:", json.dumps(best))
    print(f"\n| motif | gold dev/test | regex P | regex R | NLI P | NLI R | threshold |\n|---|--:|--:|--:|--:|--:|--:|")
    f = lambda v: "n/a" if v != v else f"{v:.2f}"
    for j, m in enumerate(names):
        pr = prf(R[test, j], Y[test, j]); pn = prf(S[test, j] >= best[m], Y[test, j])
        print(f"| {m} | {Y[dev, j].sum()}/{Y[test, j].sum()} | {f(pr[3])} | {f(pr[4])} | {f(pn[3])} | {f(pn[4])} | {best[m]:.2f} |")
    for name, P in (("regex", R), ("NLI", S >= np.array([best[m] for m in names]))):
        tp, fp, fn, p, r = prf(P[test], Y[test])
        print(f"micro {name} (test): P {p:.2f} R {r:.2f}  (tp {tp}, fp {fp}, fn {fn}); tags/book {P[test].sum() / 50:.2f}")


if __name__ == "__main__":
    main()
