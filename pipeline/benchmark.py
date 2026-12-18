"""Similarity benchmark (design D5): how well does S rank the rated pairs?
Uses the owner's ratings (eval/pairs.json) if present, else the stand-in AI ratings (eval/pairs_ai.json).
Run from the repo root: python pipeline/benchmark.py [--config c.json]"""
import argparse, json
import numpy as np
from scipy.stats import spearmanr

from build_big import REPO, load, embed, pair_scores
from config import Config, load_config

PAIRS = REPO / "eval" / "pairs.json"            # rated by a person
PAIRS_AI = REPO / "eval" / "pairs_ai.json"      # rated by Claude; ignored once PAIRS exists
KEYS = {"a_wid", "b_wid", "rating", "repeat"}


def load_pairs(path):
    """The labelled records; refuses any extra field so that no summary text can ride along."""
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    for r in records:
        if set(r) != KEYS:
            raise ValueError(f"{path.name}: each record needs exactly {sorted(KEYS)}, got {sorted(r)}")
    return records


def _rho(x, y):
    """Spearman correlation; nan when it is undefined (under 2 values, or one side constant)."""
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def spearman_for(cfg: Config) -> dict | None:
    """None without a ratings file, else {"rho", "n", "self_agreement", "raters"}; raters is "human" or "AI".
    rho: ratings vs S under cfg over the n first-time pairs whose books are both in cfg's corpus.
    self_agreement: Spearman between the first and the repeated rating of the repeated pairs (nan without repeats)."""
    path, raters = (PAIRS, "human") if PAIRS.exists() else (PAIRS_AI, "AI")
    if not path.exists():
        return None
    records = load_pairs(path)
    pair = lambda r: frozenset((r["a_wid"], r["b_wid"]))
    first = {pair(r): r for r in records if not r["repeat"]}
    again = [(first[pair(r)]["rating"], r["rating"]) for r in records if r["repeat"] and pair(r) in first]

    df, tags, _, texts = load(cfg)
    E = embed(texts, cfg)
    row = {int(w): i for i, w in enumerate(df.Wikipedia_ID)}
    used = [r for r in first.values() if r["a_wid"] in row and r["b_wid"] in row]
    S = pair_scores(df, tags, texts, E, cfg, [row[r["a_wid"]] for r in used], [row[r["b_wid"]] for r in used])
    return dict(rho=_rho(S.tolist(), [r["rating"] for r in used]), n=len(used),
                self_agreement=_rho([a for a, _ in again], [b for _, b in again]), raters=raters)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="JSON file overriding fields of pipeline/config.py")
    result = spearman_for(load_config(ap.parse_args().config))
    print(result if result else f"no labels yet: {PAIRS} and {PAIRS_AI.name} are missing (see eval/README.md)")
