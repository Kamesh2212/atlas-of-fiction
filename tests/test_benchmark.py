"""Run from the repo root: python tests/test_benchmark.py
1. What label.html exports contains no summary text (needs node).
2. spearman_for on a synthetic pairs file in a temp folder (needs data/ and, ideally, cached embeddings)."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))


def test_export_has_no_summaries():
    node = shutil.which("node")
    if not node:
        return print("SKIP export test: node not found")
    page = (REPO / "tools" / "label.html").read_text(encoding="utf-8")
    block = page[page.index("/* export-start"):page.index("/* export-end */")]
    secret = "SECRET-SUMMARY-TEXT"
    pairs = [dict(a_wid=1, b_wid=2, repeat=False, summary=secret, title=secret),
             dict(a_wid=3, b_wid=4, repeat=False, summary=secret),
             dict(a_wid=2, b_wid=1, repeat=True, summary=secret)]
    js = block + f"\nconsole.log(JSON.stringify(exportRecords({json.dumps(pairs)}, {{0: 5, 2: 4}})))"
    out = subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout
    assert secret not in out
    assert json.loads(out) == [dict(a_wid=1, b_wid=2, rating=5, repeat=False),
                               dict(a_wid=2, b_wid=1, rating=4, repeat=True)]     # unrated pair left out
    print("OK export: ids, ratings and repeat flags only")


def test_spearman_for():
    import numpy as np
    import benchmark
    from build_big import similarity
    from config import Config
    if not (REPO / "data" / "fiction_only_books.csv").exists():
        return print("SKIP spearman test: data/fiction_only_books.csv not found")
    cfg = Config()
    df, tags, _, texts = benchmark.load(cfg)
    E = benchmark.embed(texts, cfg)
    wid = df.Wikipedia_ID.astype(int).tolist()
    a, b = list(range(0, 50)), list(range(100, 150))
    S = benchmark.pair_scores(df, tags, texts, E, cfg, a, b)
    ratings = np.empty(50, int); ratings[np.argsort(S)] = np.arange(50)       # same order as S, so rho = 1
    records = [dict(a_wid=wid[i], b_wid=wid[j], rating=int(r), repeat=False) for i, j, r in zip(a, b, ratings)]
    records += [dict(r, a_wid=r["b_wid"], b_wid=r["a_wid"], repeat=True) for r in records[:5]]
    records.append(dict(a_wid=-1, b_wid=wid[0], rating=3, repeat=False))      # unknown book: not counted

    real = benchmark.PAIRS, benchmark.PAIRS_AI
    with tempfile.TemporaryDirectory() as tmp:
        benchmark.PAIRS, benchmark.PAIRS_AI = Path(tmp) / "pairs.json", Path(tmp) / "pairs_ai.json"
        try:
            assert benchmark.spearman_for(cfg) is None
            benchmark.PAIRS_AI.write_text(json.dumps([dict(r, rating=-r["rating"]) for r in records]), encoding="utf-8")
            ai = benchmark.spearman_for(cfg)                              # the stand-in, until a person has rated
            benchmark.PAIRS.write_text(json.dumps(records), encoding="utf-8")
            got = benchmark.spearman_for(cfg)
            benchmark.PAIRS.write_text(json.dumps([dict(records[0], summary="x")]), encoding="utf-8")
            try:
                benchmark.spearman_for(cfg)
                raise AssertionError("extra field accepted")
            except ValueError:
                pass
        finally:
            benchmark.PAIRS, benchmark.PAIRS_AI = real
    assert ai["raters"] == "AI" and abs(ai["rho"] + 1) < 1e-9, ai
    assert got["raters"] == "human" and got["n"] == 50 and abs(got["rho"] - 1) < 1e-9 and abs(got["self_agreement"] - 1) < 1e-9, got

    # the pair scorer is the same formula as the block scorer behind the map
    topi, tops, _ = similarity(df, tags, texts, E, cfg)
    again = benchmark.pair_scores(df, tags, texts, E, cfg, np.repeat(np.arange(len(df)), 3), topi[:, :3].ravel())
    assert np.abs(again - tops[:, :3].ravel()).max() < 1e-5
    print("OK spearman_for and pair_scores:", got)


def test_committed_labels_are_clean():
    import benchmark
    for path in (benchmark.PAIRS, benchmark.PAIRS_AI):
        if path.exists():
            benchmark.load_pairs(path)
            print(f"OK eval/{path.name} has only the allowed fields")


if __name__ == "__main__":
    test_export_has_no_summaries()
    test_spearman_for()
    test_committed_labels_are_clean()
