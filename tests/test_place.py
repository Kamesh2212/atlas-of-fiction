"""Checks of package/ (T15): 50 random books, each left out of the map and placed from its own data.
Run: python tests/test_place.py     (needs data/, the cached embeddings, build/atlas-place-v1.zip and the bge-m3 model; minutes on a CPU)"""
import os, sys, time, warnings
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "pipeline"), str(REPO / "package")]
import build_big as bb, export_place
from config import Config

os.environ["ATLAS_OF_FICTION_DATA"] = str(REPO / "build" / export_place.NAME)
import atlas_of_fiction as af

cfg = Config(); df, tags, _, texts = bb.load(cfg); E = bb.embed(texts, cfg); f = bb._features(df, tags, texts, E, cfg)
pick = np.random.default_rng(0).choice(len(df), 50, replace=False); every = np.arange(len(df))
atlas = af._atlas(); assert atlas.wid == df.Wikipedia_ID.tolist()
atlas.embed("load the model first")
overlap, drift, secs = [], [], []
for i in pick:
    parts = bb.pair_scores(df, tags, texts, E, cfg, np.full(len(df), i), every, parts=True, f=f)
    full = parts.sum(1); full[i] = -1                                   # the map's score, author bonus included
    old = set(np.argsort(-full)[:10]); year = None if np.isnan(df.year[i]) else int(df.year[i])
    start = time.time()
    got = af.place(df.Title[i], df.Plot_Summary[i], tags[i], year, exclude=[df.Wikipedia_ID[i]])
    secs.append(time.time() - start)
    assert len(got) == 10 and df.Wikipedia_ID[i] not in [w for w, *_ in got]
    row = {w: k for k, w in enumerate(atlas.wid)}
    overlap.append(len(old & {row[w] for w, *_ in got}) / 10)
    drift.append(max(abs(s - parts[row[w], :4].sum()) for w, _, s in got))
print(f"overlap@10 with the original neighbours: mean {np.mean(overlap):.3f}, lowest {min(overlap):.1f}; "
      f"largest score difference {max(drift):.4f}; {np.mean(secs):.1f} s per call (slowest {max(secs):.1f})")
assert np.mean(overlap) >= .6 and max(drift) < .01
print("OK 50 left-out books find their neighbours again, with the map's scores")

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    got = af.place("A Test", "A detective investigates a murder on a space station. " * 6, ["Sci-Fi", "no such genre"], 1999, k=3)
assert len(got) == 3 and any("no such genre" in str(x.message) for x in w) and not any("sci-fi" in str(x.message).lower() for x in w)
try:
    af._check(REPO / "README.md"); raise SystemExit("a wrong file passed the checksum")
except ValueError:
    print("OK unknown genres warn, aliases work, a wrong data file is refused")
