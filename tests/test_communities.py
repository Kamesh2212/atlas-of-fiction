"""Checks of pipeline/communities.py and of the sub-community fields in docs/data.json. Run: python tests/test_communities.py"""
import json, sys, tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
import igraph as ig, numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
import communities as cm
from config import Config

# two communities: 0 = two dense blocks of 20 plus 3 loose books tied to the first, 1 = 12 books
rng = np.random.default_rng(0); blocks = [range(0, 20), range(20, 40), range(40, 43), range(43, 55)]
E = [(a, b) for B in blocks for a in B for b in B if a < b and rng.random() < .6] + [(0, 20), (0, 40), (1, 41), (2, 42), (5, 43)]
g = ig.Graph(n=55, edges=E); g.es["weight"] = 1.0
memb = np.r_[np.zeros(43, int), np.ones(12, int)]; cfg = replace(Config(), sub_split=30, sub_min=15)
sub, quality = cm.split(g, memb, cfg)
assert (sub[43:] == -1).all() and set(quality) == {0}
assert Counter(sub[:43].tolist()) == {0: 23, 1: 20} and len(set(sub[:20])) == 1 and (sub[40:43] == sub[0]).all(), sub
print("OK split: blocks found, 3 loose books merged, small community left whole")

titles = [f"Dragon {i}" for i in range(43)] + [f"Murder {i}" for i in range(12)]
tags = [["fantasy"]] * 43 + [["mystery"]] * 12; wids = np.arange(100, 155)
authors = np.array([f"a{i}" for i in range(43)] + ["Christie"] * 7 + [f"b{i}" for i in range(5)])
top, subs = cm.name_all(g, memb, sub, tags, titles, authors, wids, cfg, overrides=None)
c0 = top[0]["central"] - 100
assert top[0]["name"] == f"Fantasy · like Dragon {c0}" and top[1]["name"] == "Mystery · Christie", top
assert [p["size"] for p in subs[0]] == [23, 20] and all("like Dragon " in p["name"] for p in subs[0]), subs
assert cm.auto_name(np.array([0, 43]), 0, np.arange(55), tags, authors, np.array(["x" * 50] + titles[1:]), cfg, False) == \
    "x" * 35 + "… and Murder 0"
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "names.json"
    f.write_text(json.dumps({str(top[0]["central"]): "Dragons", f"sub:{subs[0][1]['central']}": "Part two"}), encoding="utf-8")
    t2, s2 = cm.name_all(g, memb, sub, tags, titles, authors, wids, cfg, overrides=f)
assert t2[0]["name"] == "Dragons" and t2[1] == top[1] and s2[0][1]["name"] == "Part two" and s2[0][0]["name"] == subs[0][0]["name"]
print("OK names: written names apply to the right level; otherwise genre with the main author or the central book")

D = json.loads((REPO / "docs" / "data.json").read_text(encoding="utf-8")); nodes, size = D["nodes"], Counter()
assert all(len(n) == 13 for n in nodes)
for n in nodes:
    size[n[4], n[12]] += 1
for c in D["clusters"]:
    parts = c.get("subs", [])
    assert bool(parts) == (c["size"] > 300), c["name"]
    assert [p["size"] for p in parts] == [size[c["id"], p["id"]] for p in parts]
    assert sum(p["size"] for p in parts) == c["size"] if parts else size[c["id"], -1] == c["size"]
    assert all(p["size"] >= 15 for p in parts) and all(len(x["name"]) <= 80 for x in [c, *parts])
print("OK docs/data.json: sub-communities add up, and every name is short")
