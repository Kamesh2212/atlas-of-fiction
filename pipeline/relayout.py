"""Community-first 3D layout: each community gets a sphere (radius ~ size^(1/3)), spheres are packed without overlap
by a meta-graph force layout + overlap resolution, nodes are laid out (DrL/FR) inside their sphere.
Step 2. Reads build/data.json (graph + communities), writes docs/data.json (the live site's data) with new positions.
Run from the repo root: python pipeline/relayout.py [--in build/data.json] [--out docs/data.json]
Only positions, centres and cluster radii change; every other field is passed through."""
import argparse, json, random
from pathlib import Path
import numpy as np, igraph as ig

REPO = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src", type=Path, default=REPO / "build" / "data.json")
ap.add_argument("--out", dest="dst", type=Path, default=REPO / "docs" / "data.json")
args = ap.parse_args()
SRC, DST = args.src, args.dst
D = json.loads(SRC.read_text(encoding="utf-8"))
N, K = len(D["nodes"]), len(D["clusters"])
cl = np.array([n[4] for n in D["nodes"]])
E = np.array([[a, b, w / 100] for a, b, w, *_ in D["edges"]])
rng = np.random.default_rng(3); ig.set_random_number_generator(random.Random(3))      # same input, same layout

# ---- inside each community ----
radius = np.array([19 * (cl == c).sum() ** (1 / 3) + 10 for c in range(K)])
intra = {c: [] for c in range(K)}
for a, b, w in E:
    a, b = int(a), int(b)
    if cl[a] == cl[b]: intra[cl[a]].append((a, b, w))
local = np.zeros((N, 3))
for c in range(K):
    idx = np.where(cl == c)[0]; n = len(idx)
    if n == 1: continue
    loc = {v: i for i, v in enumerate(idx)}
    ed = [(loc[a], loc[b]) for a, b, _ in intra[c]]; w = [x for *_, x in intra[c]]
    if not ed:
        P = rng.normal(size=(n, 3))
    else:
        sg = ig.Graph(n=n, edges=ed, directed=False)
        P = np.array((sg.layout_drl(weights=w, dim=3) if n >= 60 else sg.layout_fruchterman_reingold(weights=w, dim=3, niter=600)).coords)
    P = P - np.median(P, 0); r = np.linalg.norm(P, axis=1)
    P *= radius[c] * .85 / (np.percentile(r, 90) + 1e-9)
    r = np.linalg.norm(P, axis=1); P *= np.minimum(1, radius[c] * 1.35 / np.maximum(r, 1e-9))[:, None]   # tame stragglers
    local[idx] = P
print("local layouts done")

# ---- place the spheres ----
W = np.zeros((K, K))
for a, b, w in E:
    a, b = int(a), int(b)
    if cl[a] != cl[b]: W[cl[a], cl[b]] += w; W[cl[b], cl[a]] += w
me = [(i, j) for i in range(K) for j in range(i + 1, K) if W[i, j] > 0]
mg = ig.Graph(n=K, edges=me, directed=False)
C = np.array(mg.layout_fruchterman_reingold(weights=[np.sqrt(W[i, j]) for i, j in me], dim=3, niter=2000).coords)
C = (C - C.mean(0)) / (C.std() + 1e-9) * 380
for it in range(1500):
    moved = False
    for i in range(K):
        for j in range(i + 1, K):
            d = C[j] - C[i]; dist = np.linalg.norm(d) + 1e-9; need = radius[i] + radius[j] + 30
            if dist < need:
                push = d / dist * (need - dist) / 2; C[i] -= push; C[j] += push; moved = True
    C *= .9995                                   # gentle compaction so detached groups stay near
    if not moved and it > 100: break
nrm = np.linalg.norm(C, axis=1, keepdims=True); C = C / np.maximum(1, nrm / 1100)
print("extent", round(float(np.linalg.norm(C, axis=1).max())), "overlaps left:", sum(np.linalg.norm(C[i] - C[j]) < radius[i] + radius[j] for i in range(K) for j in range(i + 1, K)))

pos = local + C[cl]
for i, n in enumerate(D["nodes"]): n[8] = [round(float(v), 1) for v in pos[i]]
for c in range(K): D["clusters"][c]["c"] = [round(float(v), 1) for v in C[c]]; D["clusters"][c]["r"] = round(float(radius[c]), 1)
for c, d in enumerate(D["clusters"]):
    for s in d.get("subs", []):
        s["c"] = [round(float(v), 1) for v in np.median(pos[[i for i in np.where(cl == c)[0] if D["nodes"][i][12] == s["id"]]], 0)]
DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(json.dumps(D, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("wrote", DST, f"{DST.stat().st_size/1e6:.2f} MB")
