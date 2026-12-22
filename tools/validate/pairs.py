"""Evidence pairs from build/validate/wikidata.json -> eval/evidence_pairs.json (ids only)."""
import json, itertools
from collections import defaultdict
from pathlib import Path
F = {int(k): v for k, v in json.loads(Path("build/validate/wikidata.json").read_text()).items() if k != "None"}
q2w = {v["qid"]: w for w, v in F.items()}
def same_author(a, b): return bool(set(F[a].get("author", [])) & set(F[b].get("author", [])))
pairs = {}
def add(kind, a, b):
    if a == b: return
    k = (min(a, b), max(a, b)); full = kind + (" (same author)" if same_author(a, b) else " (different authors)")
    pairs.setdefault(k, full)           # first kind wins: sequel before series before character
for w, f in F.items():
    for q in f.get("follows", []) + f.get("followed_by", []):
        if q in q2w: add("sequel", w, q2w[q])
for prop, kind, cap in (("series", "same series", 40), ("characters", "shared character", 40), ("based_on", "based on the same work", 40),
                        ("main_subject", "same main subject", 60)):
    by = defaultdict(list)
    for w, f in F.items():
        for q in f.get(prop, []): by[q].append(w)
    for q, ws in by.items():
        if 2 <= len(ws) <= cap:
            for a, b in itertools.combinations(sorted(ws), 2): add(kind, a, b)
for w, f in F.items():                  # one book based on another that is on the map
    for q in f.get("based_on", []):
        if q in q2w: add("adaptation or retelling", w, q2w[q])
HAND = [(55438, 854386), (55438, 1259759), (3826722, 31584), (220272, 2423068), (234555, 23454753), (23454753, 165026), (18580673, 7923),
        (6921, 7923), (55435, 55438), (588734, 3179753), (240335, 1964153), (58901, 28426), (43023, None)]
cand = [w for w, f in F.items()]
D = json.loads(Path("docs/data.json").read_text(encoding="utf-8")); cw = next(n[10] for n in D["nodes"] if n[0].startswith("Candide"))
HAND[-1] = (43023, cw)                  # Gulliver's Travels and Candide
for a, b in HAND:
    pairs[(min(a, b), max(a, b))] = "literary influence or response, hand list (different authors)"
from collections import Counter
print(Counter(pairs.values()))
Path("eval/evidence_pairs.json").write_text(json.dumps(dict(
    source="Wikidata (CC0), retrieved 2026-12-22 via the Wikipedia page ids; properties P155/P156 (sequel), P179 (series), P674 (characters), P144 (based on), P921 (main subject), P50 (author)",
    pairs=[dict(a=a, b=b, kind=k) for (a, b), k in sorted(pairs.items())]), separators=(",", ":")), encoding="utf-8")
