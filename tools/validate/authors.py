import json, time, urllib.request, urllib.parse, unicodedata, re
from pathlib import Path
import pandas as pd
UA = {"User-Agent": "atlas-of-fiction-validation/0.1 (research; https://github.com/Kamesh2212/atlas-of-fiction)"}
F = {int(k): v for k, v in json.loads(Path("build/validate/wikidata.json").read_text()).items() if k != "None"}
q = sorted({a for f in F.values() for a in f.get("author", [])}); lab = {}
for s in range(0, len(q), 50):
    url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(dict(action="wbgetentities", props="labels|aliases", languages="en", format="json", ids="|".join(q[s:s+50])))
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
    for k, e in r["entities"].items():
        lab[k] = [e.get("labels", {}).get("en", {}).get("value", "")] + [a["value"] for a in e.get("aliases", {}).get("en", [])]
    time.sleep(.3)
norm = lambda s: re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower())
last = lambda s: norm(str(s).split()[-1]) if str(s).split() else ""
df = pd.read_csv("data/fiction_only_books.csv").drop_duplicates("Wikipedia_ID").set_index("Wikipedia_ID")
D = json.loads(Path("docs/data.json").read_text(encoding="utf-8")); bad = []; n = 0
for x in D["nodes"]:
    w, ours = x[10], x[1]; f = F.get(w)
    if not f or not f.get("author") or not ours: continue
    names = [nm for a in f["author"] for nm in lab.get(a, []) if nm]; n += bool(names)
    if any(names) and not any(last(ours) == last(nm) or norm(ours) == norm(nm) for nm in names): bad.append((x[0], ours, names[:2]))
print(f"checked {n}, author differs from Wikidata: {len(bad)} ({len(bad)/n:.1%})")
for b in bad[:25]: print("  ", b)
json.dump(bad, open("build/validate/author_mismatch.json", "w", encoding="utf-8"), ensure_ascii=False)
