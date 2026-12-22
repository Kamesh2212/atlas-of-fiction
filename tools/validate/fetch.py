"""Wikidata facts for the map's books (public ids only). Writes build/validate/wikidata.json."""
import json, time, urllib.request, urllib.parse
from pathlib import Path
UA = {"User-Agent": "atlas-of-fiction-validation/0.1 (research; https://github.com/Kamesh2212/atlas-of-fiction)"}
OUT = Path("build/validate"); OUT.mkdir(parents=True, exist_ok=True); D = json.loads(Path("docs/data.json").read_text(encoding="utf-8"))
wids = [n[10] for n in D["nodes"]]
PROPS = {"P179": "series", "P155": "follows", "P156": "followed_by", "P144": "based_on", "P921": "main_subject", "P166": "award",
         "P737": "influenced_by", "P840": "location", "P2408": "period", "P674": "characters", "P136": "genre", "P50": "author", "P1433": "published_in"}
def get(url, params):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print("retry", k, e); time.sleep(5 * (k + 1))
    raise SystemExit("failed")
qid = {}
for s in range(0, len(wids), 50):
    r = get("https://en.wikipedia.org/w/api.php", dict(action="query", prop="pageprops", ppprop="wikibase_item", format="json",
                                                         pageids="|".join(map(str, wids[s:s + 50]))))
    for pid, p in r["query"]["pages"].items():
        if "pageprops" in p: qid[int(pid)] = p["pageprops"]["wikibase_item"]
    time.sleep(.2)
print("qids", len(qid), "of", len(wids))
facts = {}; q = list(qid.items())
for s in range(0, len(q), 50):
    r = get("https://www.wikidata.org/w/api.php", dict(action="wbgetentities", props="claims", format="json", ids="|".join(v for _, v in q[s:s + 50])))
    back = {v: w for w, v in q[s:s + 50]}
    for e, ent in r.get("entities", {}).items():
        f = {}
        for p, name in PROPS.items():
            vals = [c["mainsnak"].get("datavalue", {}).get("value") for c in ent.get("claims", {}).get(p, [])]
            vals = [v["id"] for v in vals if isinstance(v, dict) and "id" in v]
            if vals: f[name] = vals
        facts[back.get(e, back.get(ent.get("redirects", {}).get("from", "")))] = dict(qid=e, **f)
    time.sleep(.3)
(OUT / "wikidata.json").write_text(json.dumps(facts), encoding="utf-8")
from collections import Counter
print("books with facts", len(facts), Counter(k for f in facts.values() for k in f if k != "qid"))
