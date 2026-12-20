"""Checks of pipeline/export.py and of docs/api/ against docs/data.json. Run: python tests/test_export.py"""
import json, sys, tempfile, zipfile
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
import export as ex

D, books = ex.read(REPO / "docs" / "data.json")
SUMMARIES = REPO / "data" / "fiction_only_books.csv"


def no_summaries(folder):
    """No 60-character piece from the middle of a plot summary may appear in any file."""
    if not SUMMARIES.exists():
        return print("SKIPPED the summary check: data/fiction_only_books.csv is not here")
    s = pd.read_csv(SUMMARIES).Plot_Summary.dropna().astype(str); s = s[s.str.len() > 300]
    pieces = {t[k:k + 60] for t in s for k in (0, len(t) // 2)}
    for p in folder.rglob("*"):
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        have = pieces.intersection(text[i:i + 60] for i in range(len(text) - 59))
        assert not have, (p.name, list(have)[:3])
    print(f"OK no summary text in {folder.name}/ ({len(pieces):,} pieces looked up)")


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "dist"; ex.write_dist(D, books, out, Path(tmp) / "dist.zip")
    b, e, c, t = (pd.read_csv(out / f"{n}.csv") for n in ("books", "edges", "communities", "tags"))
    assert len(b) == D["stats"]["N"] and len(e) == D["stats"]["edges"] and b.wid.is_unique
    assert set(e.source_wid) | set(e.target_wid) <= set(b.wid)
    degree = pd.concat([e.source_wid, e.target_wid]).value_counts()
    assert (b.wid.map(degree).fillna(0) == b.degree).all()
    assert (e[list(ex.PARTS)].sum(axis=1) == e.weight).all()
    size = c.set_index("id")["size"]; assert size.index.is_unique and len(c) == len(list(ex.communities(D)))
    assert b.community.astype(str).value_counts().to_dict() == size[c[c.parent.isna()].id].to_dict()
    assert b["sub"].dropna().value_counts().to_dict() == size[c[c.parent.notna()].id].to_dict()
    assert t.set_index("tag").books.to_dict() == b.tags.str.split(";").explode().value_counts().to_dict()
    assert all(a == x["title"] for a, x in zip(pd.read_csv(out / "books.csv", keep_default_na=False).title, books))
    assert sorted(Path(n).name for n in zipfile.ZipFile(Path(tmp) / "dist.zip").namelist()) == sorted(p.name for p in out.iterdir())
    assert "{" not in "".join((out / n).read_text(encoding="utf-8") for n in ("README.md", "LICENSE-DATA", "SCHEMA.md"))
    for name, frame in (("books", b), ("edges", e), ("communities", c), ("tags", t)):       # every column is documented
        section = (out / "SCHEMA.md").read_text(encoding="utf-8").split(f"## {name}.csv")[1].split("\n## ")[0]
        listed = [x.strip() for line in section.splitlines() if line.startswith("| ") and "Column" not in line for x in line.split("|")[1].split(",")]
        assert listed == list(frame.columns), (name, listed)
    print("OK dist: counts, degrees, score parts, community sizes, tags, zip and column docs")
    no_summaries(out)

API = REPO / "docs" / "api" / ex.VERSION
load = lambda name: json.loads((API / name).read_text(encoding="utf-8"))
files = {int(p.stem): json.loads(p.read_text(encoding="utf-8")) for p in (API / "books").iterdir()}
assert set(files) == {x["wid"] for x in books} == {x["wid"] for x in load("search.json")}
assert load("communities.json") == list(ex.communities(D))
index = load("index.json"); ids = {c["id"] for c in load("communities.json")}
assert (index["books"], index["edges"], index["communities"]) == tuple(D["stats"][k] for k in ("N", "edges", "clusters"))
wid = [x["wid"] for x in books]
links = {(wid[a], wid[b]): (w, tuple(parts)) for a, b, w, *parts in D["edges"]}; links.update({(b, a): v for (a, b), v in links.items()})
seen = 0
for x in books:
    f = files[x["wid"]]
    assert all(f[k] == x[k] for k in ("wid", "title", "author", "year", "tags", "confidence")) and f["community"] == str(x["community"])
    assert f["community"] in ids and (f["sub"] is None or f["sub"] in ids) and len(f["neighbours"]) == x["degree"]
    for n in f["neighbours"]:
        assert n["title"] == files[n["wid"]]["title"]
        assert links[f["wid"], n["wid"]] == (n["weight"], tuple(n["components"][k] for k in ex.PARTS)); seen += 1
assert seen == 2 * len(D["edges"])
print(f"OK docs/api: {len(files):,} book files match docs/data.json, every neighbour exists")
no_summaries(API)
