"""Export the live map as documented CSV files (design/DESIGN.md, T13) and as a static JSON API (T14).
Run from the repo root:
  python pipeline/export.py          docs/data.json -> dist/ and build/atlas-of-fiction-data-v1.zip
  python pipeline/export.py --api    docs/data.json -> docs/api/v1/
Reads only published data, so no plot summary can get into the output."""
import argparse, csv, json, shutil, zipfile
from collections import Counter
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE = "https://kamesh2212.github.io/atlas-of-fiction/"
PARTS = ("plot", "genre", "motif", "era", "author")
LICENCE = "CC BY-SA 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SOURCE = "CMU Book Summary Dataset (Bamman and Smith 2013), derived from Wikipedia"
VERSION = "v1"


def read(path):
    D = json.loads(path.read_text(encoding="utf-8"))
    if D.get("schema") != 2 or len(D["nodes"][0]) < 13 or len(D["edges"][0]) < 8:
        raise SystemExit(f"{path} lacks fields this export needs (schema 2 with sub and score parts)")
    keys = ("title", "author", "year", "tags", "community", "degree", "bridge", "betweenness", "pos", "similar", "wid", "confidence", "sub")
    books = [dict(zip(keys, n)) for n in D["nodes"]]
    for b in books:
        b["tags"] = [D["tags"][t] for t in b["tags"]]
        b["year"] = b["year"] or None
        b["sub"] = None if b["sub"] < 0 else b["sub"]
    return D, books


def communities(D):
    """Communities, each followed by its sub-communities. A sub-community's id is "<community>_<sub>": a dot would be read as a decimal
    number, and 3.1 and 3.10 would become the same."""
    for c in D["clusters"]:
        yield dict(id=str(c["id"]), parent=None, name=c["name"], size=c["size"])
        for s in c.get("subs", []):
            yield dict(id=f"{c['id']}_{s['id']}", parent=str(c["id"]), name=s["name"], size=s["size"])


def table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)


SCHEMA = """# Columns
CSV files are UTF-8, comma separated, with a header row. Empty cells mean unknown or not applicable.
`wid` is the book's Wikipedia page id in the CMU dataset: use it to join files and to link to the map (`{site}?book=<wid>`).

## books.csv
| Column | Type | Meaning |
|---|---|---|
| wid | int | Stable book id. |
| title, author | text | As in the source dataset; author is empty if unknown. |
| year | int | Publication year; empty if unknown. Taken from the source as is, so a few are wrong (*The Wizard of London* has 1005). |
| community | int | `id` of the book's community in `communities.csv`. |
| sub | text | `id` of its sub-community (`<community>_<n>`); empty if the community is not split. |
| confidence | int, 0-100 | Share of repeated clustering runs that put the book in this community. |
| degree | int | Number of edges at the book. |
| betweenness | float, 0-1 | Shortest-path betweenness divided by the largest in the graph, 3 decimals. |
| bridge | float, 0-1 | How spread its neighbours are over communities (0 = all in one), 2 decimals. |
| x, y, z | float | Position on the 3D map, in arbitrary units. Distances between communities are a drawing choice, not a measure. |
| tags | text | Genre tags, `;`-joined, at most 8. |

## edges.csv
One undirected link between similar books per row: all mutual 10-nearest-neighbour pairs plus each book's best neighbour.
| Column | Type | Meaning |
|---|---|---|
| source_wid, target_wid | int | The two books. The order has no meaning. |
| weight | int | Similarity x100; at most 106, because of the same-author bonus. |
| plot, genre, motif, era, author | int | The parts of the weight: plot text, genre tags, narrative motifs, publication era, same author. They add up to `weight`. |

## communities.csv
| Column | Type | Meaning |
|---|---|---|
| id | text | Community (`3`) or sub-community (`3_1`). Ids change when the map is rebuilt. |
| parent | int | Community that a sub-community belongs to; empty for communities. |
| name | text | Generated from genre tags and frequent summary words, unless named by hand. |
| size | int | Number of books. |

## tags.csv
| Column | Type | Meaning |
|---|---|---|
| tag | text | Genre tag, lower case. |
| books | int | Books carrying the tag in `books.csv` (which keeps at most 8 tags per book). |

## metrics.json
Headline numbers of the map: books (`N`), `edges`, `clusters`, `modularity`, `ari` (agreement between clustering reruns),
`consensus_ari` and `purity` (circular: genre is part of the similarity score).
"""

README = """# Atlas of Fiction: data {version}

{N:,} novels, {E:,} similarity links and {C} communities ({S} sub-communities), exported on {today} from the map at {site}

- `books.csv`, `edges.csv`, `communities.csv`, `tags.csv`, `metrics.json`: the data. Columns are described in `SCHEMA.md`.
- `LICENSE-DATA`: {licence}, with attribution.

```python
import pandas as pd
books, edges = pd.read_csv("books.csv"), pd.read_csv("edges.csv")
```

Plot summaries are not included; get them from the CMU Book Summary Dataset, https://www.cs.cmu.edu/~dbamman/booksummaries.html.
The links are the output of a model, not human judgements. See `eval/REPORT.md` in https://github.com/Kamesh2212/atlas-of-fiction.
"""

LICENCE_TEXT = """The Atlas of Fiction data is licensed under the Creative Commons Attribution-ShareAlike 4.0 International licence
({licence}): {url}

You may share and adapt it, also commercially, if you give credit, link the licence, say if you changed anything, and share
adaptations under the same licence.

Attribution:
- Atlas of Fiction, {site}
- Book titles, authors, years and genre tags: CMU Book Summary Dataset, David Bamman and Noah Smith (2013), "New Alignment
  Methods for Discriminative Book Summarization", https://www.cs.cmu.edu/~dbamman/booksummaries.html
- which takes them from Wikipedia (its contributors, CC BY-SA) and Freebase (CC BY).

Changes to the source: books without a fiction genre or with a very short summary were left out, genre tags were normalised, and
similarity links, communities, names, positions and scores were computed.
"""


def write_dist(D, books, out, zpath):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    wid = [b["wid"] for b in books]
    table(out / "books.csv", ["wid", "title", "author", "year", "community", "sub", "confidence", "degree", "betweenness", "bridge", "x", "y", "z", "tags"],
          [[b["wid"], b["title"], b["author"], b["year"], b["community"], "" if b["sub"] is None else f"{b['community']}_{b['sub']}",
            b["confidence"], b["degree"], b["betweenness"], b["bridge"], *b["pos"], ";".join(b["tags"])] for b in books])
    table(out / "edges.csv", ["source_wid", "target_wid", "weight", *PARTS], [[wid[a], wid[b], *rest] for a, b, *rest in D["edges"]])
    rows = list(communities(D))
    table(out / "communities.csv", ["id", "parent", "name", "size"], [list(r.values()) for r in rows])
    used = Counter(t for b in books for t in b["tags"])
    table(out / "tags.csv", ["tag", "books"], sorted(used.items(), key=lambda x: (-x[1], x[0])))
    (out / "metrics.json").write_text(json.dumps(D["stats"], indent=1) + "\n", encoding="utf-8")
    info = dict(version=VERSION, site=SITE, licence=LICENCE, url=LICENCE_URL, today=date.today().isoformat(), N=len(books),
                E=len(D["edges"]), C=len(D["clusters"]), S=sum(r["parent"] is not None for r in rows))
    for name, text in (("SCHEMA.md", SCHEMA), ("README.md", README), ("LICENSE-DATA", LICENCE_TEXT)):
        for k, v in info.items():
            text = text.replace("{" + k + (":," if k in "NE" else "") + "}", f"{v:,}" if k in "NE" else str(v))
        (out / name).write_text(text, encoding="utf-8")
    zpath.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(out.iterdir()):
            z.write(p, f"atlas-of-fiction-data-{VERSION}/{p.name}")
    print(f"wrote {out} ({len(books):,} books, {len(D['edges']):,} edges) and {zpath} ({zpath.stat().st_size / 1e6:.2f} MB)")


def write_api(D, books, out):
    if out.exists():
        shutil.rmtree(out)
    (out / "books").mkdir(parents=True)
    dump = lambda path, x: path.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    near = [[] for _ in books]
    for a, b, w, *parts in D["edges"]:
        for i, j in ((a, b), (b, a)):
            near[i].append(dict(wid=books[j]["wid"], title=books[j]["title"], weight=w, components=dict(zip(PARTS, parts))))
    sub = lambda b: None if b["sub"] is None else f"{b['community']}_{b['sub']}"
    for b, links in zip(books, near):
        dump(out / "books" / f"{b['wid']}.json",
             dict(wid=b["wid"], title=b["title"], author=b["author"], year=b["year"], community=str(b["community"]), sub=sub(b),
                  confidence=b["confidence"], tags=b["tags"], neighbours=sorted(links, key=lambda x: (-x["weight"], x["wid"]))))
    dump(out / "communities.json", list(communities(D)))
    dump(out / "search.json", [dict(wid=b["wid"], title=b["title"], author=b["author"], year=b["year"]) for b in books])
    dump(out / "index.json", dict(version=VERSION, generated=date.today().isoformat(), books=len(books), edges=len(D["edges"]),
                                  communities=len(D["clusters"]), licence=LICENCE, licence_url=LICENCE_URL, source=SOURCE, map=SITE,
                                  endpoints=["books/<wid>.json", "communities.json", "search.json"]))
    sizes = [p.stat().st_size for p in out.rglob("*.json")]
    print(f"wrote {out}: {len(sizes):,} files, {sum(sizes) / 1e6:.1f} MB, largest {max(sizes) / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", type=Path, default=REPO / "docs" / "data.json")
    ap.add_argument("--api", action="store_true", help="write docs/api/v1/ instead of dist/")
    args = ap.parse_args()
    D, books = read(args.src)
    if args.api:
        write_api(D, books, REPO / "docs" / "api" / VERSION)
    else:
        write_dist(D, books, REPO / "dist", REPO / "build" / f"atlas-of-fiction-data-{VERSION}.zip")


if __name__ == "__main__":
    main()
