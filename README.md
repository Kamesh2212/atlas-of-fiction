# Atlas of Fiction · 8,000+ novels

An interactive 3D map of 8,243 novels, built for a dissertation on mapping fiction as a knowledge domain.
This repo holds both the pipeline that builds the map and the website that shows it.

**Live map:** https://kamesh2212.github.io/atlas-of-fiction/
(A smaller, hand-curated 107-book version: https://kamesh2212.github.io/maps-of-fiction/)

Roadmap and design: [`design/DESIGN.md`](design/DESIGN.md) · How to contribute: [`CONTRIBUTING.md`](CONTRIBUTING.md) · Tickets: [roadmap epic](https://github.com/Kamesh2212/atlas-of-fiction/issues/16)

## Using the map
- Drag to turn, right-drag to move, scroll to zoom.
- Hover a point for its title; click to fly to it and see genres and the 5 most similar books.
- Search by title or author; click the legend to hide a community.
- **Find link** shows the shortest chain of similar books between any two titles.

## Link to a book
Books are addressed by their CMU Wikipedia id (`wid`, the last field of each node in `data.json`, see
[`design/SCHEMA.md`](design/SCHEMA.md)), so links survive rebuilds.

- `?book=<wid>` flies to a book:
  `https://kamesh2212.github.io/atlas-of-fiction/?book=24162` (Pride and Prejudice)
- `?path=<wid>,<wid>` runs Find link between two books:
  `https://kamesh2212.github.io/atlas-of-fiction/?path=24162,7923` (Pride and Prejudice to Dracula)

The address bar updates as you pick books or find a link, so you can copy it to share.
These parameters need a `data.json` with `"schema": 2`; with an older file they are ignored.

## Use the data
The map is available as CSV files: books with their communities and positions, similarity links with their five parts,
communities and genre tags. Until the first data release is published, build them from this repo (no source dataset needed):
```
python pipeline/export.py
```
This writes `dist/` (start with `dist/SCHEMA.md`, which describes every column) and a zip of it in `build/`.
```python
import pandas as pd
books, edges = pd.read_csv("dist/books.csv"), pd.read_csv("dist/edges.csv")
links = edges.merge(books, left_on="source_wid", right_on="wid")
```
The data is licensed CC BY-SA 4.0, because it derives from Wikipedia: credit the Atlas of Fiction and the CMU Book Summary Dataset,
and share adaptations under the same licence. To cite it, see [`CITATION.cff`](CITATION.cff).

## API
Static JSON files on GitHub Pages: no key, no server, and any website may call them.

| URL under `https://kamesh2212.github.io/atlas-of-fiction/api/v1/` | What it returns |
|---|---|
| `books/<wid>.json` | One book: title, author, year, community, sub-community, confidence, tags, and its neighbours with the parts of each score |
| `search.json` | `wid`, title, author and year of every book, to search in your own code (0.7 MB) |
| `communities.json` | Communities and sub-communities with names and sizes |
| `index.json` | Version, counts, date and licence |

```js
const api = 'https://kamesh2212.github.io/atlas-of-fiction/api/v1/';
const books = await (await fetch(api + 'search.json')).json();
const dracula = books.find(b => b.title === 'Dracula');
const {neighbours} = await (await fetch(`${api}books/${dracula.wid}.json`)).json();
```
```
curl https://kamesh2212.github.io/atlas-of-fiction/api/v1/books/7923.json
```
Fields mean the same as in the CSV files (`SCHEMA.md` there). `wid` is stable; community ids change when the map is rebuilt.
The licence is the data's: CC BY-SA 4.0, with credit.

## Place a new book
A Python package finds the books on the map most similar to one that is not on it, such as a manuscript or a new release:
```python
# pip install ./package
from atlas_of_fiction import place
for wid, title, score in place("My Novel", "Plot summary...", genres=["science fiction"], year=1968):
    print(score, title)
```
The first call downloads a 16 MB data file and a 2.3 GB text model. The data file comes with the first data release; until then build it with
`python pipeline/export_place.py` and point `ATLAS_OF_FICTION_DATA` at `build/atlas-place-v1.zip`. Details: [`package/README.md`](package/README.md).

## Embed
Add `embed=1` to hide the search panel, legend and hint; a small "Open full map" link leads to the full page.
It combines with `book` and `path`.
```html
<iframe src="https://kamesh2212.github.io/atlas-of-fiction/?embed=1&book=24162"
        title="Atlas of Fiction" width="100%" height="520" style="border:0" loading="lazy"></iframe>
```

## Repository layout
```
docs/          the website, served by GitHub Pages
  index.html   three.js viewer
  data.json    the map: books, communities, edges, 3D positions
  api/v1/      the same data as small JSON files, one per book
pipeline/      Python code that builds docs/data.json
  build_big.py step 1: similarity, graph, Leiden communities -> build/data.json
  relayout.py  step 2: community-first 3D layout -> docs/data.json
  export.py    docs/data.json -> CSV files (dist/) or, with --api, docs/api/v1/
  export_place.py  the data file of the package
  validate.py  tests the map against outside evidence (eval/VALIDATION.md)
  config.py    every tunable of step 1
  communities.py  sub-communities and community names
  cluster_names.json  your own community names (see below)
  tune.py      the weight grid behind the defaults -> eval/grid.json
  taxonomy.py  genre hierarchy and text helpers from the original Maps_of_Fiction pipeline
package/       installable Python package that places a new book on the map
data/          the source dataset goes here (not committed, see data/README.md)
```

## Rebuilding the map
```
pip install -r requirements.txt
python pipeline/build_big.py
python pipeline/relayout.py
```
`build_big.py` also takes `--config <json>` (overrides for `pipeline/config.py`), `--out <dir>` and `--no-layout`,
and writes `metrics.json` next to `data.json`. The file format is in [`design/SCHEMA.md`](design/SCHEMA.md).
Put `fiction_only_books.csv` in `data/` first. The first run encodes all summaries (about 40 minutes on a small GPU,
an estimated 7 hours on a CPU; the older, faster MiniLM setup is `--config experiments/pre_t7.json`) and caches the embeddings in `pipeline/cache/`; later runs reuse them.
Both steps are seeded, so the same input gives the same map on the same machine and library versions.
After a rebuild, bump `DATA_VERSION` in `docs/index.html` so visitors don't get a cached old `data.json`, and run
`python pipeline/export.py --api` so that the API matches the map (`tests/test_export.py` checks this).

### Naming a community
Names are written by hand in `pipeline/cluster_names.json`; groups without one are named "Genre · Author" (one author wrote at least
half of the books) or "Genre · like <its most central book>". To change one, look up its key in [`eval/community_names.md`](eval/community_names.md),
set it in `pipeline/cluster_names.json`, e.g. `{"1014591": "Space opera", "sub:1585323": "Colony worlds"}` (`sub:` for a sub-community),
then run `python pipeline/rename.py`, bump `DATA_VERSION` and run `python pipeline/export.py --api` (no rebuild needed).
Keys are the community's most central book, so a name survives rebuilds while that book stays the most central one.

## How the map is built
1. Whole plot summaries are embedded with `BAAI/bge-m3` (up to 8,192 tokens each).
2. Similarity = about 60% embedding cosine and 40% tags and dates, plus a small same-author bonus. The 40% is itself 80% IDF-weighted genre-tag cosine, 10% narrative-motif overlap and 10% publication-era match.
   The weights came from a 60-config grid scored on 200 book pairs rated by an AI (Claude), not by people. No config was clearly better than the old weights on those ratings; this one was picked from the ties because its communities are stable and it finds books by the same author best ([`eval/REPORT.md`](eval/REPORT.md)).
3. The graph keeps mutual 10-nearest-neighbour edges plus each book's best neighbour (20,276 edges, no isolated books).
4. Communities come from consensus clustering: 50 Leiden runs vote on which books belong together (modularity 0.91, 102 communities).
   Repeating the whole vote with other seeds gives almost the same communities (ARI 0.94). The 10 communities over 300 books are split
   again the same way into 144 sub-communities, which are less certain (ARI 0.79).
5. Names combine the most distinctive genre tag with words that set the community's plot summaries apart. They are hints, not definitions.
6. Each community is laid out inside its own sphere, and the spheres are packed by a force layout; rendered with three.js.

Only titles, authors, years, genre tags, community labels and similarity scores are published; plot summaries are not.

## Does it work?
Tested against outside evidence from Wikidata (series, sequels, shared characters) and a hand list of literary links:
[`eval/VALIDATION.md`](eval/VALIDATION.md). In short: books of one series, sequels and books sharing characters sit far closer
together than random books of the same genre, also across authors. Links across genres (influences, retellings) are found less
well, and books that only share a subject are not grouped. About 1% of the source data has a wrong author.

## Licence
- **Code** (everything except the data below): [MIT](LICENSE).
- **Data** (`docs/data.json`, `docs/api/`, the CSV export and the package's data file): CC BY-SA 4.0, because it derives from
  Wikipedia through the CMU Book Summary Dataset. Credit the Atlas of Fiction and the CMU dataset, and share adaptations alike.
- `eval/evidence_pairs.json` holds facts from Wikidata (CC0).

## Credits
- Book metadata from the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (Wikipedia-derived, CC BY-SA).
- Visual style inspired by the Ley Lines map on oculi.gg.
