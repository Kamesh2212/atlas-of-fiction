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
pipeline/      Python code that builds docs/data.json
  build_big.py step 1: similarity, graph, Leiden communities -> build/data.json
  relayout.py  step 2: community-first 3D layout -> docs/data.json
  config.py    every tunable of step 1
  tune.py      the weight grid behind the defaults -> eval/grid.json
  taxonomy.py  genre hierarchy and text helpers from the original Maps_of_Fiction pipeline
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
The `build_big.py` layout is seeded; `relayout.py` still arranges books inside a community at random,
so each rebuild of `docs/data.json` looks a little different. The communities and statistics stay the same.
After a rebuild, bump `DATA_VERSION` in `docs/index.html` so visitors don't get a cached old `data.json`.

## How the map is built
1. Whole plot summaries are embedded with `BAAI/bge-m3` (up to 8,192 tokens each).
2. Similarity = about 60% embedding cosine and 40% tags and dates, plus a small same-author bonus. The 40% is itself 80% IDF-weighted genre-tag cosine, 10% narrative-motif overlap and 10% publication-era match.
   The weights came from a 60-config grid scored on 200 book pairs rated by an AI (Claude), not by people. No config was clearly better than the old weights on those ratings; this one was picked from the ties because its communities are stable and it finds books by the same author best ([`eval/REPORT.md`](eval/REPORT.md)).
3. The graph keeps mutual 10-nearest-neighbour edges plus each book's best neighbour (20,276 edges, no isolated books).
4. Communities come from Leiden (modularity 0.91, 93 communities; stability ARI 0.82 over 5 seeds).
5. Each community is laid out inside its own sphere, and the spheres are packed by a force layout; rendered with three.js.

Only titles, authors, years, genre tags, community labels and similarity scores are published; plot summaries are not.

## Credits
- Book metadata from the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (Wikipedia-derived, CC BY-SA).
- Visual style inspired by the Ley Lines map on oculi.gg.
