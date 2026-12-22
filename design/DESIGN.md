# Atlas of Fiction: roadmap and design

Status: approved plan, 2026-12-15. Tickets: GitHub issues labelled `roadmap`, tracked in the epic issue.
Each ticket links back to a section here. Change this file in the same PR when a decision changes.

## Goals
1. **Better similarity.** Use the whole plot summary, precise motifs and a smooth era signal, with weights justified by evaluation, not by hand.
2. **Clusters people can trust.** Clusters that stay the same across runs, a per-book confidence, sub-clusters for the very large clusters, and names drawn from what the books are about.
3. **A map you can argue with.** Show *why* two books are connected, and let readers filter, find bridge books and share links to a book.
4. **Findings others can use.** Documented data files, a citable release, a static JSON API and a way to place a new book on the map.

Non-goals: a hosted server API (only if a real user needs server-side search), publishing plot summaries, any paid LLM dependency in the pipeline.

## State before T7 (the baseline it had to beat; kept in `experiments/pre_t7.json`)
- `pipeline/build_big.py`: one flat script. MiniLM embedding of the first ~256 tokens; similarity
  `S = a·cos + (1-a)·(0.65·genre + 0.20·motif + 0.15·era) + 0.06·same_author`, a = 0.62 / 0.70 / 0.92;
  mutual-10-NN + best-neighbour graph; Leiden RB, resolution swept and capped so the largest cluster holds at most 12% of books.
- Baseline stats: 8,243 books, 20,299 edges, 67 clusters, modularity 0.836, ARI 0.676 (5 seeds), purity 0.799.
- `pipeline/relayout.py`: community-first 3D layout to `docs/data.json`.
- `docs/index.html`: three.js viewer with search, shortest path ("Find link"), a details card and legend toggles.
- Book ids are row indices, so they change whenever the input or filters change.

## Cross-cutting decisions
**D1. Stable ids.** A book's id is its CMU `Wikipedia_ID`. It is used in exports, the API and deep links. Row index stays as the
array position inside `data.json` only.

**D2. One config, many runs.** All tunables (model, chunking, weights, a-values, era kernel, motif method, k, resolution grid,
consensus runs) live in `pipeline/config.py` as a dataclass whose defaults reproduce today's map exactly.
`build_big.py --config <json> --out <dir> [--no-layout]` writes `<dir>/data.json` and `<dir>/metrics.json`.
Experiments are JSON files under `experiments/`, so every reported number can be rerun.

**D3. Who writes `docs/data.json`.** Only tickets that say "refreshes the live map" write `docs/data.json` (and bump
`DATA_VERSION`). All other pipeline work writes to `build/`. This keeps PRs free of 1.5 MB merge conflicts.

**D4. Schema evolution.** `data.json` stays compact positional arrays, but gains `"schema": 2` and a documented field list
(`design/SCHEMA.md`, written in T1). New fields are **appended** to node and edge arrays, never inserted, and the viewer
must work when an appended field is missing. Budget: `data.json` ≤ 3 MB.

**D5. Evaluation.** Genre purity is circular when genre is in the score, so the report always pairs it with metrics that are not:
- *plot-only baseline*: the same pipeline with only text similarity, to show what the hybrid adds;
- *neighbour overlap@10* against the baseline, to show how much a change moves the map;
- *same-author recall@10* with the author bonus switched off (books by one author tend to be alike, so it acts as a weak proxy for similarity);
- *human benchmark*: about 200 labelled book pairs (T3), scored with Spearman correlation; this is the primary metric once it exists;
- *stability*: ARI across seeds or consensus reruns.

**D6. No secrets, no paid APIs, no remote code.** Models come from `sentence-transformers` / `transformers` with
`trust_remote_code=False`. Anything slow is cached under `pipeline/cache/<model>/`.

**D7. Privacy and licence.** Plot summaries never leave the machine: not in `docs/`, releases, issues or PR text.
Published data is CC BY-SA 4.0 (inherited from Wikipedia via CMU), with attribution.

## Phase 0: Foundations (T1-T3)
- **T1 Config-driven pipeline, stable ids, schema doc.** Refactor `build_big.py` into functions (`load`, `embed`, `similarity`,
  `graph`, `cluster`, `metrics`, `export`). Same numbers as the baseline when run with defaults. Seed the DrL layout (layout seed in config).
  Append `wid` (Wikipedia_ID) to each node. Write `design/SCHEMA.md`.
- **T2 Evaluation harness.** `pipeline/evaluate.py` runs a list of experiment configs (no layout) and writes
  `eval/REPORT.md` (a table of the D5 metrics per config) plus `eval/results.json`. Ships `experiments/plot_only.json`
  and one ablation per signal (no-genre, no-motif, no-era, no-author).
- **T3 Human benchmark.** `pipeline/sample_pairs.py` draws 200 pairs stratified by current score (plus 20 repeats to measure
  self-agreement). `tools/label.html`, a local-only page (gitignored output that contains summaries), shows two summaries
  and records a 1-5 rating. Labels are saved as `eval/pairs.json` (ids and ratings only; that file is committed).
  Spearman ρ is added to the report. **The labelling is done by the owner.**
  For now `eval/pairs_ai.json`, rated by Claude, stands in and is marked "AI" in the report; `eval/pairs.json` replaces it.

## Phase 1: Similarity (T4-T7)
- **T4 Whole-summary embeddings.** Compare (a) MiniLM with 256-token windows (stride 200), mean-pooled and
  re-normalised, and (b) `BAAI/bge-m3` dense (8,192-token context). Keep whichever wins on the benchmark, or on overlap
  and author recall if T3 isn't labelled yet. Record encode time.
- **T5 Precise motifs.** Replace the regexes with zero-shot NLI (`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, or a smaller
  one if CPU time exceeds 2 h), using one hypothesis per motif ("This story involves revenge."), with a per-motif threshold.
  Check against 100 summaries labelled by hand for each method; report precision and recall for each motif. Cache the results.
- **T6 Smooth era.** `era = exp(-(Δyear/σ)²)`, default σ = 15, set to 0 when either year is missing. Ablate σ ∈ {8, 15, 25}.
- **T7 Retune and refresh the live map.** Use the T2 harness to pick a-values and genre/motif/era weights with the new
  signals (a small grid, scored on the benchmark first). Freeze the result as the new config defaults. Refreshes the live map.
  Updates the README numbers.
  Outcome (2026-12): a_default 0.60, weights 0.80 / 0.10 / 0.10, bge-m3 embeddings; motif and era settings unchanged. No config clearly
  beat the old defaults on the AI ratings; this one was picked from the ties for author recall and stability under consensus clustering (`eval/REPORT.md`), and the owner accepted the slower encode. Rerun `pipeline/tune.py` once human ratings exist.

## Phase 2: Clusters (T8-T9)
- **T8 Consensus clustering and confidence.** Run Leiden 20 times (different seeds) at the chosen resolution and set each edge's weight
  to the share of runs that put its two books together. Run Leiden on that consensus graph. Confidence = the share of runs in which the book
  lands with the majority of its final community (each run's clusters matched to the final ones by largest overlap). Append `conf` (0-100) to each node.
  Target: ARI between 5 independent consensus runs ≥ 0.85. Report it.
- **T9 Sub-communities and better names.** Communities with more than 300 books are split by Leiden on their own subgraph (minimum sub-community size 15).
  Append `sub` to each node and add `subs: [{id, name, size}]` to each cluster. Names come from c-TF-IDF on summaries
  (unigrams and bigrams, English stop words, top 3 terms) combined with the top genre tag. `pipeline/cluster_names.json` lets the owner override a
  name, keyed by the community's most central book `wid`, so overrides survive rebuilds. Refreshes the live map (after T7 and T8).
  Later (2026-12-22): the term lists read as noise ("vampire, night, blood"), so all 66 communities of 10 or more books and all 144
  parts got hand-written names, and the automatic name became "Genre · Author" or "Genre · like <most central book>".
  `pipeline/rename.py` applies names to a built map without a rebuild.
  Outcome (2026-12): consensus on with 50 runs; 102 communities, 10 of them split into 144 parts, also by consensus, because plain Leiden
  splits were unstable (ARI 0.58, now 0.79). Terms are nouns only, without proper names, used by at least 3 authors.

## Phase 3: Viewer (T10-T12)
- **T10 Explain connections.** The pipeline appends five components (plot, genre, motif, era, author; ints out of 100 that add up to the
  weight) to each edge and to each top-5 similar-book entry. The card shows a small stacked bar for each similar book, with a legend.
  Clicking a step of a Find-link path shows the same breakdown for that step.
- **T11 Filters, bridges, confidence.** Year-range slider and a genre-tag filter (dims non-matching books, like hidden legend items).
  A "Bridges" toggle highlights the top 1% of books by betweenness. The card shows cluster confidence (when `conf` is present).
  The legend can expand a community into its sub-communities (when `subs` is present).
- **T12 Deep links and embed mode.** `?book=<wid>` focuses a book on load, `?path=<wid>,<wid>` runs Find link,
  `?embed=1` hides the panels and shows a small "open full map" link. The URL updates as the user selects books (with `history.replaceState`).
  README gets an iframe snippet.

## Phase 4: Access (T13-T15)
- **T13 Data export and release.** `pipeline/export.py` writes `dist/`: `books.csv` (wid, title, author, year, community,
  sub, confidence, degree, betweenness, bridge, x, y, z, tags), `edges.csv` (source_wid, target_wid, weight + components),
  `communities.csv`, `tags.csv`, `SCHEMA.md`, `LICENSE-DATA` (CC BY-SA 4.0) and `CITATION.cff` (also at repo root).
  Published as a GitHub release `data-v1` with a zip. **The owner links the repo to Zenodo for a DOI.**
- **T14 Static JSON API.** `export.py --api` writes `docs/api/v1/`: `books/<wid>.json` (book, community, neighbours
  with components), `communities.json`, `search.json` (wid, title, author, year). Documented in README with fetch examples.
  CORS works on GitHub Pages by default.
- **T15 Place a new book.** A small installable package `atlas_of_fiction` (in `package/`) with
  `place(title, summary, genres, year) -> [(wid, score)]`. It uses released artifacts: embeddings (float16), the tag vocabulary and IDF, and the
  motif model choice. It downloads those from the release on first use. Its test is to place an existing book with its own entry removed
  and check that its old neighbours come back (overlap@10 ≥ 0.6). Outcome (2026-12): 0.94 over 50 books.

## Order and parallel work
```
T1 ─┬─ T2 ─┬─ T4 ─┐
    │      ├─ T5 ─┼─ T7 ─┬─ T9 ─┬─ T13 ─┬─ T14
    │      └─ T6 ─┘      │      │       └─ T15
    ├─ T3 (owner labels) ┘      │
    ├─ T8 ──────────────────────┘
    ├─ T10 (pipeline part, then viewer)
    ├─ T11 (filters + bridges now; confidence/subs after T8/T9)
    └─ T12
```
T4, T5, T6, T8, T10, T11 and T12 can run in parallel once T1 is merged. Only T7 and T9 refresh the live map.

## Open questions for the owner
1. Will you label the 200 benchmark pairs (about 1-2 hours)? Without them, T7 tunes on proxies only.
2. Zenodo DOI: link the repo on zenodo.org (needs your account), or skip?
3. Should the 107-book site (`maps-of-fiction`) link to this atlas, or stay separate?
