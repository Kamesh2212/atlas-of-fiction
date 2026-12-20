# Contributing

Work is planned in `design/DESIGN.md` and tracked as GitHub issues labelled `roadmap`. One issue = one branch = one PR.

## Workflow
1. Pick an issue whose dependencies (listed in it) are merged. Comment that you're taking it.
2. Branch from `main`: `t<issue>-<short-slug>`, e.g. `t3-human-benchmark`.
3. Put `fiction_only_books.csv` in `data/` (see `data/README.md`). Never commit it or anything containing plot summaries.
4. Make the change; keep it to what the issue asks. If a design decision has to change, edit `design/DESIGN.md` in the same PR and say why.
5. Open a PR against `main` titled with a Conventional Commit (`feat(pipeline): ...`, `feat(viewer): ...`) and `Closes #<issue>`.
6. Fill in the PR checklist below. The reviewer reads the diff, reruns the checks and either approves or requests changes.

## Rules
- **Defaults reproduce the live map.** `python pipeline/build_big.py` with no config must give 20,276 edges, 102 clusters,
  modularity 0.914, ARI 0.865, consensus ARI 0.936, purity 0.882 (similarity frozen by T7, clustering by T9). Changes in behaviour go behind config fields.
  The defaults before T7 are kept in `experiments/pre_t7.json` (20,299 edges, 67 clusters, modularity 0.836, ARI 0.676, purity 0.799).
- **`docs/data.json` is written only by tickets that say "refreshes the live map"** (and those bump `DATA_VERSION` in `docs/index.html` and rerun `python pipeline/export.py --api`).
  Everything else writes to `build/`.
- **Schema:** append fields to node/edge arrays, never insert or reorder; update `design/SCHEMA.md`; the viewer must
  still work if an appended field is missing. `data.json` must stay ≤ 3 MB.
- **No plot summaries** in `docs/`, `dist/`, `eval/`, issues or PR text. Ids, titles, authors, years, tags and scores are fine.
- **No paid APIs, no API keys, no `trust_remote_code=True`.** Cache slow model output under `pipeline/cache/`.
- New Python dependencies go in `requirements.txt` with a lower bound.
- Viewer: plain HTML/JS in `docs/index.html` (or `docs/*.js` modules), no build step, three.js stays at the pinned version.

## Checks to run before opening a PR
```
python pipeline/build_big.py --out build/check --no-layout   # (after T1) defaults still match the baseline
python pipeline/evaluate.py                                  # (after T2) for any change to similarity or clustering
```
For viewer changes: open `docs/index.html` through a local server (`python -m http.server -d docs 8000`) and test in a browser
with an existing `docs/data.json` and with a `build/` data file that has the new fields.

## PR checklist (copy into the PR body)
- [ ] Closes #
- [ ] Defaults still reproduce the baseline (or this is T7/T9 and the README numbers are updated)
- [ ] Metrics: before → after table from `eval/REPORT.md` (pipeline changes)
- [ ] Screenshot or short clip (viewer changes)
- [ ] `design/SCHEMA.md` updated (schema changes)
- [ ] No summaries, secrets or large generated files committed

## Publishing a data release (owner)
1. Fill in the TODO lines of `CITATION.cff`. For a DOI, first switch the repo on at [zenodo.org](https://zenodo.org/account/settings/github/):
   Zenodo archives only releases made after that.
2. Run `python pipeline/export.py`, `python pipeline/export_place.py`, `python tests/test_export.py` and `python tests/test_place.py`.
   `export_place.py` must leave `package/atlas_of_fiction/artifact.json` unchanged; if it changes, the similarity has changed: commit it with a new version.
3. `gh release create data-v1 build/atlas-of-fiction-data-v1.zip build/atlas-place-v1.zip --title "Atlas of Fiction data v1" --notes-file dist/README.md`
4. Add the DOI to `CITATION.cff` and the README, and link the release in the README's "Use the data" section.
