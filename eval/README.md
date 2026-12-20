# Similarity benchmark

> **Current status: AI ratings, not human ones.** `eval/pairs_ai.json` holds 200 ratings made by Claude (Opus 5.5,
> December 2026), a stand-in until the project owner rates the pairs. Do not report them as human judgements.
>
> - Claude rated from the two titles and summaries with the guide below, without seeing S or the stratum. Summaries over
>   170 words were cut to the first 115 and last 50.
> - The 20 repeats were not rated, so there is no self-agreement figure.
> - Claude knows many of these books and authors, and it is a language model, like the embeddings being scored, so it
>   may agree with them more than a reader would.
>
> `eval/pairs.json` (human ratings) takes over automatically as soon as it exists.

The goal is about 200 book pairs rated by the project owner, scored by the Spearman correlation between the ratings and the
similarity score S (design decision D5). Labelling takes 1-2 hours and can be done in several sittings.

## Steps
Run from the repo root, with `data/fiction_only_books.csv` in place.

1. Draw the pairs: `python pipeline/sample_pairs.py`. This writes `build/label/pairs_todo.json`.
   It contains plot summaries: it stays on your machine and is never committed.
2. Start a local server: `python -m http.server 8000 --bind 127.0.0.1`
3. Open <http://127.0.0.1:8000/tools/label.html> and rate. Keys: `1`-`5` rate and move on, arrows move,
   `U` jumps to the next unrated pair, `E` exports.
   (You can also open `tools/label.html` from disk and pick `pairs_todo.json` with the file button.)
4. Export, and save the download as `eval/pairs.json`. It holds only `a_wid`, `b_wid`, `rating` and `repeat`.
5. Score: `python pipeline/benchmark.py`, then commit `eval/pairs.json`.

Progress is saved in the browser's `localStorage`, per address: keep using the same browser and the same way of
opening the page. Export now and then as a backup. Do not rerun step 1 with a changed dataset or config once you
have started, because a new set of pairs starts from zero.

## How the pairs are spread
Score S under the pre-T7 defaults (`experiments/pre_t7.json`, which `sample_pairs.py` still uses so that the set stays the same), 40 pairs per stratum (repeats not counted). The page does not show the stratum or S.

| Stratum | What it is | S min | S mean | S max |
|---|---|---|---|---|
| edge | linked on the map | 0.63 | 0.88 | 1.06 |
| top-30 non-edge | near neighbours without a link | 0.62 | 0.74 | 0.90 |
| mid-score | 40th-80th percentile of a pool of equal parts top-30 non-edges, same-cluster and different-cluster pairs (0.41-0.71) | 0.42 | 0.58 | 0.70 |
| same cluster, not neighbours | same cluster, outside each other's top 30 | 0.12 | 0.44 | 0.65 |
| different cluster | the low anchor | 0.06 | 0.28 | 0.50 |

## Rating guide
**Would you recommend one of the two books to a reader who liked the other?**

| Rating | Meaning |
|---|---|
| 5 | Yes: I would recommend one to a reader of the other |
| 4 | Probably: clearly alike in story, themes or mood |
| 3 | Somewhat: a real overlap, but also big differences |
| 2 | Barely: only a surface link (a setting, a genre label) |
| 1 | Unrelated |

Judge from the two titles and summaries, not from memory of who wrote them. Rate quickly and consistently.
Twenty pairs come back a second time: rate them as they look then. They measure how consistent the ratings are,
which is the ceiling for any score.
