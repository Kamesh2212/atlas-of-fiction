# Human similarity benchmark

About 200 book pairs rated by the project owner, scored by the Spearman correlation between the ratings and the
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
