# atlas-of-fiction

Find the novels on the [Atlas of Fiction](https://kamesh2212.github.io/atlas-of-fiction/) that a new book is most similar to.

```python
from atlas_of_fiction import place

summary = "A lighthouse keeper on a dying planet finds a signal from a ship that was lost a century ago..."
for wid, title, score in place("The Last Light", summary, genres=["science fiction"], year=1968, k=5):
    print(score, title, f"https://kamesh2212.github.io/atlas-of-fiction/?book={wid}")
```

- **Summary:** at least 25 words, better a few hundred, and tell the plot: the map was built from Wikipedia plot summaries, so a blurb
  or a review will match less well.
- **Genres** are optional but count for up to a third of the score. `Atlas().genres()` lists the tags the map knows; others are ignored with a warning.
- **Score** is 0 to 1, the same as on the map but without its same-author bonus. Use it to rank books, not as a probability.
- **First call** downloads a 16 MB data file (checked against a checksum) and the model `BAAI/bge-m3` (about 2.3 GB). Later calls work
  offline and take 1 to 5 seconds on a laptop CPU, after about 10 seconds to load the model.
- Set `ATLAS_OF_FICTION_DATA` to use a local copy of the data file.

Test: 50 random books, each left out and placed from its own summary, got back 94% of their original 10 nearest books.
Code: MIT. Data: CC BY-SA 4.0, from the CMU Book Summary Dataset (Wikipedia).
