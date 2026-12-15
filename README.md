# Maps of Fiction · 8,000+ novels

An interactive 3D map of 8,243 novels, built for a dissertation on mapping fiction as a knowledge domain.

**Live demo:** https://kamesh2212.github.io/maps-of-fiction2/
(A smaller, hand-curated 107-book version: https://kamesh2212.github.io/maps-of-fiction/)

## How to use
- Drag to turn, right-drag to move, scroll to zoom.
- Hover a point for its title; click to fly to it and see genres and the 5 most similar books.
- Search by title or author; click the legend to hide a community.
- **Find link** shows the shortest chain of similar books between any two titles.

## How the map is built
1. Plot summaries are embedded with Sentence-BERT (`all-MiniLM-L6-v2`).
2. Similarity = adaptive blend of embedding cosine, IDF-weighted genre-tag cosine, narrative-motif and publication-era overlap, plus a small same-author bonus.
3. The graph keeps mutual 10-nearest-neighbour edges plus each book's best neighbour (20,299 edges, no isolated books).
4. Communities come from Leiden (modularity 0.84, 67 communities; stability ARI 0.68 over 5 seeds).
5. The 3D layout is a DrL (OpenOrd-style) force layout, rendered with three.js.

Only titles, authors, years, genre tags, community labels and similarity scores are published; plot summaries are not.

## Credits
- Book metadata from the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html) (Wikipedia-derived, CC BY-SA).
- Visual style inspired by the Ley Lines map on oculi.gg.
