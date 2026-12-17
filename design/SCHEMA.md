# `data.json` schema (version 2)

Written by `pipeline/build_big.py`; `pipeline/relayout.py` changes positions and adds cluster radii.
The file is one UTF-8 JSON object with compact arrays. New node and edge fields are only ever **appended**;
readers must work when an appended field is missing.

Positions and radii are in scene units (arbitrary, the viewer's world space). A "score" is the hybrid similarity
times 100, rounded to an integer. It is usually 0-100 and can exceed 100 by up to the same-author bonus (6).

## Top level
| Key | Type | Meaning |
|---|---|---|
| `schema` | int | Format version, `2`. Absent in version 1 files (no `wid`). |
| `tags` | string[] | Genre tags, lower case, sorted. Referred to by index. |
| `clusters` | object[] | Communities, ordered by size, largest first. |
| `nodes` | array[] | One array per book. A book's row index is its position here. |
| `edges` | array[] | Undirected links between books. |
| `stats` | object | Headline numbers of the run. |

## `nodes[i]`
| Pos | Name | Type | Meaning |
|---|---|---|---|
| 0 | title | string | Book title. |
| 1 | author | string | Author, `""` if unknown. |
| 2 | year | int | Publication year, `0` if unknown. |
| 3 | tags | int[] | Indices into `tags`; at most 8, in alphabetical order. |
| 4 | cluster | int | Cluster `id`. |
| 5 | degree | int | Number of edges at this book. |
| 6 | bridge | float | 0-1: how spread its neighbours are over clusters (1 − Σ shareᵢ²); 0 = all in one. 2 decimals. |
| 7 | betweenness | float | 0-1: shortest-path betweenness (unweighted) divided by the largest in the graph. 3 decimals. |
| 8 | position | float[3] | `[x, y, z]`, 1 decimal. All 0 in a `--no-layout` build. |
| 9 | similar | int[][] | The 5 most similar books as `[row index, score, plot, genre, motif, era, author]`, best first. They need not be linked by an edge. The last five are the parts of the score (see below); absent in older files, then the entry is `[row index, score]`. |
| 10 | wid | int | CMU `Wikipedia_ID`: the stable book id. Use it in exports and links; row indices change between builds. |
| 11 | conf | int | 0-100: how reliably the book lands in this cluster across Leiden runs (see below). |

`conf` is the share of runs that put the book in the run community that best overlaps (Jaccard index) its cluster.
With `consensus` off the runs are the `ari_seeds` reruns, so by default it takes only the values 0, 20, ..., 100.
With `consensus` on they are the `consensus_runs` runs behind the partition (steps of 5 by default).

## Consensus clustering (`consensus: true`, off by default)
1. The resolution sweep runs as usual and picks the resolution.
2. Leiden runs `consensus_runs` times at that resolution with different seeds.
3. Each existing edge is re-weighted by the share of those runs that put its two books together.
4. Leiden runs once on that graph, at the same resolution, giving the clusters. The sweep is not repeated on the
   consensus graph, so `max_top_share` is not re-enforced; the build log says if the largest cluster exceeds it.

Stability (`consensus_ari`, 2026-12): the default 20 runs give 0.84, just under the 0.85 target (0.836-0.848 over
three sets of seed blocks); 50 runs give 0.878 (0.850-0.878). `experiments/consensus.json` uses 50.

`edges` in `data.json` keep the similarity scores, and `modularity` is still computed on them.

## Score parts
With `a` the pair's plot weight (the mean of the two books' `a_item`), the score is the sum of five contributions:
plot `a·cos`, genre `(1-a)·genre_weight·G`, motif `(1-a)·motif_weight·M`, era `(1-a)·era_weight·Er` and the same-author bonus.
Each is stored as an int (x100, like the score) in that order, on every edge and every `similar` entry. They are rounded
with the largest-remainder rule so they add up to the stored score, give or take 1 (about 5% of `similar` entries differ
by 1, because the parts are recomputed per pair in a different float order than the block scores). They are computed
only for exported pairs, by `components()` in `pipeline/build_big.py`; `similarity()` and `S` are unchanged.
`pipeline/relayout.py` passes them through. Readers must work when they are missing.

## `edges[k]`
| Pos | Name | Type | Meaning |
|---|---|---|---|
| 0 | a | int | Row index of one book. |
| 1 | b | int | Row index of the other; `a < b`. |
| 2 | weight | int | Score of the pair. |
| 3-7 | plot, genre, motif, era, author | int | The five parts of the score (see below). Absent in older files. |

Edges are sorted by `(a, b)`: all mutual 10-nearest-neighbour pairs plus each book's best neighbour.

## `clusters[c]`
| Key | Type | Meaning |
|---|---|---|
| `id` | int | Same as its index; 0 is the largest cluster. |
| `name` | string | Up to two distinctive genre tags, or `"mixed"`. |
| `size` | int | Number of books. |
| `c` | float[3] | Centre: median of member positions (`build_big.py`) or sphere centre (`relayout.py`). |
| `r` | float | Sphere radius. Only in files written by `relayout.py`. |

## `stats`
| Key | Type | Meaning |
|---|---|---|
| `N` | int | Books. |
| `edges` | int | Edges. |
| `clusters` | int | Clusters. |
| `modularity` | float | Weighted modularity of the chosen partition, 3 decimals. |
| `ari` | float | Mean adjusted Rand index against Leiden reruns with seeds 0-4 (stability), 3 decimals. |
| `consensus_ari` | float | Only with `consensus` on: mean pairwise adjusted Rand index of 5 (`consensus_checks`) consensus partitions built from disjoint seed blocks, 3 decimals. |
| `purity` | float | Unweighted mean over clusters of the share of books with the cluster's most common dominant genre, 3 decimals. |

The numbers 5, 8, 10 and seeds 0-4 above are the defaults in `pipeline/config.py`
(`top_similar`, `max_tags`, `k_keep`, `ari_seeds`).

# `metrics.json`
Written next to `data.json` by `build_big.py`; not used by the viewer.

| Key | Type | Meaning |
|---|---|---|
| `stats` | object | Same as `stats` above. |
| `resolution` | float | Leiden resolution chosen. |
| `sweep` | object[] | One per resolution tried: `res`, `k` (clusters), `big` (clusters of at least `big_cluster` books), `mod` (modularity), `top` (largest size). |
| `config` | object | Every field of the config used, after overrides. |
