# Does the map connect related books? A test against outside evidence

**Short answer:** yes for books that share a series, sequel or characters. They sit far closer together on the map than
random books of the same genre, also when their authors differ. Partly for books linked by literary influence. No for books
that only share a subject across genres. The map's tuning (T7) favours genre, which helps with series but costs some
links between related books of different genres.

Run: `python tools/validate/fetch.py`, `python tools/validate/pairs.py`, then `python pipeline/validate.py`. Results: `eval/validation.json`.
Checked 2026-12-22 on the live map (102 communities, bge-m3).

## The evidence
None of it is an input of the map, so the test is not circular.

- **Wikidata** (CC0), looked up through each book's Wikipedia page id: 8,064 of the 8,243 books were found. Pairs where both books are on the map:
  - **sequel**: one book "follows" or is "followed by" the other (P155/P156);
  - **same series** (P179), **shared character** (P674), **based on the same work** (P144), **same main subject** (P921).
  - Each kind is split by author: different-author pairs are the stronger test, because the same author writes alike and the
    score has a small same-author bonus. They are mostly tie-in series (Star Wars, Doctor Who, Star Trek) and continuations.
- **A hand list of 13 well-documented literary links between different authors**, from standard literary history, for example
  *Jane Eyre* and *Wide Sargasso Sea* (a response), *The Coral Island* and *Lord of the Flies* (a rewriting), *Mrs Dalloway* and *The Hours*,
  *We* and *Nineteen Eighty-Four*. Many classic pairs could not be used because one book is missing from the dataset.
- **Baseline:** 5,000 random pairs of books that share a genre tag (other than "fiction", "novel", "speculative fiction").
  Beating it means the map links related books more than genre alone would.

## Results
"Rank": where the partner comes among the 8,242 other books, from each book's side (1 = most similar; median over both sides).
"Top 10": share of cases where the partner is among the 10 most similar books. Intervals are 95%, by resampling whole groups of
linked books (a series counts once), because books in one series are not independent.

| evidence | pairs (groups) | same community | median rank | top 10 | top 10, plot text only | top 10, before T7 |
|---|--:|--:|--:|--:|--:|--:|
| random pairs sharing a genre | 5,000 | 20% | 1,115 | 0.6% | 0.4% | 0.4% |
| sequel, same author | 2,308 (916) | 82% | 3 | 72% (69-75) | 61% | 67% |
| same series, same author | 7,991 (413) | 87% | 9 | 55% (49-63) | 46% | 51% |
| shared character, same author | 458 (27) | 89% | 9 | 55% (44-66) | 49% | 50% |
| sequel, different authors | 194 (97) | 78% | 30 | 34% (26-44) | 40% | 34% |
| same series, different authors | 1,385 (39) | 77% | 92 | 19% (11-40) | 18% | 20% |
| shared character, different authors | 943 (10) | 81% | 28 | 16% (7-32) | 22% | 16% |
| based on the same work, different authors | 628 (7) | 53% | 100 | 10% (9-44) | 12% | 11% |
| literary links, hand list | 13 (9) | 31% | 66 | 19% (0-50) | 31% | 15% |
| same main subject, different authors | 3,332 (30) | 9% | 1,992 | 1% (1-5) | 2% | 2% |

**What this shows**
- **Series, sequels and shared characters: strong.** A sequel by the same author is usually among a book's 3 nearest of 8,242
  (random same-genre pairs: 1,115th), and 82% share a community (random: 20%). Different-author series and tie-ins are weaker
  but still far above the baseline: 77-81% share a community, against 20%.
- **The author bonus is not doing the work.** Turning it off moves same-author sequels from 72% to 64% in the top 10, and leaves
  different-author pairs unchanged.
- **Plot text alone is better for links across genres; the live map is better within them.** Same-author series and sequels
  gain 9-11 points from genre, motif and era, while different-author sequels and shared characters lose about 5-6 points
  (intervals just above 0). On the hand list the plot-only score puts *The Coral Island* first for *Lord of the Flies* and *The Hours*
  first for *Mrs Dalloway*. The live map ranks them 175th and 229th, because they carry different genre tags. The live map still
  places *Dracula* next to *Frankenstein* (1st both ways) and *Carmilla* (3rd and 5th).
- **Before and after T7 are almost the same.** T7 is 4-5 points better on same-author series and sequels and no better elsewhere,
  in line with its finding that no setting clearly beat the old one.
- **Subjects across genres: not captured.** Books on the same subject by different authors (World War II, for example) are no closer than random
  books of the same genre: median rank 1,992. The map groups books by kind of story, not by historical topic.

## Twenty random links, read by hand
20 random edges between books by different authors, judged by reading both summaries (by Claude, not by people; for scale only):
- **9 clearly related:** for example *Fire from Heaven* and *The Ends of the Earth* (both about Alexander the Great), *Logan's Run* and
  *The Running Man*, *Star Maker* and *The Night Land*, *The Last Kingdom* and *A Struggle for Rome*.
- **7 the same broad kind** (two teen novels, two satires, two family novels).
- **4 weak.** Two of these share only a word in the title (*Coming Up for Air* and *Free Air*; *Desert of the Heart* and *The Heart
  of a Distant Forest*). The embedding reads the title together with the summary, which seems to cause this.

## Problems found in the source data
- **Wrong authors:** 125 of 7,543 books (1.7%) have an author that does not match Wikidata. In a sample most are real errors
  in the CMU dataset, where two books share a title: *The Castle of Otranto* is credited to Judy Blume, *The Robe* to Andrew Greeley.
  So about 1% of the map, and the same-author bonus is wrong for those.
- **Missing classics:** *Brave New World*, *The Hobbit*, *Treasure Island*, *Robinson Crusoe* and *Alice in Wonderland* are not in the dataset.
- A few years are wrong (*The Wizard of London*, 1005).

## Limits
- Wikidata is incomplete and uneven: popular series are over-represented, and literary fiction has few series links.
- The groups behind the different-author rows are few (7 to 39), so their intervals are wide.
- Series books share genre tags, so for them part of the closeness comes through genre. The baseline controls for that only in part.
- The hand list is small and chosen by Claude from standard literary history; its result is an illustration, not a measurement.

## What could improve the map
1. Embed the summary without the title (fewer links through a shared title word).
2. Give less weight to genre for books with long summaries, or show a plot-only "similar books" list next to the current one.
3. Correct the wrong authors from Wikidata before the next rebuild.
