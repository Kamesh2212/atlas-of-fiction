# Data

The pipeline reads `data/fiction_only_books.csv`. It is not committed: it contains full plot summaries.

It is the fiction subset of the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html)
(`booksummaries.txt`, Wikipedia-derived, CC BY-SA), saved as CSV with these columns:

| Column | Used for |
|---|---|
| `Wikipedia_ID` | the stable book id (`wid`) |
| `Freebase_ID` | not used |
| `Title`, `Author` | labels; duplicate title + author pairs are dropped |
| `Pub_Date` | the first 4-digit year is the publication era |
| `Genres` | Freebase genre dictionary, e.g. `{"/m/06n90": "Science Fiction"}` |
| `Plot_Summary` | text embedding and motif tags; books under 25 words are dropped |
| `Parsed_Genres` | not used |

Rows missing a title, summary or genres are dropped, leaving 8,243 books.
