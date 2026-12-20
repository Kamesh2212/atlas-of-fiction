"""Place a new book on the Atlas of Fiction: find the books on the map it is most similar to.

    from atlas_of_fiction import place
    for wid, title, score in place("My Novel", summary, genres=["science fiction"], year=1968):
        print(score, title, f"https://kamesh2212.github.io/atlas-of-fiction/?book={wid}")

The score is the one behind the map (see design/SCHEMA.md in the repository), without the same-author bonus. The first call
downloads the map's data file (about 15 MB) and the text model BAAI/bge-m3 (about 2.3 GB); later calls work offline."""
import hashlib, io, json, os, re, shutil, tempfile, unicodedata, urllib.request, warnings, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np

__version__ = "1.0.0"
__all__ = ["place", "Atlas"]
ARTIFACT = json.loads((Path(__file__).parent / "artifact.json").read_text(encoding="utf-8"))     # name, url, sha256


def _clean(s):
    s = unicodedata.normalize("NFKC", re.sub(r"<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s).strip()


def _data_file():
    """The data file: $ATLAS_OF_FICTION_DATA if set, else the cached copy, else downloaded. Always checked against its checksum."""
    own = os.environ.get("ATLAS_OF_FICTION_DATA")
    path = Path(own) if own else Path.home() / ".cache" / "atlas_of_fiction" / f"{ARTIFACT['sha256'][:12]}-{ARTIFACT['name']}"
    if not own and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(ARTIFACT["url"], timeout=60) as r:
                shutil.copyfileobj(r, out)
            _check(tmp)
            os.replace(tmp, path)
        except OSError as e:
            raise RuntimeError(f"could not download {ARTIFACT['url']} ({e}); set ATLAS_OF_FICTION_DATA to a local copy") from e
        finally:
            Path(tmp).unlink(missing_ok=True)
    _check(path)
    return path


def _check(path):
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != ARTIFACT["sha256"]:
            raise ValueError(f"{path} is not the data file this version of atlas_of_fiction needs (checksum differs)")


class Atlas:
    """The map's books and everything needed to score a new one against them."""

    def __init__(self, path=None):
        with zipfile.ZipFile(path or _data_file()) as z:
            self.cfg = json.loads(z.read("config.json")); books = json.loads(z.read("books.json"))
            self.E = np.load(io.BytesIO(z.read("embeddings.npy")), allow_pickle=False).astype(np.float32)
        self.wid, self.title = books["wid"], books["title"]
        self.era, self.a = np.array(books["era"]), np.array(books["a"], np.float32)
        self.vocab = {t: i for i, t in enumerate(self.cfg["tags"])}; self.idf = np.array(self.cfg["idf"], np.float32)
        self.G = np.stack([self._tag_vector(t) for t in books["tags"]])
        self.M = np.zeros((len(self.wid), len(self.cfg["motifs"])), np.float32)
        for i, m in enumerate(books["motifs"]):
            self.M[i, m] = 1
        self._model = None

    def _tag_vector(self, idx):
        v = np.zeros(len(self.idf), np.float32); v[idx] = self.idf[idx]
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def genres(self):
        """The genre tags the map knows; others are ignored."""
        return list(self.cfg["tags"])

    def embed(self, text):
        """Text embedding, made the same way as the map's."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.cfg["model"], revision=self.cfg["model_revision"], trust_remote_code=False)
        m, c = self._model, self.cfg
        size = min(c["embed_window"], m.max_seq_length) - m.tokenizer.num_special_tokens_to_add(); stride = min(c["embed_stride"], size)
        offs = m.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
        parts = [text]
        if len(offs) > size:
            starts = range(0, max(len(offs) - size, 0) + stride, stride)
            parts = [text[offs[s][0]:offs[min(s + size, len(offs)) - 1][1]] for s in starts if s < len(offs)]
        v = m.encode(parts, batch_size=2, normalize_embeddings=True, show_progress_bar=False).astype(np.float32).sum(0)
        return v / np.linalg.norm(v)

    def scores(self, title, summary, genres=(), year=None):
        """Similarity (0-1) of a new book to every book on the map, in the order of self.wid."""
        c = self.cfg
        tags = {c["aliases"].get(g.strip().lower(), g.strip().lower()) for g in genres if g.strip()}
        unknown = sorted(tags - self.vocab.keys()); known = sorted(self.vocab[t] for t in tags & self.vocab.keys())
        if unknown:
            warnings.warn(f"genres not on the map, ignored: {', '.join(unknown)} (see Atlas().genres())", stacklevel=3)
        words = len(summary.split())
        if words < c["min_words"]:
            warnings.warn(f"the summary has only {words} words; the map's books have at least {c['min_words']}", stacklevel=3)
        a = c["a_no_tags"] if not known else c["a_short"] if words < c["short_words"] else c["a_default"]
        low = _clean(f"{title}. {summary[:c['max_chars']]}").lower()
        motif = np.array([any(re.search(p, low) for p in pats) for pats in c["motifs"].values()], np.float32)
        era = next((k for k, (lo, hi) in enumerate(c["eras"]) if year is not None and lo <= year < hi), -1)

        lo, hi = c["cos_range"]
        cos = np.clip((self.E @ self.embed(_clean(f"{title}. {summary}")) - lo) / (hi - lo), 0, 1)
        both = self.M @ motif; either = self.M.sum(1) + motif.sum() - both
        tail = (c["genre_weight"] * (self.G @ self._tag_vector(known)) + c["motif_weight"] * both / np.maximum(either, 1)
                + c["era_weight"] * ((self.era == era) & (era >= 0)))
        ap = (self.a + a) / 2
        return ap * cos + (1 - ap) * tail

    def place(self, title, summary, genres=(), year=None, k=10, exclude=()):
        """The k most similar books as (wid, title, score 0-1), best first. exclude: wids to leave out, e.g. the book itself."""
        if isinstance(genres, str):
            raise TypeError("genres must be a list of tags, not a string")
        s = self.scores(title, summary, genres, year); skip = {int(w) for w in exclude}
        best = [i for i in np.argsort(-s, kind="stable")[:k + len(skip)] if self.wid[i] not in skip][:k]
        return [(self.wid[i], self.title[i], round(float(s[i]), 4)) for i in best]


@lru_cache(maxsize=1)
def _atlas():
    return Atlas()


def place(title, summary, genres=(), year=None, k=10, exclude=()):
    """The k books on the map most similar to a new one, as (wid, title, score). See Atlas.place."""
    return _atlas().place(title, summary, genres, year, k, exclude)
