"""Build the data file of the atlas_of_fiction package (design/DESIGN.md, T15).
Run from the repo root: python pipeline/export_place.py     (needs data/ and the cached embeddings)
Writes build/atlas-place-v1.zip (a release asset) and its checksum to package/atlas_of_fiction/artifact.json.
The file holds embeddings, tags, motif flags and settings; no plot summary."""
import hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

import build_big as bb
from config import Config
from taxonomy import ALIASES

NAME = "atlas-place-v1.zip"
URL = f"https://github.com/Kamesh2212/atlas-of-fiction/releases/download/data-v1/{NAME}"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"       # of BAAI/bge-m3, the one the cached embeddings were made with
SETTINGS = ("model", "embed_window", "embed_stride", "max_chars", "min_words", "a_default", "a_short", "a_no_tags", "short_words",
            "genre_weight", "motif_weight", "era_weight", "motifs", "eras")


def build(path, cfg, df, tags, texts, E, f):
    """Write the data file for the books of bb.load(cfg), their embeddings E and bb._features() f; returns its sha256."""
    if (cfg.motif_method, cfg.era_mode, cfg.embed_mode) != ("regex", "bins", "chunked") or cfg.model != "BAAI/bge-m3":
        raise SystemExit("the package only implements regex motifs, era bins and whole-summary bge-m3 embeddings")
    names = sorted(f.vocab, key=f.vocab.get)
    n = np.zeros(len(names))
    for ts in tags:
        n[[f.vocab[t] for t in set(ts)]] += 1
    config = {k: getattr(cfg, k) for k in SETTINGS} | dict(
        model_revision=REVISION, cos_range=[float(f.lo), float(f.hi)], aliases=ALIASES, tags=names,
        idf=[float(x) for x in np.log((1 + len(df)) / (1 + n)) + 1])                   # as in TfidfTransformer
    books = dict(wid=[int(w) for w in df.Wikipedia_ID], title=[str(t).strip() for t in df.Title],
                 tags=[[f.vocab[t] for t in ts] for ts in tags], motifs=[row.indices.tolist() for row in f.Xm],
                 era=f.era.tolist(), a=[round(float(x), 4) for x in f.a_item])
    buf = io.BytesIO(); np.save(buf, E.astype(np.float16))
    dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in (("config.json", dump(config)), ("books.json", dump(books)), ("embeddings.npy", buf.getvalue())):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED, 9)      # fixed date: same input, same checksum
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cfg = Config(); df, tags, _, texts = bb.load(cfg); E = bb.embed(texts, cfg)
    path = bb.REPO / "build" / NAME
    sha = build(path, cfg, df, tags, texts, E, bb._features(df, tags, texts, E, cfg))
    (bb.REPO / "package" / "atlas_of_fiction" / "artifact.json").write_text(
        json.dumps(dict(name=NAME, url=URL, sha256=sha), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, sha256 {sha})")


if __name__ == "__main__":
    main()
