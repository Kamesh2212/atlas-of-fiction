"""Motif tags per book: the broad regexes (default) or zero-shot NLI (cfg.motif_method = "nli").
NLI: one hypothesis per motif, long texts cut into token chunks; a motif is present if any chunk's
entailment probability reaches that motif's threshold. Scores are cached per model under pipeline/cache/motifs/
(resumable: partial results are saved), so thresholds can be changed without rerunning the model."""
import hashlib, json, re, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "motifs"


def motif_tags(texts, cfg):
    """One set of motif names per text, by cfg.motif_method."""
    if cfg.motif_method == "nli":
        return nli_motifs(texts, cfg)
    from taxonomy import extract_tags
    return [extract_tags(t, cfg.motifs) for t in texts]


def nli_motifs(texts, cfg):
    """List of motif-name sets: score >= cfg.motif_thresholds[name] (missing name: motif_threshold)."""
    S = nli_scores(texts, cfg)
    names = list(cfg.motifs)
    thr = np.array([cfg.motif_thresholds.get(m, cfg.motif_threshold) for m in names])
    hit = S >= thr
    return [{m for m, h in zip(names, row) if h} for row in hit]


def nli_scores(texts, cfg):
    """(len(texts), n_motifs) max-over-chunks entailment probability, columns in cfg.motifs order."""
    names = list(cfg.motifs)
    missing = [m for m in names if m not in cfg.motif_hypotheses]
    if missing:
        raise SystemExit(f"motif_hypotheses has no entry for: {', '.join(missing)}")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", cfg.motif_model)
    folder = CACHE / slug
    folder.mkdir(parents=True, exist_ok=True)
    th = hashlib.sha1("\x00".join(texts).encode("utf-8")).hexdigest()[:10]
    S = np.full((len(texts), len(names)), np.nan, np.float32)
    todo = []
    for j, m in enumerate(names):
        key = hashlib.sha1(json.dumps([cfg.motif_hypotheses[m], cfg.motif_chunk_tokens, cfg.motif_chunk_stride,
                                       th]).encode()).hexdigest()[:10]
        path = folder / f"{re.sub(r'[^A-Za-z0-9]+', '-', m)}_{len(texts)}_{key}.npy"
        if path.exists():
            S[:, j] = np.load(path)
        if np.isnan(S[:, j]).any():
            todo.append((j, path))
    if todo:
        _score(texts, cfg, names, S, todo)
    return S


def _chunks(tokenizer, text, size, stride):
    offs = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
    if len(offs) <= size:
        return [text]
    out = []
    for s in range(0, len(offs), stride):
        out.append(text[offs[s][0]:offs[min(s + size, len(offs)) - 1][1]])
        if s + size >= len(offs):
            break
    return out


def _score(texts, cfg, names, S, todo):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg.motif_model, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.motif_model, trust_remote_code=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    if dev == "cuda":
        model.half()
    ent = {k.lower(): v for k, v in model.config.label2id.items()}["entailment"]
    parts = [_chunks(tok, t, cfg.motif_chunk_tokens, cfg.motif_chunk_stride) for t in texts]
    owner = np.repeat(np.arange(len(texts)), [len(p) for p in parts])
    flat = [c for p in parts for c in p]
    order = np.argsort([len(c) for c in flat])                    # similar lengths per batch
    print(f"[motifs] {len(texts)} texts, {len(flat)} chunks, {len(todo)} motifs, device {dev}", flush=True)
    for j, path in todo:
        hyp = cfg.motif_hypotheses[names[j]]
        sc = np.full(len(flat), np.nan, np.float32)
        part = path.with_suffix(".partial.npy")
        if part.exists():
            sc = np.load(part)
            if len(sc) != len(flat):
                sc = np.full(len(flat), np.nan, np.float32)
        last = time.time()
        for b in range(0, len(order), cfg.motif_batch_size):
            idx = order[b:b + cfg.motif_batch_size]
            if not np.isnan(sc[idx]).any():
                continue
            enc = tok([flat[i] for i in idx], [hyp] * len(idx), truncation="only_first", max_length=512,
                      padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits.float(), -1)[:, ent]
            sc[idx] = p.cpu().numpy()
            if time.time() - last > 60:                           # checkpoint so a sleep or crash loses little
                np.save(part, sc); last = time.time()
                print(f"[motifs] {names[j]}: {b / len(order):.0%} ({time.time() - t0:.0f}s)", flush=True)
        best = np.full(len(texts), -1.0, np.float32)
        np.maximum.at(best, owner, sc)
        np.save(path, best)
        part.unlink(missing_ok=True)
        S[:, j] = best
        print(f"[motifs] {names[j]} done ({time.time() - t0:.0f}s)", flush=True)
    info = dict(device=dev, seconds=round(time.time() - t0, 1), chunks=len(flat), batch=cfg.motif_batch_size)
    (CACHE / "last_run.json").write_text(json.dumps(info), encoding="utf-8")
