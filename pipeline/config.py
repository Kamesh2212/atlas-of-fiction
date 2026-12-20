"""Every tunable of build_big.py. The defaults reproduce the published map.
Override any field with `build_big.py --config file.json`, e.g. {"k_keep": 8}."""
import json
from dataclasses import dataclass, field, fields
from pathlib import Path


def _motifs():
    return {
        "coming-of-age": [r"\bcoming of age\b", r"\bbildungsroman\b", r"\bboarding school\b", r"\bschool\b"],
        "detective": [r"\bdetective\b", r"\binvestigat\w*", r"\bwhodunit\b", r"\bmurder\b"],
        "revenge": [r"\brevenge\b", r"\bvengeance\b"],
        "haunted/horror": [r"\bhaunted\b", r"\bghost\b", r"\bpossess\w*", r"\bvampire\w*", r"\bmonster\b"],
        "plague/apocalypse": [r"\bplague\b", r"\bpandemic\b", r"\bapocalyp\w*", r"\bepidemic\b"],
        "quest": [r"\bquest\b", r"\bprophecy\b", r"\bwizard\b", r"\bmagic\w*"],
        "love": [r"\bforbidden love\b", r"\bstar[- ]crossed\b", r"\bmarriage\b", r"\bromance\b", r"\bfall\w* in love\b"],
        "war/space": [r"\bwar\b", r"\bfleet\b", r"\bspace\b", r"\balien\w*", r"\bplanet\b"],
    }


def _hypotheses():
    return {
        "coming-of-age": "This story is about a young person growing up.",
        "detective": "This story involves a detective investigating a crime.",
        "revenge": "This story involves revenge.",
        "haunted/horror": "This story involves ghosts, monsters or horror.",
        "plague/apocalypse": "This story involves a plague or the end of the world.",
        "quest": "This story involves a quest, a prophecy or magic.",
        "love": "This story is a love story.",
        "war/space": "This story involves war or outer space.",
    }


@dataclass
class Config:
    # load
    min_words: int = 25                 # shorter summaries are dropped
    max_chars: int = 3000               # summary characters passed to the motif step, and to the embedding in truncate mode
    # embed
    model: str = "BAAI/bge-m3"
    batch_size: int = 2                 # long windows; MiniLM is fine with 64
    embed_mode: str = "chunked"         # "truncate": one pass, the model cuts at its token limit;
                                        # "chunked": the whole summary (max_chars ignored) in windows, mean-pooled
    embed_window: int = 8192            # chunked: tokens per window, special tokens included (capped at the model's limit)
    embed_stride: int = 8190            # chunked: tokens from one window start to the next
    # similarity: S = a*cos + (1-a)*(genre + motif + era) + author_bonus
    a_default: float = 0.60             # weight of the text cosine (a-values and weights tuned in T7, see eval/REPORT.md)
    a_short: float = 0.62               # ... for summaries under short_words words
    a_no_tags: float = 0.92             # ... for books without genre tags (none in this dataset)
    short_words: int = 80
    genre_weight: float = 0.80
    motif_weight: float = 0.10
    era_weight: float = 0.10
    era_mode: str = "bins"              # "bins": 1 if same entry in `eras`; "kernel": exp(-(year gap / era_sigma)^2), 0 if a year is missing
    era_sigma: float = 15.0             # kernel: year gap (years) at which the era term has fallen to 1/e
    author_bonus: float = 0.06
    motifs: dict = field(default_factory=_motifs)                       # name -> regexes
    motif_method: str = "regex"         # "regex": the patterns above; "nli": zero-shot NLI (pipeline/motifs.py)
    motif_model: str = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
    motif_hypotheses: dict = field(default_factory=_hypotheses)         # nli: motif -> hypothesis
    motif_thresholds: dict = field(default_factory=dict)                # nli: motif -> entailment probability needed
    motif_threshold: float = 0.5        # nli: threshold for motifs not in motif_thresholds
    motif_chunk_tokens: int = 400       # nli: summary tokens per chunk (a motif is present if any chunk passes)
    motif_chunk_stride: int = 300
    motif_batch_size: int = 32
    eras: list = field(default_factory=lambda: [[0, 1850], [1850, 1900], [1900, 1945],
                                                [1945, 1980], [1980, 2000], [2000, 3000]])  # [from, to)
    cos_percentiles: list = field(default_factory=lambda: [1.0, 99.95])  # cosine rescaled to 0..1 between these
    cos_samples: int = 3_000_000        # random pairs used for the percentiles
    cos_seed: int = 1
    block: int = 700                    # rows per similarity block (memory use)
    k_neigh: int = 30                   # neighbours kept per book before the graph step
    # graph
    k_keep: int = 10                    # mutual k-nearest-neighbour edges
    # cluster
    seed: int = 42                      # Leiden seed
    resolutions: list = field(default_factory=lambda: [0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2])
    fallback_resolution: float = 1.0    # used if no resolution passes the size caps
    big_cluster: int = 25               # size from which a cluster counts as big
    min_big_clusters: int = 8
    max_top_share: float = 0.12         # largest cluster holds at most this share of books
    ari_seeds: int = 5                  # seeds 0..n-1 for the stability score
    consensus: bool = True              # final partition = Leiden on the co-assignment weights of many runs
    consensus_runs: int = 50            # Leiden runs behind one consensus partition
    consensus_checks: int = 5           # independent consensus partitions compared for consensus_ari
    # sub-communities and names (pipeline/communities.py)
    sub_split: int = 300                # communities with more books than this are split
    sub_min: int = 15                   # smallest sub-community; smaller ones are merged
    name_words: int = 3                 # summary terms in a community name
    name_terms: int = 2                 # genre tags in the plain names (evaluate.py, and pairs of books)
    name_min_count: int = 3             # books in the community a tag needs to name it
    generic_tags: list = field(default_factory=lambda: ["fiction", "novel", "speculative fiction", "children's literature"])
    # layout
    layout_seed: int = 42
    layout_radius: float = 520.0        # radius_percentile of the books are scaled to this distance
    radius_percentile: float = 97.0
    # export
    max_tags: int = 8                   # genre tags stored per book
    top_similar: int = 5                # similar books stored per book


def load_config(path=None) -> Config:
    over = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    unknown = sorted(set(over) - {f.name for f in fields(Config)})
    if unknown:
        raise SystemExit(f"unknown config keys: {', '.join(unknown)}")
    cfg = Config(**over)
    if not (1 <= cfg.k_keep <= cfg.k_neigh and 1 <= cfg.top_similar <= cfg.k_neigh):
        raise SystemExit("need 1 <= k_keep <= k_neigh and 1 <= top_similar <= k_neigh")
    if cfg.ari_seeds < 1 or cfg.consensus_runs < 1 or cfg.consensus_checks < 2:
        raise SystemExit("need ari_seeds >= 1, consensus_runs >= 1 and consensus_checks >= 2")
    if cfg.motif_method not in ("regex", "nli"):
        raise SystemExit('motif_method must be "regex" or "nli"')
    if not 1 <= cfg.motif_chunk_stride <= cfg.motif_chunk_tokens <= 480:
        raise SystemExit("need 1 <= motif_chunk_stride <= motif_chunk_tokens <= 480")
    if cfg.embed_mode not in ("truncate", "chunked"):
        raise SystemExit('embed_mode must be "truncate" or "chunked"')
    if not 1 <= cfg.embed_stride <= cfg.embed_window - 2:
        raise SystemExit("need 1 <= embed_stride <= embed_window - 2 (no gaps between windows)")
    return cfg
