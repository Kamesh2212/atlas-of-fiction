"""Genre taxonomy and text helpers, taken unchanged from the original Maps_of_Fiction.py pipeline
(its canonicalisation aliases, genre hierarchy, facet lexicons and helper functions)."""
import ast, re, unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# --------------------- Canonicalization aliases ---------------------
ALIASES = {
    "sci-fi": "science fiction",
    "hard sf": "hard science fiction",
    "soft sf": "soft science fiction",
    "magic realism": "magical realism",
    "roman Ã  clef": "roman à clef",
    "roman Ã  clef": "roman à clef",
    "kÃ¼nstlerroman": "künstlerroman",
    "ya": "young adult literature",
    "paranomal romance": "paranormal romance",
}
def canon(term: str) -> str:
    t = term.strip().lower()
    return ALIASES.get(t, t)

# --------------------- Genre hierarchy (lowercased copy) ---------------------
genre_hierarchy = {
    "Speculative Fiction": {
        "Speculative Fiction": ["speculative fiction"],
        "Science Fiction": [
            "science fiction","sci-fi","hard science fiction","soft science fiction","science fantasy",
            "cyberpunk","postcyberpunk","biopunk","alien invasion","first contact",
            "time travel","dystopia","dystopian","utopian and dystopian fiction","utopian fiction",
            "apocalyptic and post-apocalyptic fiction","post-apocalyptic","apocalyptic",
            "future history","edisonade","military science fiction","social science fiction",
            "planetary romance","space opera","space western","subterranean fiction","lost world",
            "human extinction","post-holocaust","transhumanism","sword and planet","techno-thriller",
            "new weird","zombie","zombies in popular culture","scientific romance"
        ],
        "Fantasy": [
            "fantasy","high fantasy","low fantasy","epic science fiction and fantasy","epic fantasy",
            "heroic fantasy","urban fantasy","dark fantasy","comic fantasy","contemporary fantasy",
            "bangsian fantasy","fantasy of manners","fantastique",
            "fairy tale","fairytale fantasy","mythology","magical realism","magic realism",
            "juvenile fantasy","medieval romance","chivalric romance",
            "paranormal romance","supernatural","superhero fiction","vampire fiction","wuxia",
            "planetary romance"
        ],
        "Horror": [
            "horror","gothic fiction","american gothic fiction","ghost story","supernatural",
            "paranormal romance","paranomal romance"
        ],
        "Alternate History": ["alternate history","steampunk","historical fantasy"],
    },
    "Realistic Fiction": {
        "Romance": [
            "romance","romance novel","romantic comedy","chick lit","indian chick lit",
            "colonial united states romance","elizabethan romance","georgian romance","regency romance",
            "paranormal romance"
        ],
        "Drama": [
            "drama","literary fiction","literary realism","absurdist fiction","bildungsroman",
            "campus novel","coming of age","inspirational","künstlerroman",
            "morality play","psychological novel","roman à clef","social novel",
            "tragicomedy","urban fiction","gay themed","gay novel","lgbt literature","industrial novel",
            "modernism","postmodernism","novel","novella","play","poetry","prose","prose poetry",
            "first-person narrative","parallel novel","mashup","fictional crossover"
        ],
        "Historical Fiction": [
            "historical fiction","historical novel","historical whodunnit",
            "war novel","western","western fiction","industrial novel"
        ],
        "Crime/Thriller/Mystery": [
            "crime fiction","crime","detective fiction","detective","mystery","whodunit","locked room mystery",
            "hardboiled","noir","police procedural","spy fiction","suspense","thriller","techno-thriller",
            "conspiracy","conspiracy fiction","true crime","catastrophic literature"
        ],
    },
    "Cross-Genre / YA / Childrens": {
        "Young Adult (YA)": ["young adult literature","youth"],
        "Middle Grade / Children’s": ["children's literature","picture book"],
        "Adventure": [
            "adventure","adventure novel","foreign legion","naval adventure",
            "picaresque novel","robinsonade","sea story","sports"
        ],
        "Campus / School Stories": [
            "boys' school stories","english public-school stories","school story","campus novel"
        ],
    },
    "Graphic & Experimental": {
        "Comics / Graphic Novel": ["comics","comic book","graphic novel","comic science fiction","superhero fiction"],
        "Experimental / Postmodern": [
            "ergodic literature","experimental literature","modernism","postmodernism",
            "parallel novel","mashup","fictional crossover"
        ],
        "Satire / Parody": ["satire","parody","pastiche","farce","humour","black comedy","comedy",
                            "comedy of manners","tragicomedy"],
        "Forms & Formats": [
            "autobiographical comics","gamebook","first-person narrative","novel","novella",
            "play","poetry","prose","prose poetry","comic novel","coming of age"
        ],
    },
}
hier_lc = {P.lower(): {S.lower(): [canon(t) for t in terms]
                       for S, terms in sec.items()}
           for P, sec in genre_hierarchy.items()}

# ----------------------------- FACET LEXICONS -----------------------------
SETTING_PATTERNS = {
    "gothic":             [r"\bgothic\b", r"\bmoor(s)?\b", r"\bmanor\b", r"\babbey\b"],
    "victorian england":  [r"\bvictorian\b", r"\b(london|york|manchester)\b"],
    "new york":           [r"\bnew york\b", r"\bnyc\b", r"\bmanhattan\b", r"\bbrooklyn\b"],
    "rural":              [r"\brural\b", r"\bfarm\b", r"\bvillage\b"],
    "sea":                [r"\bsea\b", r"\bocean\b", r"\bvoyage\b", r"\bwhale\b"],
    "space":              [r"\bspace\b", r"\bspaceship\b", r"\binterstellar\b", r"\bplanet\b"],
    "american south":     [r"\b(louisiana|mississippi|alabama|georgia|carolina)\b"],
}
TIME_PATTERNS = {
    "medieval":      [r"\bmedieval\b", r"\bmiddle ages\b"],
    "renaissance":   [r"\brenaissance\b"],
    "18th century":  [r"\b1?7\d{2}s\b", r"\b18th century\b"],
    "19th century":  [r"\b1?8\d{2}s\b", r"\b19th century\b", r"\bvictorian\b"],
    "early 20th":    [r"\b1?9(0|1|2)\d{s}?\b", r"\bearly 20(th)? century\b"],
    "late 20th":     [r"\b1?9(6|7|8|9)\d{s}?\b", r"\blate 20(th)? century\b", r"\bcold war\b"],
    "contemporary":  [r"\b2\d{3}s?\b", r"\b21st century\b", r"\bcontemporary\b", r"\bmodern\b"],
    "near-future":   [r"\bnear[- ]future\b", r"\bdystopia(n)?\b", r"\bpost-apocalyptic\b"],
}
MOTIF_PATTERNS = {
    "coming-of-age": [r"\bcoming of age\b", r"\bbildungsroman\b"],
    "detective":     [r"\bdetective\b", r"\binvestigat(e|ion|or)\b", r"\bwhodunit\b"],
    "revenge":       [r"\brevenge\b", r"\bvengeance\b"],
    "haunted house": [r"\bhaunted\b", r"\bghost\b", r"\bpossession\b"],
    "plague":        [r"\bplague\b", r"\bpandemic\b", r"\bepidemic\b"],
    "quest":         [r"\bquest\b", r"\bprophecy\b", r"\brelic\b"],
    "forbidden love":[r"\bforbidden love\b", r"\bstar[- ]crossed\b"],
}

# ----------------------------- HELPERS -----------------------------
def clean_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_genres_cell(x):
    if pd.isna(x): return set()
    if isinstance(x, str):
        s = x.strip()
        if not s or s in ("[]","{}"): return set()
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (list, tuple)):
                return {canon(str(v)) for v in val if str(v).strip()}
            if isinstance(val, dict):
                return {canon(str(v)) for v in val.values() if str(v).strip()}
        except Exception:
            pass
        for sep in ["|", ",", ";", "/"]:
            if sep in s:
                return {canon(part) for part in s.split(sep) if part.strip()}
        return {canon(s)}
    if isinstance(x, (list, tuple)):
        return {canon(str(v)) for v in x if str(v).strip()}
    if isinstance(x, dict):
        return {canon(str(v)) for v in x.values() if str(v).strip()}
    return {canon(str(x))}

def classify_genres(genre_set):
    prims, secs = set(), set()
    for p, secmap in hier_lc.items():
        for s, terms in secmap.items():
            if any(t in genre_set for t in terms):
                prims.add(p); secs.add(s)
    primary = ", ".join(sorted(prims)) if prims else "unclassified"
    secondary = ", ".join(sorted(secs)) if secs else ""
    return primary, secondary, sorted(set(genre_set))

def build_tertiary_to_primary_map(hier_lc):
    t2p = defaultdict(set)
    for p, secmap in hier_lc.items():
        for _, terms in secmap.items():
            for t in terms:
                t2p[t].add(p)
    return t2p

def norm_list_cell(cell):
    if pd.isna(cell) or str(cell).strip() == "": return []
    parts = re.split(r"[|,;]", str(cell))
    return [canon(p) for p in parts if p.strip()]

def choose_dominant_primary(primary_cell, tertiary_cell, t2p):
    primaries  = norm_list_cell(primary_cell)
    tertiaries = [canon(t) for t in norm_list_cell(tertiary_cell)]
    if not primaries: return "unclassified", []
    if len(primaries) == 1:
        p = primaries[0]
        contrib = [t for t in tertiaries if p in t2p.get(t, set())]
        return p, sorted(set(contrib))
    counts = Counter()
    contrib_terms = defaultdict(list)
    for t in tertiaries:
        for p in t2p.get(t, set()):
            if p in primaries:
                counts[p] += 1
                contrib_terms[p].append(t)
    if not counts:
        return ", ".join(sorted(primaries)), []
    mx = max(counts.values())
    top = [p for p, c in counts.items() if c == mx]
    chosen = ", ".join(sorted(top))
    terms = sorted(set(t for p in top for t in contrib_terms[p]))
    return chosen, terms

def filter_secondaries_to_primaries(secondary_cell, chosen_primary_str):
    secs = norm_list_cell(secondary_cell)
    if not secs: return ""
    chosen = norm_list_cell(chosen_primary_str)
    valid = set()
    for p in chosen:
        valid |= set(hier_lc.get(p, {}).keys())
    kept = [s for s in secs if s in valid]
    return ", ".join(sorted(set(kept)))

def extract_tags(text: str, patt_dict: dict) -> set:
    t = text.lower()
    tags = set()
    for tag, pats in patt_dict.items():
        if any(re.search(p, t) for p in pats):
            tags.add(tag)
    return tags

def jaccard(A, B):
    if not A and not B: return 0.0
    u = len(A | B)
    return 0.0 if u == 0 else len(A & B) / u

def jaccard_matrix_from_sets(list_of_sets):
    n = len(list_of_sets)
    J = np.zeros((n,n), float)
    for i in range(n):
        for j in range(i+1,n):
            J[i,j] = J[j,i] = jaccard(list_of_sets[i], list_of_sets[j])
    np.fill_diagonal(J, 1.0)
    return J

def minmax01(M):
    X = M.copy()
    n = X.shape[0]
    mask = ~np.eye(n, dtype=bool)
    vals = X[mask]
    if vals.size == 0: return X
    vmin, vmax = vals.min(), vals.max()
    X[mask] = 0.0 if vmax <= vmin else (X[mask]-vmin)/(vmax-vmin)
    return X

def mutual_knn_edges(S, k=10, min_w=None):
    n = S.shape[0]
    nbrs = np.argsort(-S, axis=1)[:, 1:k+1]
    is_nbr = np.zeros_like(S, dtype=bool)
    for i in range(n): is_nbr[i, nbrs[i]] = True
    mutual = is_nbr & is_nbr.T
    edges = []
    for i in range(n):
        js = np.where(mutual[i])[0]
        for j in js:
            if i < j:
                w = float(S[i,j])
                if (min_w is None) or (w >= min_w):
                    edges.append((i,j,w))
    return edges

def to_igraph_and_leiden(G, resolution=0.05, seed=42):
    try:
        import igraph as ig, leidenalg as la
    except Exception:
        import community as community_louvain
        part = community_louvain.best_partition(G, weight='weight', random_state=seed)
        mod  = community_louvain.modularity(part, G, weight='weight')
        labels = np.array([part[n] for n in G.nodes()])
        return labels, mod, "louvain"
    id2ix = {n:i for i,n in enumerate(G.nodes())}
    edges = [(id2ix[u], id2ix[v]) for u,v in G.edges()]
    wts   = [G[u][v].get("weight",1.0) for u,v in G.edges()]
    g = ig.Graph(n=len(id2ix), edges=edges, directed=False)
    g.es["weight"] = wts
    part = la.find_partition(g, la.CPMVertexPartition,
                             weights="weight",
                             resolution_parameter=resolution,
                             seed=seed)
    labels = np.zeros(len(id2ix), dtype=int)
    for cid, verts in enumerate(part):
        for v in verts: labels[v] = cid
    return labels, part.quality(), "leiden"
