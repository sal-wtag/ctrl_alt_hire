import re, yaml
from pathlib import Path
from typing import Dict, Any, List, Tuple
from nltk.tokenize import sent_tokenize
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

# Load rules
CFG = yaml.safe_load(Path("config/bias_enriched.yml").read_text(encoding="utf-8"))
RULE_FLAGS: List[Dict[str, Any]] = CFG["flags"]
ALLOWLIST = [s.lower() for s in CFG.get("allowlist_contexts", [])]

# Optional color map for UI (first category decides the color)
CATEGORY_COLORS = {
    "gender": "#bfdbfe",
    "age": "#fecaca",
    "disability": "#fbcfe8",
    "nationality_language": "#bbf7d0",
    "hype": "#fde68a",
}

# Detect headings
HEADING_RE = re.compile(r"^\s*(#+\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*:?\s*$")

def is_heading(line: str) -> bool:
    t = line.strip()
    if t.lower().strip(":") in ALLOWLIST:
        return True
    if HEADING_RE.match(t):
        return True
    if t.isupper() and len(t.split()) <= 6:
        return True
    return False

def token_boundary_spans(pattern: str, text: str) -> List[Tuple[int,int,str]]:
    out: List[Tuple[int,int,str]] = []
    for m in re.finditer(pattern, text, re.IGNORECASE):
        out.append((m.start(), m.end(), m.group(0)))
    return out

def fuzzy_token_match(term: str, text: str, cutoff: int = 90) -> bool:
    # Compare against tokens only (prevents 'his' inside 'responsibilities')
    for tok in re.findall(r"\b[\w'-]{3,}\b", text.lower()):
        if fuzz.token_set_ratio(term.lower(), tok) >= cutoff:
            return True
    return False

def rank_by_tfidf(sentences: List[str], bias_terms: List[str]) -> List[int]:
    if not sentences:
        return []
    docs = sentences + [" ".join(bias_terms)]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1)
    X = vec.fit_transform(docs)
    sims = (X[:-1] @ X[-1].T).toarray().ravel()
    return list(reversed(sims.argsort()))

def generate_candidates(doc_text: str) -> List[Dict[str, Any]]:
    """
    Returns a list of candidate sentences flagged by rules (TF-IDF+Regex+Fuzzy).
    Shape:
      {
        "idx": <sentence index>,
        "sentence": <text>,
        "categories": [<str>, ...],
        "rule_spans": [{"start": int, "end": int, "text": str}, ...]
      }
    """
    sentences = [s.strip() for s in sent_tokenize(doc_text)]
    # Build rough vocabulary of bias terms (from patterns) to steer TF-IDF
    flat_terms: List[str] = []
    for f in RULE_FLAGS:
        for pat in f.get("patterns", []):
            flat_terms.append(re.sub(r"[^\w\s'-]", " ", pat).strip())

    order = rank_by_tfidf(sentences, flat_terms) or list(range(len(sentences)))
    seen = set()
    cands: List[Dict[str, Any]] = []

    for idx in order:
        s = sentences[idx]
        if not s or is_heading(s):
            continue

        hit_cats, hit_spans = set(), []
        for f in RULE_FLAGS:
            cat = f["category"]
            # Regex patterns (should already include \b boundaries in YAML)
            for pat in f.get("patterns", []):
                spans = token_boundary_spans(pat, s)
                if spans:
                    hit_cats.add(cat)
                    hit_spans.extend(spans)
            # Fuzzy (unigrams; token-safe)
            for term in f.get("fuzzy_terms", []):
                if fuzzy_token_match(term, s, cutoff=f.get("cutoff", 90)):
                    hit_cats.add(cat)

        if hit_cats:
            key = (s, tuple(sorted(hit_cats)))
            if key in seen:
                continue
            seen.add(key)
            cands.append({
                "idx": idx,
                "sentence": s,
                "categories": sorted(hit_cats),
                "rule_spans": [{"start": a, "end": b, "text": t} for a,b,t in hit_spans]
            })
    return cands
