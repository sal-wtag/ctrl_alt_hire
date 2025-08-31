# resume_ranker.py
from __future__ import annotations
from typing import List, Tuple, Dict
import re
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Simple cleaners ---------------------------------------------------------
def normalize(txt: str) -> str:
    if not txt: return ""
    # lowercase, collapse spaces; keep punctuation that helps phrases
    txt = txt.lower()
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

def extract_top_keywords(vectorizer: TfidfVectorizer, tfidf_matrix, doc_index: int, top_k: int = 15) -> List[str]:
    # get top weighted terms for a given doc index
    feature_names = vectorizer.get_feature_names_out()
    row = tfidf_matrix[doc_index].toarray().ravel()
    top_idx = row.argsort()[::-1][:top_k]
    return [feature_names[i] for i in top_idx if row[i] > 0]

@dataclass
class RankedResume:
    name: str
    score: float
    overlap_terms: List[str]
    preview: str

# --- Core ranking ------------------------------------------------------------
def rank_resumes_to_jd(jd_text: str, resumes: List[Tuple[str, str]], top_k_terms: int = 10) -> List[RankedResume]:
    """
    Args:
      jd_text: the job description (single string)
      resumes: list of (name, text) tuples
    Returns:
      sorted list of RankedResume (best first)
    """
    jd_clean = normalize(jd_text)
    docs = [jd_clean]
    names = []
    for (name, text) in resumes:
        names.append(name)
        docs.append(normalize(text))

    # Fit a single TF-IDF model across JD + resumes
    vec = TfidfVectorizer(lowercase=False, stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.95)
    X = vec.fit_transform(docs)  # shape: (1 + N, V)

    # Cosine of each resume vs JD
    jd_vec = X[0:1]
    res_vecs = X[1:]
    sims = cosine_similarity(res_vecs, jd_vec).ravel()  # length N

    # Term overlap explanation: intersect top JD terms with each resume's top terms
    jd_top = set(extract_top_keywords(vec, X, 0, top_k=50))
    ranked: List[RankedResume] = []
    for i, name in enumerate(names, start=0):
        res_top = set(extract_top_keywords(vec, X, i + 1, top_k=50))
        overlap = sorted(jd_top.intersection(res_top), key=lambda t: t)
        # preview first 200 chars of cleaned resume
        prev = docs[i + 1][:200] + ("…" if len(docs[i + 1]) > 200 else "")
        ranked.append(RankedResume(name=name, score=float(sims[i]), overlap_terms=overlap[:top_k_terms], preview=prev))

    # sort high to low
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked
