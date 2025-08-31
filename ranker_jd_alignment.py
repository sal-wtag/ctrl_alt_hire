# ranker_jd_alignment.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class ScoreBreakdown:
    name: str
    total: float
    skills_score: float
    exp_score: float
    text_sim: float
    gh_score: float
    covered: List[str]
    missing: List[str]
    preview: str

def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip()

def github_heuristic(text: str, handles: List[str]) -> float:
    """
    0..1 heuristic: presence of github handle/URL, keywords like 'open source', 'stars', 'forks'.
    """
    t = _norm(text).lower()
    base = 0.0
    if handles or "github.com" in t:
        base += 0.5
    if "open source" in t: base += 0.2
    if re.search(r"\b(stars?|forks?)\b", t): base += 0.1
    if "contributor" in t or "maintainer" in t: base += 0.2
    return min(base, 1.0)

def tfidf_sim(jd: str, res: str) -> float:
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1,2), min_df=1, max_df=0.95)
    X = vec.fit_transform([jd, res])
    return float(cosine_similarity(X[0:1], X[1:2])[0,0])

def score_resume_against_jd(jd_text: str,
                            jd_profile: Dict[str, Any],
                            resume_text: str,
                            resume_parse: Dict[str, Any],
                            weights = (0.50, 0.20, 0.20, 0.10)) -> ScoreBreakdown:
    W_SKILLS, W_EXP, W_TXT, W_GH = weights
    jd_skills = jd_profile.get("skills", {})
    res_sk = resume_parse["skills"]

    # Skills score
    imp_sum = sum(v["importance"] for v in jd_skills.values()) or 1.0
    covered, missing = [], []
    acc = 0.0
    for canon, meta in jd_skills.items():
        imp = meta["importance"]
        if canon in res_sk:
            covered.append(canon)
            # match_strength from fuzzy * importance
            acc += imp * min(1.0, 0.6 + 0.4*res_sk[canon])  # 0.6 base if present + fuzz bonus
        else:
            missing.append(canon)
    skills_score = acc / imp_sum  # 0..1

    # Experience score (normalize: 0 years = 0.0; 10+ = 1.0)
    yrs = float(resume_parse.get("years", 0.0))
    exp_score = min(yrs / 10.0, 1.0)

    # Text similarity
    text_sim = tfidf_sim(jd_text, resume_text)  # already 0..1-ish

    # GitHub heuristic
    gh_score = github_heuristic(resume_text, resume_parse.get("github", []))

    total = (W_SKILLS*skills_score) + (W_EXP*exp_score) + (W_TXT*text_sim) + (W_GH*gh_score)
    return ScoreBreakdown(
        name="",
        total=round(total, 4),
        skills_score=round(skills_score, 3),
        exp_score=round(exp_score, 3),
        text_sim=round(text_sim, 3),
        gh_score=round(gh_score, 3),
        covered=covered,
        missing=missing,
        preview=_norm(resume_text)[:240] + ("…" if len(resume_text) > 240 else "")
    )
