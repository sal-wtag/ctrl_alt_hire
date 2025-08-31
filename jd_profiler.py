# jd_profiler.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import re, yaml
from pathlib import Path
from rapidfuzz import fuzz

SKILLS = yaml.safe_load(Path("config/skills.yml").read_text(encoding="utf-8"))["skills"]

SECTION_HEADERS = [
    "responsibilities", "requirements", "qualifications", "about the role",
    "what you'll do", "what you will do", "skills", "must have", "nice to have"
]

def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip().lower()

def split_sections(text: str) -> Dict[str, str]:
    t = _norm(text)
    # naive split by header lines
    parts = re.split(r"\n+", t)
    buckets: Dict[str, List[str]] = {"other": []}
    current = "other"
    for line in parts:
        hdr = re.sub(r"[:*•\-]+$", "", line).strip()
        if any(hdr.startswith(h) for h in SECTION_HEADERS):
            current = hdr
            buckets.setdefault(current, [])
        buckets[current].append(line)
    return {k: "\n".join(v) for k, v in buckets.items()}

def find_skills(text: str, cutoff: int = 88) -> List[Tuple[str, float, str]]:
    """
    Returns [(canonical_skill, match_strength[0..1], matched_phrase)]
    """
    t = _norm(text)
    hits: List[Tuple[str, float, str]] = []
    for canon, meta in SKILLS.items():
        terms = [canon] + meta.get("synonyms", [])
        best = (None, 0.0)
        for term in terms:
            # token-safe fuzzy (phrase to text)
            score = fuzz.partial_ratio(term.lower(), t)
            if score > best[1]:
                best = (term, score)
        if best[0] and best[1] >= cutoff:
            hits.append((canon, best[1] / 100.0, best[0]))
    return hits

def build_jd_profile(jd_text: str) -> Dict[str, Any]:
    """
    Output:
      {
        "skills": {canon: {"importance": float, "examples": [str] }},
        "raw": {... meta}
      }
    """
    sections = split_sections(jd_text)
    # base detection across the whole JD
    base_hits = find_skills(jd_text)

    # per-section boosts
    sec_boost_map = {}
    for name, body in sections.items():
        sec_hits = find_skills(body)
        boost = 0.15 if any(h in name for h in ["responsibilities","requirements","must have"]) else 0.08
        for canon, strength, phrase in sec_hits:
            sec_boost_map.setdefault(canon, 0.0)
            sec_boost_map[canon] = max(sec_boost_map[canon], boost * strength)

    # frequency boost: count occurrences of canonical + synonyms
    freq: Dict[str, int] = {}
    t = _norm(jd_text)
    for canon, meta in SKILLS.items():
        terms = [canon] + meta.get("synonyms", [])
        c = 0
        for term in terms:
            c += len(re.findall(rf"\b{re.escape(term.lower())}\b", t))
        if c > 0:
            freq[canon] = c

    # assemble importance
    prof = {"skills": {}, "raw": {"sections": list(sections.keys())}}
    for canon, strength, phrase in base_hits:
        base_wt = float(SKILLS[canon].get("weight", 1.0))
        section_bonus = sec_boost_map.get(canon, 0.0)
        freq_bonus = min((freq.get(canon, 0) - 1) * 0.05, 0.25)  # +5% per repeat (cap 25%)
        importance = base_wt * (0.7 + 0.3*strength) * (1.0 + section_bonus + freq_bonus)
        prof["skills"].setdefault(canon, {"importance": 0.0, "examples": set()})
        prof["skills"][canon]["importance"] = max(prof["skills"][canon]["importance"], importance)
        prof["skills"][canon]["examples"].add(phrase)

    # normalize & freeze example sets
    if prof["skills"]:
        max_imp = max(v["importance"] for v in prof["skills"].values())
        for v in prof["skills"].values():
            v["importance"] = round(v["importance"] / max(1e-6, max_imp), 3)  # 0..1
            v["examples"] = sorted(v["examples"])
    return prof
