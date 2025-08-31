# resume_parser.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import re, yaml
from pathlib import Path
from rapidfuzz import fuzz

SKILLS = yaml.safe_load(Path("config/skills.yml").read_text(encoding="utf-8"))["skills"]

def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "")).strip().lower()

def extract_github_handles(text: str) -> List[str]:
    handles = set()
    for m in re.finditer(r"github\.com/([A-Za-z0-9-]+)", text, flags=re.I):
        handles.add(m.group(1))
    for m in re.finditer(r"github\s*[:\-]\s*([A-Za-z0-9-]+)", text, flags=re.I):
        handles.add(m.group(1))
    return sorted(handles)

def extract_years_experience(text: str) -> float:
    # simple heuristic: max "X years" mentioned (cap at 20)
    yrs = 0.0
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", text, flags=re.I):
        yrs = max(yrs, float(m.group(1)))
    return min(yrs, 20.0)

def find_skills(text: str, cutoff: int = 88) -> Dict[str, float]:
    t = _norm(text)
    hits: Dict[str, float] = {}
    for canon, meta in SKILLS.items():
        best = 0.0
        for term in [canon] + meta.get("synonyms", []):
            best = max(best, fuzz.partial_ratio(term.lower(), t))
        if best >= cutoff:
            hits[canon] = round(best / 100.0, 3)
    return hits

def parse_resume(text: str) -> Dict[str, Any]:
    return {
        "skills": find_skills(text),
        "years": extract_years_experience(text),
        "github": extract_github_handles(text)
    }
