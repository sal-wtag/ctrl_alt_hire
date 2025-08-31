# screening_bot.py
from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import re
from datetime import datetime, timedelta

# --- Profanity / unsafe terms (simple) ---------------------------------------
_PROFANITY = {
    "fuck","shit","bitch","bastard","asshole","dumb","stupid","idiot","wtf",
    "retard","moron","suck","bullshit","bloody","crap"
}
def detect_profanity(text: str) -> List[str]:
    t = (text or "").lower()
    hits = [w for w in _PROFANITY if re.search(rf"\b{re.escape(w)}\b", t)]
    return sorted(hits)

# --- Tiny NER / info extraction (regexy on purpose) --------------------------
_RX_EMAIL = re.compile(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_RX_PHONE = re.compile(r"(\+?\d[\d\-\s]{7,}\d)")
_RX_YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", re.I)

def extract_email(text: str) -> Optional[str]:
    m = _RX_EMAIL.search(text or "")
    return m.group(1) if m else None

def extract_phone(text: str) -> Optional[str]:
    m = _RX_PHONE.search(text or "")
    return m.group(1) if m else None

def extract_years(text: str) -> Optional[float]:
    m = _RX_YEARS.search(text or "")
    return float(m.group(1)) if m else None

def yesno(text: str) -> Optional[bool]:
    t = (text or "").strip().lower()
    if any(x in t for x in ["yes","yeah","yep","sure","ok","okay","affirm","i can","i am open"]): return True
    if any(x in t for x in ["no","nope","nah","cannot","can't","not really","prefer not"]): return False
    return None

# --- ICS creator (simple) ----------------------------------------------------
def make_ics(summary: str, description: str, start_dt: datetime, duration_min: int = 30, tz: str = "UTC") -> bytes:
    dt_start = start_dt.strftime("%Y%m%dT%H%M%S")
    dt_end = (start_dt + timedelta(minutes=duration_min)).strftime("%Y%m%dT%H%M%S")
    uid = f"{dt_start}-{summary.replace(' ','')[:10]}@ctrl-alt-hire"
    ics = (
        "BEGIN:VCALENDAR\nVERSION:2.0\nPRODID:-//ctrl_alt_hire//screeningbot//EN\n"
        "BEGIN:VEVENT\n"
        f"UID:{uid}\n"
        f"DTSTAMP:{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}\n"
        f"DTSTART:{dt_start}\n"
        f"DTEND:{dt_end}\n"
        f"SUMMARY:{summary}\n"
        f"DESCRIPTION:{description}\n"
        "END:VEVENT\nEND:VCALENDAR\n"
    )
    return ics.encode("utf-8")

# --- JD skill nudge (optional) ----------------------------------------------
def jd_top_skills(jd_profile: Dict[str, Any], k: int = 3) -> List[str]:
    skills = jd_profile.get("skills", {}) if jd_profile else {}
    ordered = sorted(skills.items(), key=lambda kv: kv[1].get("importance", 0.0), reverse=True)
    return [s for s,_ in ordered[:k]]

# --- Bot state machine -------------------------------------------------------
DEFAULT_QUESTIONS = [
    "Could you briefly introduce yourself and your current role?",
    "Do you have prior experience related to this role? Please share one project you’re proud of.",
    "Which university or training program did you complete, and what was your major/focus?",
    "Do you require any workplace accommodations you’d like us to be aware of? (Totally optional)",
    "Are you open to relocating or moving abroad for higher studies in the future?",
    "What’s your preferred email and phone number for scheduling?",
    "When are you available for a 30-minute call in the next few days? (Please suggest date & time)"
]

class ScreeningBot:
    """
    Minimal, JD-aware screening assistant.
    Keeps state: gathered info, asked questions, scheduling.
    """
    def __init__(self, jd_profile: Optional[Dict[str, Any]] = None) -> None:
        self.jd_profile = jd_profile or {}
        self.state: Dict[str, Any] = {
            "step": 0,
            "history": [],
            "info": {
                "name": None, "email": None, "phone": None, "years": None,
                "accommodations": None, "relocation_ok": None, "study_abroad_ok": None,
                "availability_text": None
            },
            "scheduled": None  # {"dt": datetime, "ics_bytes": bytes}
        }
        self._intro_done = False

    def greet(self) -> str:
        self._intro_done = True
        skills = jd_top_skills(self.jd_profile, 3)
        if skills:
            return (f"Hi! I’m your screening assistant 🤖. I’ll ask a few quick questions "
                    f"related to the role (focus areas: {', '.join(skills)}). "
                    "Feel free to answer briefly; we’ll schedule a call at the end.")
        return ("Hi! I’m your screening assistant 🤖. I’ll ask a few quick questions related to the role. "
                "Feel free to answer briefly; we’ll schedule a call at the end.")

    def _warn_if_profanity(self, user_text: str) -> Optional[str]:
        bad = detect_profanity(user_text)
        if bad:
            return ("⚠️ Friendly reminder: let’s keep language professional. "
                    f"(Detected: {', '.join(bad)})")
        return None

    def _maybe_enrich_info(self, user_text: str) -> None:
        info = self.state["info"]
        if not info["email"]:
            em = extract_email(user_text)
            if em: info["email"] = em
        if not info["phone"]:
            ph = extract_phone(user_text)
            if ph: info["phone"] = ph
        if not info["years"]:
            yrs = extract_years(user_text)
            if yrs is not None: info["years"] = yrs

    def ask_next(self) -> str:
        step = self.state["step"]
        # Insert JD-aware skill probe early
        if step == 0:
            top = jd_top_skills(self.jd_profile, 2)
            if top:
                self.state["step"] += 1
                return (f"Great! Could you share a short example of work with "
                        f"{' and '.join(top)}? (A few lines are fine.)")
        # Otherwise fall back to default sequence
        if step < len(DEFAULT_QUESTIONS):
            q = DEFAULT_QUESTIONS[step]
            self.state["step"] += 1
            return q
        return ("Thanks! I’ve got what I need. If you’d like to propose a date/time for a "
                "30-minute call, share it now (e.g., 'Sept 3, 3pm').")

    def handle(self, user_text: str) -> List[str]:
        responses: List[str] = []
        warn = self._warn_if_profanity(user_text)
        if warn: responses.append(warn)

        self._maybe_enrich_info(user_text)

        # Interpret yes/no on relocation / studies
        t = (user_text or "").lower()
        if any(k in t for k in ["relocat", "move", "abroad"]):
            yn = yesno(t)
            if yn is not None: self.state["info"]["relocation_ok"] = yn
        if "study" in t or "higher" in t or "masters" in t or "phd" in t:
            yn = yesno(t)
            if yn is not None: self.state["info"]["study_abroad_ok"] = yn

        # Try to capture availability and schedule (very simple parse)
        if any(k in t for k in ["available", "availability", "call", "meet", "appointment", "schedule", "time", "tomorrow", "today", "am", "pm"]):
            self.state["info"]["availability_text"] = (self.state["info"].get("availability_text") or "")
            self.state["info"]["availability_text"] += " " + user_text.strip()

        responses.append(self.ask_next())
        return responses

    def finalize_schedule(self, when_text: str) -> Tuple[Optional[bytes], Optional[str]]:
        """
        Minimal parsing: if we can’t parse, schedule for +2 days at 10:00 local.
        """
        # Naive fallback time
        dt = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0) + timedelta(days=2)
        # Very light parse for e.g., "Sept 3 3pm", "3 pm tomorrow"
        m_time = re.search(r"(\d{1,2})\s*(:\s*\d{2})?\s*(am|pm)", when_text, re.I)
        if m_time:
            h = int(m_time.group(1)) % 12
            if m_time.group(3).lower() == "pm": h += 12
            dt = dt.replace(hour=h)
        m_day = re.search(r"(tomorrow|today|day after tomorrow)", when_text, re.I)
        if m_day:
            word = m_day.group(1).lower()
            delta = 0 if word == "today" else (1 if word == "tomorrow" else 2)
            dt = datetime.now().replace(hour=dt.hour, minute=0, second=0, microsecond=0) + timedelta(days=delta)
        # Build ICS
        info = self.state["info"]
        title = "Initial Screening Interview"
        desc = f"Candidate phone: {info.get('phone') or '-'} | email: {info.get('email') or '-'}"
        ics = make_ics(title, desc, dt, duration_min=30, tz="UTC")
        self.state["scheduled"] = {"dt": dt, "ics_bytes": ics}
        human = dt.strftime("%a, %d %b %Y %I:%M %p")
        return ics, human
