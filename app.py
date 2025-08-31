import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import html
import io
from typing import Dict, Any, List, Tuple
import streamlit as st

# Bias checker pieces
from light_ai_bias import generate_candidates, CATEGORY_COLORS
from distilbert_model import DistilBertBiasValidator

# Resume ranking (classic TF-IDF)
from resume_ranker import rank_resumes_to_jd
from screening_bot import ScreeningBot
import os
from chat_adapter import OpenAIAdapter, AnthropicAdapter
from screening_bot import detect_profanity, make_ics  # reuse your helpers
from jd_profiler import build_jd_profile, jd_top_skills  # you already have these


USE="openai"  # or "anthropic"
if USE=="openai":
    chat = OpenAIAdapter(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
else:
    chat = AnthropicAdapter(model="claude-3-5-sonnet-20240620", api_key=os.getenv("ANTHROPIC_API_KEY"))

# Intelligent JD-driven ranking (skills/exp/GitHub + TF-IDF similarity)
_intelligent_ok = True
try:
    from jd_profiler import build_jd_profile
    from resume_parser import parse_resume
    from ranker_jd_alignment import score_resume_against_jd, ScoreBreakdown
except Exception as _e:
    _intelligent_ok = False
    _import_err = str(_e)

# ------------------ Streamlit config ------------------
st.set_page_config(page_title="ctrl_alt_hire — Dashboard", page_icon="🧭", layout="wide")
st.title("🧭 ctrl_alt_hire — Dashboard")

# ------------------ Sidebar (global) ------------------
with st.sidebar:
    st.header("Navigation")
    feature = st.radio(
        "Choose a feature",
        ["Bias Checker", "Resume Ranking",  "Screening Chatbot"],
        index=0
    )

    st.divider()
    st.subheader("Model settings (Bias Checker)")
    model_path = st.text_input("Fine-tuned DistilBERT path", "bias-distilbert/best", key="model_path")
    threshold = st.slider("Decision threshold", 0.30, 0.95, 0.70, 0.01, key="threshold")

    col_cache_a, col_cache_b = st.columns(2)
    with col_cache_a:
        if st.button("Reload model"):
            st.cache_resource.clear()

    st.caption("Tip: Raise threshold (e.g., 0.75–0.85) for higher precision.")

SUGGESTIONS = {
    "gender": "Use neutral phrasing (e.g., “their responsibilities”).",
    "age": "Avoid age cues; describe skills/experience instead.",
    "disability": "Avoid ableist language; focus on essential job functions.",
    "nationality_language": "Avoid 'native speaker'; specify proficiency (e.g., C1).",
    "hype": "Prefer concrete skills over hype terms."
}

@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return DistilBertBiasValidator(path)

def highlight(sentence: str, spans: List[Dict[str, Any]], color: str = "#ffec99") -> str:
    s = sentence
    spans = sorted(spans, key=lambda x: x["start"], reverse=True)
    for sp in spans:
        a, b = sp["start"], sp["end"]
        frag = html.escape(s[a:b])
        s = s[:a] + f'<mark style="background:{color}; padding:0 2px; border-radius:3px;">{frag}</mark>' + s[b:]
    return s

# Cache the validator across features
validator = load_model(model_path)

# ------------------ KPI helpers ------------------
def kpi_row(cols: List[st.delta_generator.DeltaGenerator], values: List[str], labels: List[str]):
    for c, v, l in zip(cols, values, labels):
        c.metric(label=l, value=v)

# =========================
# Feature A: Bias Checker
# =========================
def render_bias_checker():
    st.subheader("🧐 Bias Checker (TF-IDF + RapidFuzz + DistilBERT)")

    tab_text, tab_file = st.tabs(["Paste Text", "Upload .txt"])
    last_findings = []

    with tab_text:
        text = st.text_area("Paste Job Description", height=240, placeholder="Paste JD…")
        if st.button("Analyze (Text)"):
            cands = generate_candidates(text)
            sentences = [c["sentence"] for c in cands]
            probs = validator.proba(sentences) if sentences else []
            findings = []
            for c, p in zip(cands, probs):
                if p >= threshold:
                    findings.append({**c, "prob_biased": round(p, 3)})
            findings.sort(key=lambda x: x["prob_biased"], reverse=True)

            # KPIs
            cols = st.columns(4)
            total = len(sentences)
            kept = len(findings)
            kpi_row(cols,
                    [str(total), str(kept), f"{threshold:.2f}", "Hybrid"],
                    ["Sentences", "Flagged", "Threshold", "Mode"])
            st.divider()

            if not findings:
                st.success("✅ No likely biased sentences above threshold.")
            else:
                last_findings.extend(findings)
                for f in findings:
                    cats = ", ".join(f["categories"])
                    color = CATEGORY_COLORS.get(f["categories"][0], "#ffec99") if f["categories"] else "#ffec99"
                    st.markdown(f"**Prob:** {f['prob_biased']} &nbsp;&nbsp; **Categories:** {cats}")
                    st.markdown(highlight(f["sentence"], f["rule_spans"], color=color), unsafe_allow_html=True)
                    tips = [SUGGESTIONS.get(c) for c in f["categories"] if SUGGESTIONS.get(c)]
                    if tips:
                        st.caption("Suggestions: " + "  •  ".join(tips))
                    st.divider()

    with tab_file:
        file = st.file_uploader("Upload a plain .txt file", type=["txt"], key="bias_file")
        if file and st.button("Analyze (File)"):
            content = file.read().decode("utf-8", errors="ignore")
            cands = generate_candidates(content)
            sentences = [c["sentence"] for c in cands]
            probs = validator.proba(sentences) if sentences else []
            findings = [{**c, "prob_biased": round(p, 3)} for c, p in zip(cands, probs) if p >= threshold]
            findings.sort(key=lambda x: x["prob_biased"], reverse=True)

            # KPIs
            cols = st.columns(4)
            total = len(sentences)
            kept = len(findings)
            kpi_row(cols,
                    [str(total), str(kept), f"{threshold:.2f}", "Hybrid"],
                    ["Sentences", "Flagged", "Threshold", "Mode"])
            st.divider()

            if not findings:
                st.success("✅ No likely biased sentences above threshold.")
            else:
                last_findings.extend(findings)
                for f in findings:
                    cats = ", ".join(f["categories"])
                    color = CATEGORY_COLORS.get(f["categories"][0], "#ffec99") if f["categories"] else "#ffec99"
                    st.markdown(f"**Prob:** {f['prob_biased']} &nbsp;&nbsp; **Categories:** {cats}")
                    st.markdown(highlight(f["sentence"], f["rule_spans"], color=color), unsafe_allow_html=True)
                    tips = [SUGGESTIONS.get(c) for c in f["categories"] if SUGGESTIONS.get(c)]
                    if tips:
                        st.caption("Suggestions: " + "  •  ".join(tips))
                    st.divider()

# =========================
# Feature B: Resume Ranking
# =========================
def render_resume_ranking():
    st.subheader("🎯 Resume Ranking")

    jd_text = st.text_area("Paste the Job Description (JD)", height=220, placeholder="Paste the JD…")
    files = st.file_uploader("Upload multiple resumes (.txt)", type=["txt"], accept_multiple_files=True)

    st.markdown("**Ranking method**")
    method = st.radio(
        label="Choose ranking approach",
        options=["Intelligent (Skills+Experience+GitHub+Text)", "Simple TF-IDF Only"],
        index=0,
        horizontal=True
    )

    with st.expander("Scoring weights (Intelligent)"):
        col1, col2, col3, col4 = st.columns(4)
        w_sk = col1.slider("Skills", 0.0, 1.0, 0.50, 0.05)
        w_exp = col2.slider("Experience", 0.0, 1.0, 0.20, 0.05)
        w_txt = col3.slider("Text Similarity", 0.0, 1.0, 0.20, 0.05)
        w_gh  = col4.slider("GitHub", 0.0, 1.0, 0.10, 0.05)
        ws = [w_sk, w_exp, w_txt, w_gh]
        s = sum(ws) or 1.0
        weights = tuple(w/s for w in ws)

    limit = st.number_input("Top N to display", min_value=1, max_value=100, value=20, step=1)

    if st.button("Build System & Rank") and jd_text.strip() and files:
        resumes: List[Tuple[str, str]] = []
        for f in files:
            try:
                text = f.read().decode("utf-8", errors="ignore")
            except Exception:
                text = ""
            resumes.append((f.name, text))

        if method.startswith("Intelligent"):
            if not _intelligent_ok:
                st.error(
                    "Intelligent modules not found. Ensure `jd_profiler.py`, "
                    "`resume_parser.py`, and `ranker_jd_alignment.py` exist.\n\n"
                    f"Import error: `{_import_err}`"
                )
                return

            prof = build_jd_profile(jd_text)
            if not prof.get("skills"):
                st.warning("No recognizable skills found in the JD (check config/skills.yml). Showing TF-IDF results instead.")
                method = "Simple TF-IDF Only"
            else:
                st.success("Detected JD skills: " + ", ".join(sorted(prof["skills"].keys())))

            if method.startswith("Intelligent"):
                rows = []
                scored = []
                for name, text in resumes:
                    parsed = parse_resume(text)
                    sb = score_resume_against_jd(jd_text, prof, text, parsed, weights=weights)
                    sb.name = name
                    scored.append(sb)
                    rows.append({
                        "name": name,
                        "total": sb.total,
                        "skills_score": sb.skills_score,
                        "exp_score": sb.exp_score,
                        "text_sim": sb.text_sim,
                        "github_score": sb.gh_score,
                        "covered_skills": ", ".join(sb.covered),
                        "missing_skills": ", ".join(sb.missing),
                    })

                scored.sort(key=lambda r: r.total, reverse=True)

                # KPIs
                cols = st.columns(4)
                kpi_row(cols,
                        [str(len(resumes)), f"{scored[0].total:.3f}" if scored else "—",
                         ", ".join(sorted(prof['skills'].keys()))[:22] + ("…" if len(prof['skills']) > 3 else ""),
                         "Intelligent"],
                        ["Resumes", "Top score", "JD skills", "Mode"])
                st.divider()

                st.markdown("### Results (sorted by points, descending)")
                for i, r in enumerate(scored[:limit], start=1):
                    st.markdown(
                        f"**{i}. {r.name}** — **Points:** `{r.total:.3f}` "
                        f"(Skills {r.skills_score:.2f} · Exp {r.exp_score:.2f} · Text {r.text_sim:.2f} · GitHub {r.gh_score:.2f})"
                    )
                    st.caption(f"Covered: {', '.join(r.covered) or '—'} | Missing: {', '.join(r.missing) or '—'}")
                    with st.expander("Preview"):
                        st.write(r.preview)
                    st.divider()

                if rows:
                    buf = io.StringIO()
                    import csv
                    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)
                    st.download_button("Download CSV", data=buf.getvalue(), file_name="jd_ranking.csv", mime="text/csv")

        if method.startswith("Simple"):
            ranked = rank_resumes_to_jd(jd_text, resumes, top_k_terms=12)
            if not ranked:
                st.info("No resumes to rank.")
                return

            # KPIs
            cols = st.columns(4)
            kpi_row(cols,
                    [str(len(resumes)), f"{ranked[0].score:.3f}" if ranked else "—", "—", "TF-IDF"],
                    ["Resumes", "Top similarity", "JD skills", "Mode"])
            st.divider()

            st.markdown("### Results (Simple TF-IDF ranking)")
            for i, r in enumerate(ranked[:limit], start=1):
                st.markdown(f"**{i}. {r.name}** — similarity score: `{r.score:.3f}`")
                if getattr(r, "overlap_terms", None):
                    st.caption("Overlap terms: " + ", ".join(r.overlap_terms))
                with st.expander("Preview"):
                    st.write(r.preview)
                st.divider()

# =========================
# Feature C: Screening Chatbot
# =========================
def render_screening_chatbot():
    st.subheader("💬 Automated Screening Chatbot")

    # JD context (optional for smarter prompts)
    jd_text = st.text_area("Paste the Job Description (optional, improves questions)", height=180, placeholder="Paste JD here…")
    jd_profile = None
    if _intelligent_ok and jd_text.strip():
        try:
            jd_profile = build_jd_profile(jd_text)
            if jd_profile.get("skills"):
                st.caption("JD detected skills: " + ", ".join(sorted(jd_profile["skills"].keys())))
        except Exception:
            jd_profile = None

    # Session setup
    if "bot" not in st.session_state or st.button("Reset conversation"):
        st.session_state.bot = ScreeningBot(jd_profile=jd_profile)
        st.session_state.messages = []
        # greet once
        greeting = st.session_state.bot.greet()
        st.session_state.messages.append(("bot", greeting))

    # Render chat
    for role, msg in st.session_state.messages:
        with st.chat_message(role):
            st.markdown(msg)

    user_input = st.chat_input("Type your message… (e.g., 'Hi', 'I have 3 years with AWS', 'Tomorrow 3pm works')")
    if user_input:
        # show user message
        st.session_state.messages.append(("user", user_input))

        # pass to bot
        replies = st.session_state.bot.handle(user_input)
        for r in replies:
            st.session_state.messages.append(("bot", r))

        # light scheduling: if the user suggests a time explicitly, build ICS
        if any(x in user_input.lower() for x in ["am","pm","tomorrow","today","schedule","call","meet","appointment"]):
            ics_bytes, human = st.session_state.bot.finalize_schedule(user_input)
            if ics_bytes:
                st.session_state.messages.append(("bot", f"📅 I penciled you in for **{human}** (30 min). "
                                                         "Download the calendar invite below or adjust by sending another time."))

        # st.experimental_rerun()

    # ICS download if scheduled
    sched = st.session_state.bot.state.get("scheduled")
    if sched and sched.get("ics_bytes"):
        st.download_button(
            "Download calendar invite (.ics)",
            data=sched["ics_bytes"],
            file_name="screening_invite.ics",
            mime="text/calendar"
        )

# ------------------ Render selected feature ------------------
if feature == "Bias Checker":
    render_bias_checker()
elif feature == "Resume Ranking":
    render_resume_ranking()
elif feature == "Screening Chatbot":
    render_screening_chatbot()      
