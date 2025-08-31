# Code to Hire (Boilerplate)

A minimal, demo-ready MVP for **resume ranking**, **job description bias checking**, and a **scripted screening chat** — built with **Streamlit** + **scikit-learn**.

## Features
- **Bias Check:** Highlights exclusive language in JDs and proposes neutral alternatives.
- **Resume Ranking:** Hybrid scoring (TF‑IDF similarity + skill keyword weights + years + GitHub bonus).
- **Screening Chat:** 5 fixed questions, keyword-based scoring (0–10).

## Quick Start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the browser link that Streamlit prints (usually http://localhost:8501).

## Structure
```
code-to-hire/
├─ app.py
├─ scoring.py
├─ bias.py
├─ screening.py
├─ data/
│  ├─ skills.yml
│  ├─ bias.yml
│  └─ screening.yml
├─ samples/
│  ├─ jd.txt
│  ├─ resume_1.txt
│  ├─ resume_2.txt
│  └─ resume_3.txt
└─ requirements.txt
```

## Notes
- All logic is **local** (no external APIs) for fast, reliable demos.
- Add/adjust skills, bias terms, and screening questions in the YAML files under `data/`.
- Use the provided `samples/` to click‑through the demo fast.
