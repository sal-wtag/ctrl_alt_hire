# Create train.csv / valid.csv by using your rule engine to weakly label sentences.
# Put raw JDs as .txt files under data/corpus/*.txt before running.

import csv, glob, os, sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nltk.tokenize import sent_tokenize
from light_ai_bias import generate_candidates

DATA_DIR = "data"
CORPUS_GLOB = os.path.join(DATA_DIR, "corpus", "*.txt")
OUT_TRAIN = os.path.join(DATA_DIR, "train.csv")
OUT_VALID = os.path.join(DATA_DIR, "valid.csv")
VALID_RATIO = 0.1

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rows = []
    for path in glob.glob(CORPUS_GLOB):
        text = open(path, "r", encoding="utf-8", errors="ignore").read()
        sents = [s.strip() for s in sent_tokenize(text)]
        cands = generate_candidates(text)
        flagged = {c["sentence"] for c in cands}
        for s in sents:
            label = 1 if s in flagged else 0
            rows.append([s, label])

    n_valid = max(1, int(len(rows) * VALID_RATIO))
    with open(OUT_VALID, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text","label"]); w.writerows(rows[:n_valid])
    with open(OUT_TRAIN, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text","label"]); w.writerows(rows[n_valid:])
    print(f"Wrote {OUT_TRAIN} / {OUT_VALID} (rows={len(rows)}, valid={n_valid})")

if __name__ == "__main__":
    main()
