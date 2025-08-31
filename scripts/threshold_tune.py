import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import precision_recall_fscore_support

MODEL_PATH = "bias-distilbert/best"
VALID_CSV = "data/valid.csv"

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).eval()

ds = load_dataset("csv", data_files={"validation": VALID_CSV})["validation"]

def probs(texts):
    enc = tok(texts, truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = mdl(**enc).logits
    return torch.softmax(logits, dim=-1)[:,1].numpy()

y = np.array([int(r["label"]) for r in ds])
p = probs([r["text"] for r in ds])

best = (0.5, 0,0,0)  # th, P, R, F1
for th in np.linspace(0.30, 0.90, 31):
    yhat = (p >= th).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    if f1 > best[3]:
        best = (th, pr, rc, f1)

print(f"Recommended threshold={best[0]:.2f}  precision={best[1]:.2f}  recall={best[2]:.2f}  f1={best[3]:.2f}")
