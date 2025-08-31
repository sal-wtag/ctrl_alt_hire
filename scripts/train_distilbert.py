from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer)
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np, os

MODEL = "distilbert-base-uncased"
DATA_DIR = "data"
OUT_DIR = "bias-distilbert"

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}

def main():
    ds = load_dataset("csv", data_files={"train": f"{DATA_DIR}/train.csv", "validation": f"{DATA_DIR}/valid.csv"})
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = ds.map(lambda b: tok(b["text"], truncation=True), batched=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
    coll = DataCollatorWithPadding(tokenizer=tok)

    args = TrainingArguments(
        output_dir=OUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=50
    )

    trainer = Trainer(
        model=mdl, args=args,
        train_dataset=ds["train"], eval_dataset=ds["validation"],
        tokenizer=tok, data_collator=coll, compute_metrics=compute_metrics
    )
    trainer.train()

    best_path = os.path.join(OUT_DIR, "best")
    os.makedirs(best_path, exist_ok=True)
    trainer.save_model(best_path)
    tok.save_pretrained(best_path)
    print(f"Saved fine-tuned model to {best_path}")

if __name__ == "__main__":
    main()
