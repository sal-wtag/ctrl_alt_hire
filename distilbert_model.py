import os
# prevent MPS/parallel tokenizer issues
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from typing import List, Tuple, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class DistilBertBiasValidator:
    def __init__(self, model_path: str, device: Optional[str] = None):
        # Use the *slow* tokenizer to avoid Rust thread issues on macOS
        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)

        self.mdl = AutoModelForSequenceClassification.from_pretrained(model_path)
        # hard-force CPU to dodge MPS segfaults
        self.device = "cpu"
        torch.set_num_threads(1)
        self.mdl.to(self.device)
        self.mdl.eval()

    @torch.no_grad()
    def proba(self, sentences: List[str]) -> List[float]:
        if not sentences:
            return []
        enc = self.tok(sentences, truncation=True, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.mdl(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy().tolist()
        return probs

    def is_biased(self, sentence: str, threshold: float = 0.65) -> Tuple[bool, float]:
        p = self.proba([sentence])[0]
        return (p >= threshold, p)
