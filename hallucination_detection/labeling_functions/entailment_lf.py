"""
NLI-based labeling function using a DeBERTa cross-encoder.
Flags an answer as hallucinated when the retrieved context contradicts it.
"""

import logging
from typing import List, Tuple

import torch

logger = logging.getLogger(__name__)

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed – EntailmentLF unavailable.")


class EntailmentLF:
    """NLI labeling function.

    HALLUCINATED = 1, FAITHFUL = 0, ABSTAIN = -1  (Snorkel-compatible)
    """

    HALLUCINATED: int = 1
    FAITHFUL: int = 0
    ABSTAIN: int = -1

    _LABEL_ORDER: dict = {}

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
        threshold: float = 0.5,
    ):
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Install transformers: pip install transformers")

        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading NLI model '%s' on %s …", model_name, self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # Model config tells us which output index maps to which label
        id2label = self.model.config.id2label
        self._label_to_idx = {v.lower(): k for k, v in id2label.items()}
        logger.info("NLI label mapping: %s", self._label_to_idx)

    def label(self, context: str, answer: str) -> int:
        """Label a single (context, answer) pair."""
        try:
            scores = self._run_nli(context, answer)
            contradiction_idx = self._label_to_idx.get("contradiction", 0)
            entailment_idx = self._label_to_idx.get("entailment", 2)

            if scores[contradiction_idx] > self.threshold:
                return self.HALLUCINATED
            if scores[entailment_idx] > self.threshold:
                return self.FAITHFUL
            return self.ABSTAIN
        except Exception as exc:
            logger.warning("EntailmentLF.label failed: %s", exc)
            return self.ABSTAIN

    def label_with_scores(self, context: str, answer: str) -> Tuple[int, float]:
        """Label and also return the winning confidence score."""
        try:
            scores = self._run_nli(context, answer)
            contradiction_idx = self._label_to_idx.get("contradiction", 0)
            entailment_idx = self._label_to_idx.get("entailment", 2)

            c_score = scores[contradiction_idx]
            e_score = scores[entailment_idx]

            if c_score > self.threshold:
                return self.HALLUCINATED, float(c_score)
            if e_score > self.threshold:
                return self.FAITHFUL, float(e_score)
            return self.ABSTAIN, float(max(scores))
        except Exception as exc:
            logger.warning("EntailmentLF.label_with_scores failed: %s", exc)
            return self.ABSTAIN, 0.0

    def label_batch(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 32,
    ) -> List[int]:
        """Batch-label (context, answer) pairs."""
        labels: List[int] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            try:
                batch_labels = self._run_nli_batch(batch)
                labels.extend(batch_labels)
            except Exception as exc:
                logger.warning("Batch %d failed: %s — falling back to per-item", i, exc)
                for ctx, ans in batch:
                    labels.append(self.label(ctx, ans))
        return labels

    @torch.no_grad()
    def _run_nli(self, premise: str, hypothesis: str) -> List[float]:
        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        return probs

    @torch.no_grad()
    def _run_nli_batch(self, pairs: List[Tuple[str, str]]) -> List[int]:
        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]

        inputs = self.tokenizer(
            premises,
            hypotheses,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu()

        contradiction_idx = self._label_to_idx.get("contradiction", 0)
        entailment_idx = self._label_to_idx.get("entailment", 2)

        batch_labels: List[int] = []
        for row in probs:
            c_score = row[contradiction_idx].item()
            e_score = row[entailment_idx].item()
            if c_score > self.threshold:
                batch_labels.append(self.HALLUCINATED)
            elif e_score > self.threshold:
                batch_labels.append(self.FAITHFUL)
            else:
                batch_labels.append(self.ABSTAIN)
        return batch_labels


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    lf = EntailmentLF()

    ctx = "The contract was signed between Acme Corp and Beta Ltd on January 1, 2023."
    faithful_ans = "Acme Corp and Beta Ltd signed the contract on January 1, 2023."
    hallucinated_ans = "The contract was signed between Acme Corp and Gamma Inc on March 5, 2024."

    print("Faithful answer label:", lf.label(ctx, faithful_ans))
    print("Hallucinated answer label:", lf.label(ctx, hallucinated_ans))

    labels = lf.label_batch([(ctx, faithful_ans), (ctx, hallucinated_ans)])
    print("Batch labels:", labels)
