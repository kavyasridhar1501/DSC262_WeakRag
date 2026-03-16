"""
Reflection token labeling function inspired by Self-RAG.

Simulates Self-RAG's [ISREL]/[ISSUP]/[ISUSE] signals using heuristics:
  1. Named entity overlap   → context relevance
  2. Numeric consistency    → factual grounding
  3. Hedging language       → unsupported generation

Also detects ContractNLI-style misattribution where text is technically
present in the context but assigned to the wrong party or clause.

Reference: Asai et al. 2023, arXiv 2310.11511
"""

import logging
import os
import re
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    import spacy  # type: ignore
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False
    logger.warning("spaCy not installed – ReflectionTokenLF will use regex fallback.")


def _load_spacy():
    if not _SPACY_AVAILABLE:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        logger.info("Downloading en_core_web_sm …")
        os.system("python -m spacy download en_core_web_sm")
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("Could not load en_core_web_sm; using regex fallback.")
            return None


class ReflectionTokenLF:
    """Heuristic labeling function simulating Self-RAG reflection tokens.

    Grounding score = 0.5 * entity_overlap + 0.3 * numeric_consistency
                      - 0.2 * hedging_score  (- 0.2 penalty for misattribution)

    HALLUCINATED = 1 (grounding < 0.3)
    FAITHFUL     = 0 (grounding > 0.7)
    ABSTAIN      = -1 (otherwise)
    """

    HALLUCINATED: int = 1
    FAITHFUL: int = 0
    ABSTAIN: int = -1

    HEDGING_PHRASES: List[str] = [
        "i think", "i believe", "possibly", "i'm not sure", "might be",
        "could be", "based on my knowledge", "i assume", "probably",
        "it seems", "i recall", "to my knowledge", "not certain",
        "i'm unsure", "i am not sure",
    ]

    _PARTY_ROLES = re.compile(
        r"\b(licensor|licensee|buyer|seller|vendor|client|customer|"
        r"employer|employee|contractor|subcontractor|provider|recipient|"
        r"disclosing party|receiving party|party a|party b)\b",
        re.IGNORECASE,
    )

    def __init__(self):
        self.nlp = _load_spacy()

    def _extract_entities_spacy(self, text: str) -> set:
        if self.nlp is None:
            return set()
        try:
            doc = self.nlp(text[:1000])
            return {ent.text.lower().strip() for ent in doc.ents if ent.text.strip()}
        except Exception as exc:
            logger.debug("spaCy NER failed: %s", exc)
            return set()

    def _extract_entities_regex(self, text: str) -> set:
        """Naive fallback: capitalize multi-word phrases as entity proxies."""
        matches = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text)
        return {m.lower() for m in matches}

    def _entity_overlap_score(self, context: str, answer: str) -> float:
        """Fraction of answer entities that also appear in the context."""
        if self.nlp:
            ctx_ents = self._extract_entities_spacy(context)
            ans_ents = self._extract_entities_spacy(answer)
        else:
            ctx_ents = self._extract_entities_regex(context)
            ans_ents = self._extract_entities_regex(answer)

        if not ans_ents:
            return 0.5  # neutral when the answer has no named entities

        overlap = ans_ents & ctx_ents
        return len(overlap) / max(len(ans_ents), 1)

    def _numeric_consistency_score(self, context: str, answer: str) -> float:
        """Fraction of answer numbers (integers, decimals, %) that appear in the context."""
        number_pattern = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
        ctx_nums = set(number_pattern.findall(context))
        ans_nums = set(number_pattern.findall(answer))

        if not ans_nums:
            return 0.5

        overlap = ans_nums & ctx_nums
        return len(overlap) / max(len(ans_nums), 1)

    def _hedging_score(self, answer: str) -> float:
        """Returns min(count / 2, 1.0); 2+ hedges → score 1.0."""
        answer_lower = answer.lower()
        count = sum(1 for phrase in self.HEDGING_PHRASES if phrase in answer_lower)
        return min(count / 2.0, 1.0)

    def _misattribution_score(self, context: str, answer: str) -> float:
        """Detect ContractNLI-style party misattribution.

        Returns 1.0 if the answer mentions party roles not present in the context.
        """
        ctx_parties = set(m.lower() for m in self._PARTY_ROLES.findall(context))
        ans_parties = set(m.lower() for m in self._PARTY_ROLES.findall(answer))

        if not ans_parties:
            return 0.0

        unsupported = ans_parties - ctx_parties
        if unsupported:
            logger.debug("Possible misattribution — answer parties not in context: %s", unsupported)
            return 1.0
        return 0.0

    def label(self, context: str, answer: str) -> dict:
        """Label a single (context, answer) pair with interpretable sub-scores."""
        try:
            entity_score = self._entity_overlap_score(context, answer)
            numeric_score = self._numeric_consistency_score(context, answer)
            hedging_score = self._hedging_score(answer)
            misattribution = self._misattribution_score(context, answer) > 0.5

            grounding_score = (
                0.5 * entity_score
                + 0.3 * numeric_score
                - 0.2 * hedging_score
            )
            if misattribution:
                grounding_score -= 0.2
            grounding_score = max(0.0, min(1.0, grounding_score))

            if grounding_score > 0.7:
                int_label = self.FAITHFUL
            elif grounding_score < 0.3:
                int_label = self.HALLUCINATED
            else:
                int_label = self.ABSTAIN

            return {
                "label": int_label,
                "grounding_score": round(grounding_score, 4),
                "entity_overlap": round(entity_score, 4),
                "numeric_consistency": round(numeric_score, 4),
                "hedging_detected": hedging_score > 0,
                "misattribution": misattribution,
            }
        except Exception as exc:
            logger.warning("ReflectionTokenLF.label failed: %s", exc)
            return {
                "label": self.ABSTAIN,
                "grounding_score": 0.5,
                "entity_overlap": 0.5,
                "numeric_consistency": 0.5,
                "hedging_detected": False,
                "misattribution": False,
            }

    def label_batch(self, examples: List[dict]) -> List[dict]:
        """Batch-label examples. Each dict needs 'context' and 'answer' keys."""
        return [
            self.label(ex.get("context", ""), ex.get("answer", ""))
            for ex in examples
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    lf = ReflectionTokenLF()

    faithful_ex = {
        "context": (
            "This Agreement is entered into between Acme Corp (Licensor) and "
            "Beta Ltd (Licensee).  Payment of $5,000 is due within 30 days."
        ),
        "answer": "Acme Corp is the Licensor and Beta Ltd is the Licensee.  Payment of $5,000 is due within 30 days.",
    }
    hallu_ex = {
        "context": (
            "This Agreement is entered into between Acme Corp (Licensor) and "
            "Beta Ltd (Licensee).  Payment of $5,000 is due within 30 days."
        ),
        "answer": "I believe the Licensee is Acme Corp, and payment might be around $10,000.",
    }
    misattr_ex = {
        "context": (
            "The Disclosing Party shall provide confidential information to "
            "the Receiving Party within 14 days of signing."
        ),
        "answer": "The Receiving Party shall provide confidential information to the Disclosing Party.",
    }

    for name, ex in [("Faithful", faithful_ex), ("Hallucinated", hallu_ex), ("Misattribution", misattr_ex)]:
        result = lf.label(ex["context"], ex["answer"])
        print(f"\n{name}:")
        for k, v in result.items():
            print(f"  {k}: {v}")
