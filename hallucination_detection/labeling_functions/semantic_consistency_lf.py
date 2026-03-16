"""
Semantic consistency labeling function.

Replaces LegalInsight's length-variance approach with pairwise cosine
similarity of sentence embeddings across answer variants.
Same 85/70 threshold structure as LegalInsight for direct comparability.
"""

import logging
from itertools import combinations
from typing import Callable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

LEGALINSIGHT_BASELINE: float = 0.7465

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    logger.warning("sentence-transformers not installed – SemanticConsistencyLF unavailable.")


class SemanticConsistencyLF:
    """Semantic consistency checker based on sentence embedding similarity.

    HALLUCINATED = 1, FAITHFUL = 0, ABSTAIN = -1  (Snorkel-compatible)
    """

    HALLUCINATED: int = 1
    FAITHFUL: int = 0
    ABSTAIN: int = -1

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        n_generations: int = 3,
        threshold_faithful: float = 0.85,
        threshold_hallucinated: float = 0.70,
    ):
        if not _ST_AVAILABLE:
            raise RuntimeError("Install sentence-transformers: pip install sentence-transformers")

        self.model_name = model_name
        self.n_generations = n_generations
        self.threshold_faithful = threshold_faithful
        self.threshold_hallucinated = threshold_hallucinated

        logger.info("Loading sentence transformer: %s", model_name)
        self.encoder = SentenceTransformer(model_name)

    def _generate_paraphrases(self, question: str) -> List[str]:
        """Generate template-based question paraphrases (no LLM needed)."""
        q = question.strip().rstrip("?")
        return [
            question,
            f"Based on the document, {q}?",
            f"According to the provided text, {q}?",
            f"From the given context, {q}?",
        ]

    def _compute_consistency_score(self, answers: List[str]) -> float:
        """Mean pairwise cosine similarity across answer variants."""
        if len(answers) < 2:
            return 1.0

        valid = [a for a in answers if a and a.strip()]
        if len(valid) < 2:
            return 1.0

        embeddings = self.encoder.encode(valid, convert_to_numpy=True, normalize_embeddings=True)

        # Unit vectors: dot product = cosine similarity
        sim_values = []
        for i, j in combinations(range(len(embeddings)), 2):
            sim_values.append(float(np.dot(embeddings[i], embeddings[j])))

        return float(np.mean(sim_values)) if sim_values else 1.0

    def label(
        self,
        question: str,
        context: str,
        answer: str,
        llm_callable: Optional[Callable[[str, str], str]] = None,
    ) -> Tuple[int, float]:
        """Label a single example. Returns (label, consistency_score)."""
        try:
            if llm_callable is not None:
                variants = self._generate_with_llm(question, context, answer, llm_callable)
            else:
                variants = self._generate_proxy_answers(question, context, answer)

            score = self._compute_consistency_score(variants)

            if score >= self.threshold_faithful:
                label = self.FAITHFUL
            elif score < self.threshold_hallucinated:
                label = self.HALLUCINATED
            else:
                label = self.ABSTAIN

            logger.debug(
                "Consistency score: %.4f (LegalInsight baseline: %.4f) → label=%d",
                score, LEGALINSIGHT_BASELINE, label,
            )
            return label, score

        except Exception as exc:
            logger.warning("SemanticConsistencyLF.label failed: %s", exc)
            return self.ABSTAIN, 0.0

    def label_batch(self, examples: List[dict]) -> List[Tuple[int, float]]:
        """Batch-label examples with a single encoder pass."""
        # Build proxy groups first, then encode everything in one shot
        all_groups: List[List[str]] = []
        for ex in examples:
            try:
                proxies = self._generate_proxy_answers(
                    ex.get("question", ""),
                    ex.get("context", ""),
                    ex.get("answer", ""),
                )
                all_groups.append(proxies)
            except Exception:
                all_groups.append([ex.get("answer", "")])

        flat_texts = [text for group in all_groups for text in group]
        try:
            flat_embeddings = self.encoder.encode(
                flat_texts, convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=len(flat_texts) > 50,
            )
        except Exception as exc:
            logger.warning("Batch encode failed, falling back to per-item: %s", exc)
            flat_embeddings = None

        results: List[Tuple[int, float]] = []
        offset = 0
        for group in all_groups:
            n = len(group)
            try:
                if flat_embeddings is not None:
                    embeddings = flat_embeddings[offset: offset + n]
                    sim_values = []
                    for i, j in combinations(range(len(embeddings)), 2):
                        sim_values.append(float(np.dot(embeddings[i], embeddings[j])))
                    score = float(np.mean(sim_values)) if sim_values else 1.0
                else:
                    score = self._compute_consistency_score(group)

                if score >= self.threshold_faithful:
                    lbl = self.FAITHFUL
                elif score < self.threshold_hallucinated:
                    lbl = self.HALLUCINATED
                else:
                    lbl = self.ABSTAIN
                results.append((lbl, score))
            except Exception as exc:
                logger.warning("Batch item scoring failed: %s", exc)
                results.append((self.ABSTAIN, 0.0))
            offset += n

        return results

    def _generate_proxy_answers(
        self, question: str, context: str, answer: str
    ) -> List[str]:
        """Create proxy answer variants without an LLM.

        Measures answer-context alignment: split context into sentences and
        compare the given answer against them.  Faithful answers stay close
        to the supporting context; hallucinated ones drift away.
        """
        proxies = [answer]

        context_sents = [
            s.strip()
            for s in context.replace("\n", " ").split(".")
            if len(s.strip()) > 10
        ]
        for sent in context_sents[: self.n_generations - 1]:
            proxies.append(sent)

        if len(proxies) < 2:
            short = answer[:300].strip()
            paraphrases = self._generate_paraphrases(question)
            if len(paraphrases) > 1:
                proxies.append(f"{paraphrases[1]} {short}")

        return proxies[: self.n_generations]

    def _generate_with_llm(
        self,
        question: str,
        context: str,
        answer: str,
        llm_callable: Callable[[str, str], str],
    ) -> List[str]:
        """Generate LLM responses to paraphrased questions."""
        paraphrases = self._generate_paraphrases(question)
        variants = [answer]

        for pq in paraphrases[1 : self.n_generations]:
            try:
                response = llm_callable(pq, context)
                if response and response.strip():
                    variants.append(response.strip())
            except Exception as exc:
                logger.debug("LLM call failed for paraphrase '%s': %s", pq, exc)

        return variants if len(variants) >= 2 else variants + [answer]

    def report_vs_baseline(self, scores: List[float]) -> dict:
        """Compare mean consistency score against the LegalInsight baseline (74.65%)."""
        if not scores:
            return {}
        mean_score = float(np.mean(scores))
        improvement = mean_score - LEGALINSIGHT_BASELINE
        report = {
            "n_examples": len(scores),
            "mean_consistency": mean_score,
            "legalinsight_baseline": LEGALINSIGHT_BASELINE,
            "improvement_over_baseline": improvement,
            "above_faithful_threshold": sum(s >= self.threshold_faithful for s in scores),
            "below_hallucinated_threshold": sum(s < self.threshold_hallucinated for s in scores),
        }
        logger.info(
            "Consistency: %.4f | Baseline: %.4f | Δ: %+.4f",
            mean_score, LEGALINSIGHT_BASELINE, improvement,
        )
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    lf = SemanticConsistencyLF()

    examples = [
        {
            "question": "Who are the parties to the contract?",
            "context": "This Agreement is entered into between Acme Corp and Beta Ltd.",
            "answer": "The parties are Acme Corp and Beta Ltd.",
        },
        {
            "question": "Who are the parties to the contract?",
            "context": "This Agreement is entered into between Acme Corp and Beta Ltd.",
            "answer": "I believe the agreement might involve Gamma Inc and Delta Corp, but I'm not certain.",
        },
    ]

    results = lf.label_batch(examples)
    for ex, (lbl, score) in zip(examples, results):
        print(f"Answer: '{ex['answer'][:60]}...'  Label={lbl}  Score={score:.4f}")

    report = lf.report_vs_baseline([r[1] for r in results])
    print("Report:", report)
