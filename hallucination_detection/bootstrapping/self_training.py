"""
Iterative self-training bootstrapper.

Starts from seeds + Snorkel pseudo-labels, then expands the training set
by repeatedly selecting high-confidence model predictions from the unlabeled pool.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class SelfTrainer:
    """Iterative self-training that grows labeled data from a small seed set.

    Each iteration: predict on unlabeled pool → add high-confidence examples
    → retrain → check for F1 plateau or exhausted pool.
    """

    def __init__(
        self,
        base_classifier,
        confidence_threshold: float = 0.85,
        max_iterations: int = 5,
        min_new_examples: int = 10,
    ):
        self.base_classifier = base_classifier
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.min_new_examples = min_new_examples

    def fit(
        self,
        seed_data: List[dict],
        unlabeled_data: List[dict],
        soft_labels: np.ndarray,
        val_data: List[dict],
    ) -> dict:
        """Run iterative self-training.

        Returns dict with keys: final_model, training_history, labeled_pool, labels.
        """
        from sklearn.metrics import f1_score

        history = []
        remaining_unlabeled = list(unlabeled_data)
        remaining_soft = soft_labels.copy()

        # Iteration 0: seeds + high-confidence Snorkel labels
        labeled_pool, pool_labels = self._init_from_seeds_and_snorkel(
            seed_data, unlabeled_data, soft_labels
        )
        used_ids = {ex["id"] for ex in labeled_pool}
        remaining_unlabeled = [ex for ex in unlabeled_data if ex["id"] not in used_ids]
        remaining_soft = np.array([
            soft_labels[i]
            for i, ex in enumerate(unlabeled_data)
            if ex["id"] not in used_ids
        ])

        logger.info("Iteration 0: training on %d examples (seeds + Snorkel).", len(labeled_pool))
        clf = self._clone_classifier()
        clf.fit(labeled_pool, pool_labels)

        val_f1 = self._eval_f1(clf, val_data)
        history.append({"iteration": 0, "train_size": len(labeled_pool), "val_f1": val_f1})
        logger.info("  Val F1 = %.4f", val_f1)

        prev_f1 = val_f1
        for iteration in range(1, self.max_iterations + 1):
            if not remaining_unlabeled:
                logger.info("No remaining unlabeled data. Stopping.")
                break

            probs = clf.predict_proba(remaining_unlabeled)
            high_conf_idx = self._select_high_confidence(probs, self.confidence_threshold)

            if len(high_conf_idx) < self.min_new_examples:
                logger.info(
                    "Iteration %d: only %d high-confidence examples found (min=%d). Stopping.",
                    iteration, len(high_conf_idx), self.min_new_examples,
                )
                break

            new_examples = [remaining_unlabeled[i] for i in high_conf_idx]
            new_labels = (probs[high_conf_idx] > 0.5).astype(int).tolist()
            labeled_pool = labeled_pool + new_examples
            pool_labels = pool_labels + new_labels

            keep_mask = np.ones(len(remaining_unlabeled), dtype=bool)
            keep_mask[high_conf_idx] = False
            remaining_unlabeled = [ex for ex, keep in zip(remaining_unlabeled, keep_mask) if keep]
            remaining_soft = remaining_soft[keep_mask]

            logger.info("Iteration %d: +%d examples → train_size=%d.", iteration, len(new_examples), len(labeled_pool))
            clf = self._clone_classifier()
            clf.fit(labeled_pool, pool_labels)

            val_f1 = self._eval_f1(clf, val_data)
            history.append({
                "iteration": iteration,
                "train_size": len(labeled_pool),
                "val_f1": val_f1,
                "newly_labeled": len(new_examples),
            })
            logger.info("  Val F1 = %.4f (Δ = %+.4f)", val_f1, val_f1 - prev_f1)

            if abs(val_f1 - prev_f1) < 0.001:
                logger.info("F1 plateau detected. Stopping self-training.")
                break
            prev_f1 = val_f1

        return {
            "final_model": clf,
            "training_history": history,
            "labeled_pool": labeled_pool,
            "labels": pool_labels,
        }

    def _init_from_seeds_and_snorkel(self, seed_data, unlabeled_data, soft_labels):
        seed_labels = [ex["label"] for ex in seed_data]
        labeled_pool = list(seed_data)
        pool_labels = list(seed_labels)

        for ex, p in zip(unlabeled_data, soft_labels):
            if p > self.confidence_threshold or p < (1 - self.confidence_threshold):
                labeled_pool.append(ex)
                pool_labels.append(int(p > 0.5))

        return labeled_pool, pool_labels

    def _select_high_confidence(self, probs: np.ndarray, threshold: float) -> np.ndarray:
        return np.where((probs > threshold) | (probs < (1 - threshold)))[0]

    def _eval_f1(self, clf, val_data: List[dict]) -> float:
        from sklearn.metrics import f1_score
        if not val_data:
            return 0.0
        try:
            preds = clf.predict(val_data)
            golds = [ex["label"] for ex in val_data if ex.get("label") is not None]
            if not golds:
                return 0.0
            return float(f1_score(golds, preds[: len(golds)], zero_division=0))
        except Exception as exc:
            logger.warning("F1 evaluation failed: %s", exc)
            return 0.0

    def _clone_classifier(self):
        try:
            import copy
            return copy.deepcopy(self.base_classifier)
        except Exception:
            return self.base_classifier.__class__()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("SelfTrainer loaded successfully.")
