"""
Two-view co-training bootstrapper.

View 1: TF-IDF on answer text (lexical)
View 2: Sentence embeddings of question + context + answer (semantic)

Each classifier labels high-confidence examples for the other, letting
the two views teach each other from unlabeled data.
"""

import logging
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    logger.warning("sentence-transformers not installed – CoTrainer view 2 degraded.")


class CoTrainer:
    """Two-view co-training bootstrapper.

    View 1: TF-IDF on answer text (max_features=5000).
    View 2: Sentence embedding of "{question} [SEP] {context[:200]} [SEP] {answer}".

    Final predictions use majority vote of both classifiers.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.85,
        max_iterations: int = 5,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.embedding_model_name = embedding_model

        self.tfidf = TfidfVectorizer(max_features=5000, sublinear_tf=True)
        self.clf1 = LogisticRegression(max_iter=1000, random_state=42, C=1.0)

        if _ST_AVAILABLE:
            logger.info("Loading sentence transformer for co-training view 2: %s", embedding_model)
            self.encoder = SentenceTransformer(embedding_model)
        else:
            self.encoder = None
        self.clf2 = LogisticRegression(max_iter=1000, random_state=42, C=1.0)

    def _build_view1_features(self, examples: List[dict], fit: bool = False) -> np.ndarray:
        texts = [ex.get("answer", "") for ex in examples]
        if fit:
            return self.tfidf.fit_transform(texts).toarray()
        return self.tfidf.transform(texts).toarray()

    def _build_view2_features(self, examples: List[dict]) -> np.ndarray:
        texts = [
            f"{ex.get('question', '')} [SEP] {ex.get('context', '')[:200]} [SEP] {ex.get('answer', '')}"
            for ex in examples
        ]
        if self.encoder is not None:
            return self.encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        else:
            # Char n-gram TF-IDF fallback
            fallback_tfidf = TfidfVectorizer(max_features=500, analyzer="char_wb", ngram_range=(3, 4))
            return fallback_tfidf.fit_transform(texts).toarray()

    def fit(
        self,
        seed_data: List[dict],
        unlabeled_data: List[dict],
        soft_labels: np.ndarray,
        val_data: List[dict],
    ) -> dict:
        """Run iterative co-training.

        Returns dict with keys: final_model, training_history, labeled_pool, labels.
        """
        history = []

        init_data, init_labels = self._init_pool(seed_data, unlabeled_data, soft_labels)
        used_ids = {ex["id"] for ex in init_data}
        remaining = [ex for ex in unlabeled_data if ex["id"] not in used_ids]

        X1_init = self._build_view1_features(init_data, fit=True)
        X2_init = self._build_view2_features(init_data)
        y_init = np.array(init_labels)

        self.clf1.fit(X1_init, y_init)
        self.clf2.fit(X2_init, y_init)

        pool1 = list(init_data)
        labels1 = list(init_labels)
        pool2 = list(init_data)
        labels2 = list(init_labels)

        val_f1 = self._eval_ensemble(val_data)
        history.append({"iteration": 0, "train_size": len(init_data), "val_f1": val_f1})
        logger.info("Co-Training Iteration 0: train_size=%d, Val F1=%.4f", len(init_data), val_f1)

        prev_f1 = val_f1
        for iteration in range(1, self.max_iterations + 1):
            if not remaining:
                break

            X1_rem = self._build_view1_features(remaining)
            X2_rem = self._build_view2_features(remaining)

            p1 = self.clf1.predict_proba(X1_rem)[:, 1]
            p2 = self.clf2.predict_proba(X2_rem)[:, 1]

            # clf1 labels high-confidence examples for clf2, and vice versa
            idx_for_clf2 = np.where((p1 > self.confidence_threshold) | (p1 < (1 - self.confidence_threshold)))[0]
            idx_for_clf1 = np.where((p2 > self.confidence_threshold) | (p2 < (1 - self.confidence_threshold)))[0]

            newly_labeled = set()

            for i in idx_for_clf2:
                pool2.append(remaining[i])
                labels2.append(int(p1[i] > 0.5))
                newly_labeled.add(i)

            for i in idx_for_clf1:
                pool1.append(remaining[i])
                labels1.append(int(p2[i] > 0.5))
                newly_labeled.add(i)

            if len(newly_labeled) == 0:
                logger.info("Co-Training: no new high-confidence examples. Stopping.")
                break

            X1_pool = self._build_view1_features(pool1)
            self.clf1.fit(X1_pool, np.array(labels1))

            X2_pool = self._build_view2_features(pool2)
            self.clf2.fit(X2_pool, np.array(labels2))

            keep_mask = np.ones(len(remaining), dtype=bool)
            keep_mask[list(newly_labeled)] = False
            remaining = [ex for ex, keep in zip(remaining, keep_mask) if keep]

            val_f1 = self._eval_ensemble(val_data)
            history.append({
                "iteration": iteration,
                "train_size": max(len(pool1), len(pool2)),
                "val_f1": val_f1,
                "newly_labeled": len(newly_labeled),
            })
            logger.info(
                "Co-Training Iteration %d: +%d examples, Val F1=%.4f (Δ=%+.4f)",
                iteration, len(newly_labeled), val_f1, val_f1 - prev_f1,
            )

            if abs(val_f1 - prev_f1) < 0.001:
                logger.info("F1 plateau. Stopping co-training.")
                break
            prev_f1 = val_f1

        merged_data, merged_labels = self._merge_pools(pool1, labels1, pool2, labels2)

        return {
            "final_model": self,
            "training_history": history,
            "labeled_pool": merged_data,
            "labels": merged_labels,
        }

    def predict(self, examples: List[dict]) -> np.ndarray:
        probs = self.predict_proba(examples)
        return (probs > 0.5).astype(int)

    def predict_proba(self, examples: List[dict]) -> np.ndarray:
        X1 = self._build_view1_features(examples)
        X2 = self._build_view2_features(examples)
        p1 = self.clf1.predict_proba(X1)[:, 1]
        p2 = self.clf2.predict_proba(X2)[:, 1]
        return (p1 + p2) / 2.0

    def _init_pool(self, seed_data, unlabeled_data, soft_labels):
        pool = list(seed_data)
        labels = [ex["label"] for ex in seed_data]
        for ex, p in zip(unlabeled_data, soft_labels):
            if p > self.confidence_threshold or p < (1 - self.confidence_threshold):
                pool.append(ex)
                labels.append(int(p > 0.5))
        return pool, labels

    def _eval_ensemble(self, val_data: List[dict]) -> float:
        if not val_data:
            return 0.0
        try:
            golds = [ex["label"] for ex in val_data if ex.get("label") is not None]
            preds = self.predict(val_data)[: len(golds)]
            return float(f1_score(golds, preds, zero_division=0))
        except Exception as exc:
            logger.warning("Ensemble F1 evaluation failed: %s", exc)
            return 0.0

    def _merge_pools(self, pool1, labels1, pool2, labels2):
        """Deduplicate the two pools by example ID."""
        seen = {}
        for ex, lbl in zip(pool1, labels1):
            seen[ex["id"]] = (ex, lbl)
        for ex, lbl in zip(pool2, labels2):
            if ex["id"] not in seen:
                seen[ex["id"]] = (ex, lbl)
        merged_data = [v[0] for v in seen.values()]
        merged_labels = [v[1] for v in seen.values()]
        return merged_data, merged_labels
