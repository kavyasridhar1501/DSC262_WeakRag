"""
Majority-vote ensemble.

Trains N classifiers with different random seeds and combines predictions
via majority vote for more robust hallucination detection.
"""

import copy
import logging
from typing import Callable, List

import numpy as np

logger = logging.getLogger(__name__)


class MajorityVoteEnsemble:
    """Ensemble of classifiers combined by majority vote.

    Each member is trained on a shuffled copy of the data with a different seed.
    Classifiers must implement fit(examples, labels), predict(examples), and
    predict_proba(examples).
    """

    def __init__(
        self,
        base_classifier_fn: Callable,
        n_classifiers: int = 3,
        seeds: List[int] = None,
    ):
        self.base_classifier_fn = base_classifier_fn
        self.n_classifiers = n_classifiers
        self.seeds = seeds if seeds is not None else [42, 123, 456]
        if len(self.seeds) != n_classifiers:
            raise ValueError(
                f"len(seeds)={len(self.seeds)} must equal n_classifiers={n_classifiers}."
            )
        self.classifiers = []

    def fit(self, train_data: List[dict], labels: List[int]) -> "MajorityVoteEnsemble":
        self.classifiers = []
        for seed in self.seeds:
            clf = self.base_classifier_fn()
            # Inject seed if the classifier supports it
            if hasattr(clf, "random_state"):
                clf.random_state = seed
            elif hasattr(clf, "set_params"):
                try:
                    clf.set_params(random_state=seed)
                except Exception:
                    pass

            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(train_data))
            shuffled_data = [train_data[i] for i in idx]
            shuffled_labels = [labels[i] for i in idx]

            logger.info("Fitting ensemble member (seed=%d) on %d examples …", seed, len(shuffled_data))
            clf.fit(shuffled_data, shuffled_labels)
            self.classifiers.append(clf)

        return self

    def predict(self, examples: List[dict]) -> np.ndarray:
        """Majority vote; ties go to HALLUCINATED = 1."""
        if not self.classifiers:
            raise RuntimeError("Call fit() before predict().")

        votes = np.zeros((len(examples), self.n_classifiers), dtype=int)
        for j, clf in enumerate(self.classifiers):
            votes[:, j] = clf.predict(examples)

        return (votes.mean(axis=1) >= 0.5).astype(int)

    def predict_proba(self, examples: List[dict]) -> np.ndarray:
        """Mean P(hallucinated) across all classifiers."""
        if not self.classifiers:
            raise RuntimeError("Call fit() before predict_proba().")

        probs = np.zeros((len(examples), self.n_classifiers), dtype=float)
        for j, clf in enumerate(self.classifiers):
            probs[:, j] = clf.predict_proba(examples)

        return probs.mean(axis=1)

    def __repr__(self) -> str:
        return (
            f"MajorityVoteEnsemble(n_classifiers={self.n_classifiers}, "
            f"seeds={self.seeds})"
        )
