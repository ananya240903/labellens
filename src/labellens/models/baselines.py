"""B0 and B1 baselines.

Every model in this project exposes the same two methods, so run_eval can treat
them alike:
    fit(texts, nova, nutriscore)
    predict(texts) -> {"nova": int array or None, "nutriscore": str array or None}
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


class MajorityBaseline:
    """B0: always predict the most common training class. The floor."""

    name = "B0 majority class"

    def fit(self, texts, nova, nutriscore) -> "MajorityBaseline":
        self.nova_ = Counter(nova).most_common(1)[0][0]
        self.nutriscore_ = Counter(nutriscore).most_common(1)[0][0]
        return self

    def predict(self, texts) -> dict:
        n = len(texts)
        return {"nova": np.full(n, self.nova_), "nutriscore": np.full(n, self.nutriscore_)}


class TfidfLogReg:
    """B1: TF-IDF features + logistic regression, one classifier per task.

    analyzer="word"    -> unigrams and bigrams of words ("palm oil").
    analyzer="char_wb" -> character 2-5-grams inside word boundaries. Character
                          n-grams survive typos ("palrn oil" still shares most
                          n-grams with "palm oil"), so this variant is the fair
                          classical competitor on OCR-noised text.

    class_weight="balanced" because NOVA is 77% group 4 and we report macro-F1,
    which weights every class equally.
    """

    def __init__(self, analyzer: str = "word", max_features: int = 200_000, seed: int = 42):
        self.analyzer = analyzer
        self.max_features = max_features
        self.seed = seed
        self.name = f"B1 TF-IDF ({'word 1-2' if analyzer == 'word' else 'char 2-5'}-grams) + logistic regression"

    def _pipeline(self) -> Pipeline:
        ngram_range = (1, 2) if self.analyzer == "word" else (2, 5)
        return make_pipeline(
            TfidfVectorizer(
                analyzer=self.analyzer,
                ngram_range=ngram_range,
                min_df=3,                 # ignore n-grams seen in fewer than 3 products
                max_features=self.max_features,
                sublinear_tf=True,        # 1 + log(tf): repeated words count less
                dtype=np.float32,
            ),
            LogisticRegression(
                C=10.0, max_iter=300, class_weight="balanced", random_state=self.seed
            ),
        )

    def fit(self, texts, nova, nutriscore) -> "TfidfLogReg":
        self.nova_model_ = self._pipeline().fit(texts, nova)
        self.nutriscore_model_ = self._pipeline().fit(texts, nutriscore)
        return self

    def predict(self, texts) -> dict:
        return {
            "nova": self.nova_model_.predict(texts),
            "nutriscore": self.nutriscore_model_.predict(texts),
        }

    def predict_proba(self, texts) -> dict:
        """Class probabilities, columns ordered as `classes_` (used for calibration later)."""
        return {
            "nova": self.nova_model_.predict_proba(texts),
            "nutriscore": self.nutriscore_model_.predict_proba(texts),
        }
