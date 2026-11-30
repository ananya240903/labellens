"""A fake model for fast tests of the explainer and the API.

It scores NOVA 4 by counting marker words, so which ingredient "matters" is
known in advance, and it needs no model files.
"""

import numpy as np

MARKERS = ("emulsifier", "flavouring", "maltodextrin", "e322", "colour")


def _row(text: str) -> tuple[np.ndarray, np.ndarray]:
    hits = sum(text.count(m) for m in MARKERS)
    p4 = 1 - 0.5 ** (hits + 1)                       # 0 markers -> 0.5, 1 -> 0.75, 2 -> 0.875 ...
    rest = (1 - p4) / 3
    nova = np.array([rest, rest, rest, p4])
    sugary = 0.2 + 0.6 * ("sugar" in text)          # "sugar" pushes Nutri-Score towards e
    nutri = np.array([(1 - sugary) / 4] * 4 + [sugary])
    return nova, nutri


class FakePredictor:
    name = "fake keyword model"

    def __init__(self):
        self.calls: list[list[str]] = []

    def predict_proba(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        rows = [_row(t) for t in texts]
        return {"nova": np.array([r[0] for r in rows]), "nutriscore": np.array([r[1] for r in rows])}
