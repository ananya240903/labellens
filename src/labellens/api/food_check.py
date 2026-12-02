"""Is this text actually a food ingredient list?

The OCR quality gate only asks whether text is readable and looks like a list.
A sharp photo of a slide or a document passes it, and the model then gives a
confident-looking verdict about text it was never trained on. This check
rejects such input before the model sees it.

Method: split the text into list items and count the share that contain a known
food word: any English ingredient or additive name from the pinned Open Food
Facts taxonomies (~9,700 terms; plural forms too), an E/INS number, or a
vitamin. A real ingredient list scores near 1, other text near 0.

Thresholds were measured (2026-12-02) on 2,000 OFF test-split lists, the 63
OCR texts from the real label images (M5) and 31 non-food texts (a slide,
README paragraphs, plain sentences). At 0.4: 0.55% of OFF lists rejected
(mostly not in English), 4 of 63 label texts rejected (3 were OCR garbage),
and 0 of 31 non-food texts accepted. Used in serving only, so the M5
evaluation results are unaffected.
"""

from __future__ import annotations

import re

from labellens.data.clean import normalise, split_ingredients
from labellens.models.taxonomy import term_key

THRESHOLD = 0.4              # share of items that must contain a food word
THRESHOLD_WITH_HEADER = 0.2  # an "Ingredients" heading is strong evidence on its own
REASON = "this does not look like a food ingredient list (or it is not in English)"
MAX_PHRASE = 4               # longest taxonomy phrase tried, in words

_ADDITIVE = re.compile(r"\b(?:e|ins) ?\d{3,4}[a-z]?\b")


class FoodTextCheck:
    def __init__(self, vocabulary: set[str]):
        self.vocabulary = vocabulary  # lowercase phrases: "sunflower oil", "e322", "emulsifier", ...

    @classmethod
    def from_taxonomies(cls, cfg: dict | None = None) -> "FoodTextCheck":
        from labellens.models.taxonomy import download, parse_taxonomy
        from labellens.utils import load_config

        directory = download(cfg or load_config("data.yaml"))
        vocabulary = set()
        for name in ("ingredients.txt", "additives.txt", "additives_classes.txt"):
            for entry in parse_taxonomy((directory / name).read_text(encoding="utf-8")).values():
                vocabulary.update(k for k in (term_key(n) for n in entry.names) if k)
        return cls(vocabulary)

    def _known(self, phrase: str) -> bool:
        return (phrase in self.vocabulary
                or (phrase.endswith("es") and phrase[:-2] in self.vocabulary)   # tomatoes
                or (phrase.endswith("s") and phrase[:-1] in self.vocabulary))   # beets, emulsifiers

    def item_is_food(self, item: str) -> bool:
        if _ADDITIVE.search(item):
            return True
        words = term_key(item).split()
        if "vitamin" in words:
            return True
        return any(self._known(" ".join(words[i:i + n]))
                   for n in range(1, MAX_PHRASE + 1) for i in range(len(words) - n + 1))

    def score(self, text: str) -> float:
        """Share of list items (0..1) that contain a food word."""
        items = split_ingredients(normalise(text), repair_brackets=True)
        if not items:
            return 0.0
        return sum(self.item_is_food(i) for i in items) / len(items)

    def check(self, text: str, header_found: bool = False) -> tuple[float, str | None]:
        """(score, reason to reject or None)."""
        score = self.score(text)
        threshold = THRESHOLD_WITH_HEADER if header_found else THRESHOLD
        return score, (REASON if score < threshold else None)
