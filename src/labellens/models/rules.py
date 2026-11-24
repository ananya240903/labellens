"""B2: rule baseline. OFF's own NOVA rules, applied to raw text by string lookup.

OFF computes NOVA from *parsed* ingredients. Here there is no parser: the text is
cut into words and every run of 1-6 words is looked up in the marker table from
the OFF taxonomies. This is what "rules on raw text" can do, and it is the
baseline that shows where rules break when the text is noisy.

Logic (same shape as OFF's):  start at group 1; any group-3 marker raises it to
3; any group-4 marker raises it to 4.

Known limits, by design:
  * It never predicts group 2. OFF decides group 2 from the product *category*
    (oils, sugars, salts), which is not in the ingredient text.
  * It has no Nutri-Score rule. Nutri-Score is a formula over the nutrition
    table, which we do not have, so `predict` returns None for that task.
"""

from __future__ import annotations

import re

import numpy as np

from labellens.models.taxonomy import load_marker_lookup

_WORD = re.compile(r"[a-z0-9]+")
_E_NUMBER = re.compile(r"^(e\d{3,4})[a-z]$")
MAX_WORDS = 6  # longest phrase tried; taxonomy names are rarely longer


class RuleBaseline:
    name = "B2 rules (OFF taxonomy lookup)"

    def __init__(self, lookup: dict[str, tuple[int, str]] | None = None):
        if lookup is None:
            lookup, self.stats = load_marker_lookup()
        else:
            self.stats = {"terms": len(lookup)}
        self.lookup = lookup

    def fit(self, texts, nova, nutriscore) -> "RuleBaseline":
        return self  # nothing to learn

    def _lookup_phrase(self, phrase: str) -> tuple[int, str] | None:
        hit = self.lookup.get(phrase)
        if hit:
            return hit
        # "e150d" -> also try the parent additive "e150".
        if m := _E_NUMBER.match(phrase):
            return self.lookup.get(m.group(1))
        # naive plural: "emulsifiers" -> "emulsifier"
        if phrase.endswith("s"):
            return self.lookup.get(phrase[:-1])
        return None

    def markers(self, text: str) -> list[tuple[str, int, str]]:
        """Every marker found: (matched phrase, NOVA group, OFF tag)."""
        words = _WORD.findall(text.lower())
        found, seen = [], set()
        for i in range(len(words)):
            for n in range(1, MAX_WORDS + 1):
                if i + n > len(words):
                    break
                phrase = " ".join(words[i:i + n])
                hit = self._lookup_phrase(phrase)
                if hit and phrase not in seen:
                    seen.add(phrase)
                    found.append((phrase, hit[0], hit[1]))
        return found

    def predict_nova_one(self, text: str) -> int:
        return max([1] + [group for _, group, _ in self.markers(text)])

    def predict(self, texts) -> dict:
        nova = np.array([self.predict_nova_one(t) for t in texts], dtype=int)
        return {"nova": nova, "nutriscore": None}
