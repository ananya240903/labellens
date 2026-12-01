"""Which ingredients drove the verdict: occlusion attribution.

For an ingredient list with n items, build n copies of it, each with one item
removed, and run the model on all of them (plus the full list) in one batch:

    influence(item) = logodds(predicted class | full list) - logodds(predicted class | list without item)
    logodds(p) = log(p / (1 - p))

Positive = the item pushed the model towards its verdict; removing it makes the
model less sure. Negative = the item pulled the other way.

Why log-odds and not the raw probability drop: for a typical ultra-processed
product the model is 99.9% sure, and removing one of its five group-4
ingredients moves that only to 99.8%. In probability every item then scores
~0.000 and the ranking is noise; in log-odds the same changes are 0.1-0.8 and
rank sensibly. Log-odds is monotonic in probability, so a positive influence
still means "removing it lowers the predicted class probability".

Why occlusion: it is model-agnostic (works for the encoder, B1, anything with
predict_proba), it is faithful (it measures what the model actually does, not
what its weights look like), and with ingredient lists of ~5-30 items it costs
one small batch. It does not capture redundancy: when two ingredients are each
enough for group 4 (colour and flavouring in a soft drink), removing either one
changes little, so each gets a low or even negative score. That is the usual
limitation of one-at-a-time occlusion; the notes below still flag both.

Each item also gets a plain-language note from the Open Food Facts taxonomies
("e322: emulsifier, antioxidant (lecithins)"), so the UI can say *why* an item
matters, not just that it does.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from labellens.data.clean import split_ingredients
from labellens.eval.metrics import NOVA_CLASSES, NUTRISCORE_CLASSES

TASK_CLASSES = {"nova": NOVA_CLASSES, "nutriscore": NUTRISCORE_CLASSES}


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)  # float32 probabilities can round to exactly 1.0
    return np.log(p / (1 - p))


@dataclass
class Influence:
    text: str                           # the ingredient as it appears in the list
    influence: float | None             # log-odds drop of the NOVA verdict; None if it cannot be measured
    nutriscore_influence: float | None  # the same for the Nutri-Score verdict
    note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def occlusion(predict_proba, text: str) -> tuple[dict[str, np.ndarray], list[Influence]]:
    """Return (class probabilities for the full text, per-ingredient influence).

    `predict_proba(texts) -> {"nova": array (n, 4), "nutriscore": array (n, 5) or None}`.
    The influence list keeps the label's order; sort it for display.
    """
    # repair_brackets: an OCR-dropped "]" must not merge the rest of the list into one item.
    items = split_ingredients(text, repair_brackets=True)
    if len(items) < 2:
        # Removing the only ingredient leaves an empty string, which tells us
        # nothing about that ingredient. Predict, but do not attribute.
        proba = predict_proba([text])
        return {t: p[0] for t, p in proba.items() if p is not None}, [Influence(i, None, None) for i in items]

    variants = [", ".join(items[:i] + items[i + 1:]) for i in range(len(items))]
    proba = predict_proba([text] + variants)
    full = {t: p[0] for t, p in proba.items() if p is not None}

    drops = {}
    for task, p in proba.items():
        if p is None:
            continue
        predicted = int(p[0].argmax())
        odds = log_odds(p[:, predicted])
        drops[task] = odds[0] - odds[1:]  # one value per removed item

    influences = [
        Influence(
            item,
            float(drops["nova"][i]) if "nova" in drops else None,
            float(drops["nutriscore"][i]) if "nutriscore" in drops else None,
        )
        for i, item in enumerate(items)
    ]
    return full, influences


def rank(influences: list[Influence]) -> list[Influence]:
    """Most influential (on NOVA) first; unmeasured items last, in label order."""
    return sorted(influences, key=lambda x: -x.influence if x.influence is not None else float("inf"))


# --- plain-language notes ---------------------------------------------------

_E_NUMBER = re.compile(r"(?<![a-z0-9])e(\d{3,4})([a-z]?)(?![0-9])")


class IngredientNotes:
    """Look up a short explanation for an ingredient.

    Two sources, both from the pinned OFF taxonomies already used by B2:
      * additives.txt   - e-number -> name and function ("e322" -> lecithins; emulsifier)
      * the B2 marker lookup - ingredient words OFF's NOVA rules treat as
        group 3/4 markers ("maltodextrin", "flavouring", "glucose syrup")
    """

    def __init__(self, additives: dict[str, tuple[str | None, list[str]]],
                 markers=None):
        self.additives = additives  # "e322" -> ("lecithins", ["emulsifier", "antioxidant"])
        self.markers = markers      # object with .markers(text) -> [(phrase, group, tag)], e.g. RuleBaseline

    @classmethod
    def from_taxonomies(cls, cfg: dict | None = None) -> "IngredientNotes":
        from labellens.models.rules import RuleBaseline
        from labellens.models.taxonomy import download, parse_taxonomy
        from labellens.utils import load_config

        cfg = cfg or load_config("data.yaml")
        entries = parse_taxonomy((download(cfg) / "additives.txt").read_text(encoding="utf-8"))
        additives = {}
        for entry in {id(e): e for e in entries.values()}.values():
            if not re.fullmatch(r"e\d{3,4}[a-z]?", entry.tag):
                continue
            # names[0] is the code ("E322"); the next name, if any, is the common name.
            name = entry.names[1].lower() if len(entry.names) > 1 else None
            classes = entry.props.get("additives_classes", "")
            classes = [c.strip().removeprefix("en:").replace("-", " ") for c in classes.split(",") if c.strip()]
            additives[entry.tag] = (name, classes)
        return cls(additives, RuleBaseline())

    def _additive(self, code: str, suffix: str) -> tuple[str, str | None, list[str]] | None:
        for tag in (f"e{code}{suffix}", f"e{code}"):  # "e150d", then its parent "e150"
            if tag in self.additives:
                return (tag, *self.additives[tag])
        return None

    def note(self, item: str) -> str | None:
        notes = []
        for m in _E_NUMBER.finditer(item):
            hit = self._additive(m.group(1), m.group(2))
            if hit:
                tag, name, classes = hit
                what = ", ".join(classes) if classes else "food additive"
                notes.append(f"{tag}: {what}" + (f" ({name})" if name else ""))
        if notes:
            return "; ".join(notes)
        if self.markers is not None:
            found = self.markers.markers(item)
            if found:
                phrase, group, _ = max(found, key=lambda f: (f[1], len(f[0])))
                kind = "ultra-processing marker" if group == 4 else "processed-food marker"
                return f"'{phrase}' is a NOVA {group} {kind} in Open Food Facts' rules"
        return None


def explain(predict_proba, text: str, notes: IngredientNotes | None = None) -> tuple[dict[str, np.ndarray], list[Influence]]:
    """occlusion() + notes + ranking: what the API returns."""
    proba, influences = occlusion(predict_proba, text)
    if notes is not None:
        for inf in influences:
            inf.note = notes.note(inf.text)
    return proba, rank(influences)
