"""OCR-noise augmentation.

The model trains on clean database text but is served OCR output. These functions
corrupt text the way OCR and real packets do, so that mismatch can be (a) measured
on a noised test set and (b) reduced by training on noised text.

Each function takes (text, rng) and returns text, and is tested on its own.
Noise is applied to the RAW text (before `clean.normalise`), because that is where
it happens in production: photo -> OCR -> normalise -> model.
"""

from __future__ import annotations

import random
import re
from typing import Callable

NoiseFn = Callable[[str, random.Random], str]

# Pairs OCR engines commonly confuse. Applied in either direction.
CONFUSIONS = [
    ("l", "1"), ("I", "l"), ("O", "0"), ("o", "0"), ("rn", "m"), ("m", "rn"),
    ("S", "5"), ("B", "8"), ("e", "c"), ("cl", "d"), ("vv", "w"), ("i", "j"),
]

# Text that sits next to the ingredient list on real packets.
STRAY_SNIPPETS = [
    "Nutritional information per 100 g", "Allergen advice: contains", "Best before",
    "Store in a cool, dry place", "Mfd by", "Net wt", "FSSAI Lic. No.", "Batch No.",
    "Energy kcal", "MRP Rs. incl. of all taxes",
]


def char_confusions(text: str, rng: random.Random, rate: float = 0.03) -> str:
    """Swap look-alike characters at roughly `rate` of the possible positions."""
    for a, b in CONFUSIONS:
        if rng.random() < 0.5:
            a, b = b, a
        # Replace each occurrence independently with probability `rate`.
        text = re.sub(re.escape(a), lambda m: b if rng.random() < rate else m.group(0), text)
    return text


def drop_spaces(text: str, rng: random.Random, rate: float = 0.05) -> str:
    """Merge neighbouring words: 'palm oil' -> 'palmoil'."""
    return "".join(c for c in text if not (c == " " and rng.random() < rate))


def split_words(text: str, rng: random.Random, rate: float = 0.01) -> str:
    """Insert spaces inside words: 'sugar' -> 'su gar'."""
    out = []
    for i, c in enumerate(text):
        out.append(c)
        if c.isalpha() and i + 1 < len(text) and text[i + 1].isalpha() and rng.random() < rate:
            out.append(" ")
    return "".join(out)


def break_lines(text: str, rng: random.Random, width_range: tuple[int, int] = (25, 60)) -> str:
    """Re-wrap as a narrow label column; a word cut at a wrap gets a hyphen."""
    width = rng.randint(*width_range)
    lines, i = [], 0
    while i < len(text):
        chunk = text[i:i + width]
        i += width
        cut_mid_word = i < len(text) and chunk[-1].isalpha() and text[i].isalpha()
        lines.append(chunk + ("-" if cut_mid_word and rng.random() < 0.5 else ""))
    return "\n".join(lines)


def drop_commas(text: str, rng: random.Random, rate: float = 0.15) -> str:
    """Lose separators: OCR misses small punctuation, or reads ',' as '.'."""
    def repl(m: re.Match) -> str:
        r = rng.random()
        if r < rate / 2:
            return ""
        if r < rate:
            return "."
        return m.group(0)
    return re.sub(",", repl, text)


def truncate(text: str, rng: random.Random, min_keep: float = 0.6) -> str:
    """Cut the end off, as when the label curves out of the photo."""
    keep = int(len(text) * rng.uniform(min_keep, 1.0))
    return text[:max(keep, 1)]


def add_stray_text(text: str, rng: random.Random) -> str:
    """Prepend or append a snippet from a neighbouring label section."""
    snippet = rng.choice(STRAY_SNIPPETS)
    return f"{snippet} {text}" if rng.random() < 0.3 else f"{text} {snippet}"


def change_case(text: str, rng: random.Random) -> str:
    """Labels are printed in UPPER, lower or Title case."""
    return rng.choice([str.upper, str.lower, str.title])(text)


_E_NUMBER = re.compile(r"\b(?:INS|ins|E|e)[\s\-]?(\d{3,4}[a-z]?)\b")


def vary_additive_format(text: str, rng: random.Random) -> str:
    """Rewrite additive codes in another convention: E322 / E-322 / INS 322 / 322."""
    formats = ["E{n}", "E-{n}", "E {n}", "e{n}", "INS {n}", "INS-{n}", "INS{n}", "{n}"]
    return _E_NUMBER.sub(lambda m: rng.choice(formats).format(n=m.group(1)), text)


_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def vary_percent_format(text: str, rng: random.Random) -> str:
    """'12%' -> '12 %', '12,0%', '(12%)' is left alone; or the '%' is lost."""
    def repl(m: re.Match) -> str:
        n = m.group(1)
        return rng.choice([f"{n}%", f"{n} %", f"{n.replace('.', ',')}%", f"{n}"])
    return _PERCENT.sub(repl, text)


# (function, probability it is applied to a given string). Order matters:
# formatting changes first, then structural damage, then character-level damage.
DEFAULT_PIPELINE: list[tuple[NoiseFn, float]] = [
    (vary_additive_format, 0.5),
    (vary_percent_format, 0.3),
    (change_case, 0.5),
    (add_stray_text, 0.2),
    (truncate, 0.15),
    (drop_commas, 0.4),
    (drop_spaces, 0.4),
    (split_words, 0.2),
    (char_confusions, 0.6),
    (break_lines, 0.4),
]


def apply_noise(text: str, rng: random.Random, pipeline: list[tuple[NoiseFn, float]] | None = None) -> str:
    """Apply a random subset of the noise functions."""
    for fn, p in pipeline or DEFAULT_PIPELINE:
        if rng.random() < p:
            text = fn(text, rng)
    return text


def noise_many(texts: list[str], seed: int) -> list[str]:
    """Deterministic noised copy of a list - used to build the fixed noised test
    set, so every model is evaluated on exactly the same corrupted strings."""
    rng = random.Random(seed)
    return [apply_noise(t, rng) for t in texts]
