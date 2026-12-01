"""M1 step 2: pick English ingredient text, normalise it, filter, de-duplicate.

`normalise()` is the single text normaliser for the whole project: training data,
OCR output and pasted text all go through it, so train and serve see the same form.

Run:  python -m labellens.data.clean            (uses data/raw/off_filtered.parquet)
      python -m labellens.data.clean --limit 5000
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

from labellens.utils import REPO_ROOT, load_config, write_result

# --- normalisation ---------------------------------------------------------

_HTML_TAG = re.compile(r"<[^>]+>")
# "Ingredients:" / "INGREDIENTS -" prefix that many entries carry.
_PREFIX = re.compile(r"^\s*ingredients?\s*[:\-.]?\s*", re.IGNORECASE)
# European E-numbers and Indian/Codex INS numbers are the same numbering system
# written differently: "E-322", "E 322", "e322", "INS 322", "INS-322(i)".
# All become "e322". The (?<![a-z]) stops us matching inside words ("fine 100").
_ADDITIVE = re.compile(r"(?<![a-z0-9])(?:ins|e)[\s.\-]{0,2}(\d{3,4}[a-z]?)(?![a-z0-9])")
_WHITESPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,;:.)\]])")


def normalise(text: str) -> str:
    """Canonical form of an ingredient string.

    Steps (order matters):
      1. Unicode NFKC - folds full-width characters and ligatures.
      2. Remove HTML tags and the underscores OFF uses to mark allergens.
      3. Lowercase - labels are often ALL CAPS; case carries no signal.
      4. Drop a leading "ingredients:" prefix.
      5. Unify E-number / INS-number spellings to "e322".
      6. Collapse whitespace (line wraps become single spaces).
    """
    text = unicodedata.normalize("NFKC", text)
    text = _HTML_TAG.sub("", text)
    text = text.replace("_", "")
    text = text.lower()
    text = _PREFIX.sub("", text)
    text = _ADDITIVE.sub(r"e\1", text)
    text = _WHITESPACE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip(" .;,")


_PARTNER = {")": "(", "]": "[", "}": "{"}


def _paired_brackets(text: str) -> set[int]:
    """Positions of brackets that have a partner of the same type.

    OCR drops brackets in both directions ("carmoisine)" for "carmoisine)]",
    "mono- and" for "(mono- and"), so a stray ")" must not close a "[". A closer
    whose type does not match the innermost opener closes the nearest opener of
    its own type, and the openers skipped over are left unpaired.
    """
    stack: list[tuple[str, int]] = []
    paired: set[int] = set()
    for i, ch in enumerate(text):
        if ch in "([{":
            stack.append((ch, i))
        elif ch in _PARTNER:
            for depth in range(len(stack) - 1, -1, -1):
                if stack[depth][0] == _PARTNER[ch]:
                    paired.update({stack[depth][1], i})
                    del stack[depth:]  # openers above it never closed
                    break
    return paired


def split_ingredients(text: str, repair_brackets: bool = False) -> list[str]:
    """Split on commas/semicolons that are NOT inside brackets.

    "sugar, seasoning (salt, spice), oil" -> ["sugar", "seasoning (salt, spice)", "oil"]
    Also used by the occlusion explainer, which removes one item at a time.

    repair_brackets: OCR often drops a bracket ("...carmoisine)" for
    "...carmoisine)]"), and then everything after the opener looks like one
    ingredient. With repair on, only brackets with a partner of the same type
    count; the rest are plain text. Off by default so the dataset filter (which
    counts ingredients with this function) stays exactly as it was when the
    results were produced.
    """
    paired = _paired_brackets(text) if repair_brackets else None
    parts, depth, current = [], 0, []
    for i, ch in enumerate(text):
        counts = paired is None or i in paired
        if ch in "([{" and counts:
            depth += 1
        elif ch in ")]}" and counts:
            depth = max(depth - 1, 0)  # tolerate unbalanced brackets
        if ch in ",;" and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return [p for p in parts if p]


_PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s*%")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def dedup_key(normalised: str) -> str:
    """Near-duplicate key: two strings that differ only in punctuation, spacing
    or stated percentages get the same key."""
    return _NON_ALNUM.sub("", _PERCENT.sub("", normalised))


def ascii_letter_ratio(text: str) -> float:
    """Share of letters that are plain a-z. A cheap check that 'English' text is
    not actually in another script; it is NOT a language detector."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


# --- language filter -------------------------------------------------------

# OFF's "en" field often holds French, German, Spanish ... text (the contributor
# typed it into the wrong box). py3langid is a small naive-Bayes language
# identifier. It is restricted to languages that actually occur in OFF, because
# with all 97 languages it calls many English ingredient lists "Latin".
_LANGUAGES = ["en", "fr", "de", "es", "nl", "it", "pt", "pl", "sv", "da", "no",
              "fi", "ro", "cs", "hu", "tr", "id", "hr"]
_identifier = None


def detect_language(text: str) -> tuple[str, float]:
    """(language code, probability) for a string."""
    global _identifier
    if _identifier is None:  # loaded on first use; import is slow-ish
        from py3langid.langid import MODEL_FILE, LanguageIdentifier

        _identifier = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
        _identifier.set_languages(_LANGUAGES)
    lang, prob = _identifier.classify(text)
    return lang, float(prob)


def is_confidently_foreign(text: str, min_prob: float = 0.5) -> bool:
    """True only when the identifier is confident the text is NOT English.

    The threshold matters: short English lists ("carrot, vinegar, sugar, salt")
    are sometimes labelled Romanian or Indonesian with low confidence, and we do
    not want to throw those away. The filter is deliberately imperfect: some
    foreign rows below the threshold remain (see results/clean.json).
    """
    lang, prob = detect_language(text)
    return lang != "en" and prob >= min_prob


# --- pipeline --------------------------------------------------------------


def pick_english(row_en: str | None, row_main: str | None, lang: str | None) -> str | None:
    """Prefer the explicit 'en' entry; fall back to 'main' when the product's
    main language is English."""
    # isinstance checks because pandas hands missing values over as NaN (a float).
    if isinstance(row_en, str) and row_en.strip():
        return row_en
    if lang == "en" and isinstance(row_main, str) and row_main.strip():
        return row_main
    return None


def clean_frame(
    df: pd.DataFrame,
    min_ingredients: int = 3,
    min_ascii: float = 0.9,
    language_filter: bool = True,
    min_foreign_prob: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """Apply every cleaning step and return (clean frame, counts per step)."""
    steps = {"input": len(df)}
    steps_extra: dict = {}

    df = df.copy()
    df["text_raw"] = [
        pick_english(en, main, lang)
        for en, main, lang in zip(df["ingredients_text_en"], df["ingredients_text_main"], df["lang"])
    ]
    df = df[df["text_raw"].notna()]
    steps["has_english_text"] = len(df)

    df["text"] = df["text_raw"].map(normalise)
    df = df[df["text"].map(ascii_letter_ratio) >= min_ascii]
    steps["mostly_latin_script"] = len(df)

    if language_filter:
        detected = [detect_language(t) for t in df["text"]]
        foreign = pd.Series(
            [lang != "en" and prob >= min_foreign_prob for lang, prob in detected], index=df.index
        )
        # Kept below the threshold but still labelled non-English: an upper
        # bound on the foreign text that remains.
        steps_extra["labelled_non_english_but_kept"] = int(
            sum(lang != "en" and prob < min_foreign_prob for lang, prob in detected)
        )
        steps_extra["dropped_by_language"] = (
            pd.Series([lang for lang, _ in detected], index=df.index)[foreign].value_counts().head(10).to_dict()
        )
        df = df[~foreign]
        steps["english_by_language_id"] = len(df)

    df["n_ingredients"] = df["text"].map(lambda t: len(split_ingredients(t)))
    df = df[df["n_ingredients"] >= min_ingredients]
    steps[f"at_least_{min_ingredients}_ingredients"] = len(df)

    # Sort by code first so "keep first" is deterministic across runs.
    df = df.sort_values("code").drop_duplicates("code")
    steps["unique_codes"] = len(df)

    df["dedup_key"] = df["text"].map(dedup_key)
    # How often do duplicates disagree on the label? Reported in the dataset card
    # as a rough signal of label noise.
    per_key = df.groupby("dedup_key").agg(
        n=("code", "size"), nova=("nova_group", "nunique"), ns=("nutriscore_grade", "nunique")
    )
    dup = per_key[per_key["n"] > 1]
    conflicts = {
        "duplicate_groups": int(len(dup)),
        "groups_with_conflicting_nova": int((dup["nova"] > 1).sum()),
        "groups_with_conflicting_nutriscore": int((dup["ns"] > 1).sum()),
    }
    df = df.drop_duplicates("dedup_key")
    steps["after_near_duplicate_removal"] = len(df)

    keep = [
        "code", "text", "text_raw", "n_ingredients", "nova_group", "nutriscore_grade",
        "brands", "brands_tags", "countries_tags", "categories_tags", "labels_tags",
        "additives_tags", "product_name", "is_india",
    ]
    return df[keep].reset_index(drop=True), {
        "steps": steps,
        "language_filter": steps_extra,
        "duplicate_label_conflicts": conflicts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only clean the first N rows")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    src = Path(args.input) if args.input else REPO_ROOT / cfg["paths"]["raw"]
    out = Path(args.out) if args.out else REPO_ROOT / cfg["paths"]["clean"]
    if args.limit and not args.out:
        out = out.with_name(out.stem + "_smoke.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(src)
    if args.limit:
        df = df.head(args.limit)
    clean, report = clean_frame(
        df,
        min_ingredients=cfg["filters"]["min_ingredients"],
        min_foreign_prob=cfg["filters"]["min_foreign_language_prob"],
    )
    clean.to_parquet(out, index=False)

    for name, n in report["steps"].items():
        print(f"  {name:32s} {n:>9,}")
    print("  duplicate label conflicts:", report["duplicate_label_conflicts"])
    print(f"Wrote {out}")
    write_result(
        "clean.json" if not args.limit else "clean_smoke.json",
        {"limit": args.limit, "input": str(src), **report},
        config=cfg,
    )


if __name__ == "__main__":
    main()
