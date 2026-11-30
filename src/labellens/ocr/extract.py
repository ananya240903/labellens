"""Find the ingredient list inside OCR text, and decide whether to trust it.

OCR returns everything on the label: ingredients, nutrition table, storage
advice, addresses. The model must only see the ingredient list.

    photo -> OCR text -> find_ingredient_section -> quality gate -> normalise -> model

Quality gate: if the OCR was unsure or too little text was found, we return
"could not read label" and ask for a retake. Never guess from garbage.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from labellens.data.clean import normalise, split_ingredients

# Where the list starts. OCR often misreads "i" as "l", "1" or "|", so
# "lngredients" and "INGREDlENTS" are accepted too. Hindi "सामग्री" covers
# bilingual packs.
_START = re.compile(r"(?:\b[il1|]ngred[il1|]?[ea]nts?\b|सामग्री)\s*(?:list)?\s*[:;\-–—.]*\s*", re.IGNORECASE)

# Headers of the sections that follow an ingredient list on real packs.
# Spaces are optional (\s*) because OCR often drops them: "Storein a cool dry
# place", "NUTRITIONALINFORMATION".
_END = re.compile(
    r"""(?:\b(?:
        # "Nutritional information", "Nutrition Facts", or the word alone when
        # the heading is split across OCR lines
        nutrition(?:al)?\b | nutrition(?:al)?\s*(?:information|facts|value|values) |
        # nutrition tables printed without a heading
        # ("1OO" = OCR reading zeros as the letter O)
        energy\s*\(?\s*(?:kcal|kj|k\s?cal) | per\s*1[0o]{2}\s*(?:g|ml)\b |
        nutrients?\s*values? | (?:approx|typical)\.?\s*values |
        serv(?:e|ing)\s*size |
        allergen | allergy\b |
        ready\s*to\s*(?:serve|eat|cook|drink) |
        storage | store\s*in\b | keep\s*(?:in\b|refrigerated) |
        (?:mfd|mkd|pkd)\.?\s*(?:by|date)? | manufactured\s*by | marketed\s*by | packed\s*by |
        best\s*before | use\s*by\b | expiry |
        net\s*(?:wt|weight|quantity|qty|contents?) |
        [fj]ssai | lic\.?\s*no |
        directions?\s*(?:for|to)\s*use | how\s*to\s*use | serving\s*suggestion |
        customer\s*care | consumer\s*care | m\.?r\.?p\b | batch\s*no
    ) | %\s*rda
      # "(INS - International Numbering System)": a legend, not an ingredient
      | \(?\s*ins\s*[-:=]?\s*international\s*numbering
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# "Commodity: Jaggery Powder" - a legal product-type line on Indian packs. It
# can come after the list (then the list stops there) or directly under the
# "Ingredients" heading (then only the label word is dropped).
_COMMODITY = re.compile(r"\bcommodity\s*[:\-]\s*", re.IGNORECASE)

# "Contains milk, soy." after the list is an allergen statement, not an ingredient.
_CONTAINS = re.compile(r"[.\n]\s*(?:may\s+)?contains?\b[^.\n]*", re.IGNORECASE)


# An additive code: "INS 330", "E-150d", "INS 90Oa". The number part may contain
# letters that OCR confuses with digits (O for 0, l or I for 1).
_ADDITIVE_CODE = re.compile(r"\b(ins|e)(\s*-?\s*)([0-9OolI]{3,4})(?![0-9])", re.IGNORECASE)
_DIGIT_LOOKALIKES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})
# Footnote marks printed against an ingredient: 'Edible Vegetable Oil", *Seasoning'.
_FOOTNOTE_MARKS = re.compile("[*^†‡\"“”]")


def repair_ocr_slips(section: str) -> str:
    """Fix two OCR artefacts that are safe to fix inside an ingredient list:
    letters read in place of digits in additive codes, and footnote marks."""
    def fix_code(m: re.Match) -> str:
        number = m.group(3)
        # Only touch it if it is mostly digits already: "INS 11O" yes, "Eoli" no.
        if sum(c.isdigit() for c in number) < 2:
            return m.group(0)
        return m.group(1) + m.group(2) + number.translate(_DIGIT_LOOKALIKES)

    return _FOOTNOTE_MARKS.sub("", _ADDITIVE_CODE.sub(fix_code, section))


def join_lines(text: str) -> str:
    """Turn wrapped label lines into one string. A word hyphenated across a line
    break ("carnau-" / "ba wax") is joined back together."""
    text = re.sub(r"(\w)-\s*\n\s*(?=[a-z])", r"\1", text)
    return re.sub(r"\s*\n\s*", " ", text).strip()


def locate_section(text: str) -> tuple[int, int, bool]:
    """Character span (start, end) of the ingredient list in `text`, and whether
    an "Ingredients" header was found.

    The span runs from just after "Ingredients" to the next section header. With
    no header, it falls back to the start of the text, still cut at the first
    section header.
    """
    header = _START.search(text)
    start = header.end() if header else 0
    end_match = _END.search(text, start)
    end = end_match.start() if end_match else len(text)
    return start, end, header is not None


def find_ingredient_section(text: str) -> tuple[str, bool]:
    """Return (section text, header_found). See locate_section."""
    start, end, header_found = locate_section(text)
    body = text[start:end]
    commodity = _COMMODITY.search(body)
    if commodity:
        before = body[:commodity.start()].strip(" .:;-\n")
        body = before if len(before) >= MIN_CHARS_WITH_HEADER else body[commodity.end():]
    body = _CONTAINS.sub(".", body)
    return repair_ocr_slips(join_lines(body)).strip(" .:;-("), header_found


def section_confidence(lines, start: int, end: int) -> float | None:
    """OCR confidence of just the lines that make up the ingredient section.

    `lines` are OcrLine objects whose texts, joined by newlines, form the text
    that `start`/`end` index into. A blurry nutrition table elsewhere on the
    label should not sink a clearly read ingredient list (or the reverse).
    """
    total, weight, offset = 0.0, 0, 0
    for line in lines:
        line_start, line_end = offset, offset + len(line.text)
        offset = line_end + 1  # +1 for the newline
        overlap = min(line_end, end) - max(line_start, start)
        if overlap > 0:
            total += line.confidence * overlap
            weight += overlap
    return total / weight if weight else None


@dataclass
class Extraction:
    status: str                 # "ok" or "could_not_read"
    reason: str | None          # why it was rejected (None when ok)
    ingredients: str            # normalised ingredient text (may be empty)
    raw_section: str            # the section as OCR read it
    header_found: bool
    n_ingredients: int
    ocr_confidence: float | None
    engine: str | None

    def to_dict(self) -> dict:
        return asdict(self)


# Gate thresholds. Deliberately conservative; to be re-checked against the
# real-photo set in M5.
MIN_OCR_CONFIDENCE = 0.60
MIN_CHARS = 12              # without an "Ingredients" heading
MIN_CHARS_WITH_HEADER = 3   # with one: "Ingredient: Cumin" and "Durum Wheat" are real lists
MIN_LETTER_RATIO = 0.55


def quality_gate(section: str, n_ingredients: int, header_found: bool, ocr_confidence: float | None) -> str | None:
    """Return None if the extraction is usable, else the reason it is not."""
    if not section:
        return "no text found"
    if ocr_confidence is not None and ocr_confidence < MIN_OCR_CONFIDENCE:
        return f"OCR confidence {ocr_confidence:.2f} is below {MIN_OCR_CONFIDENCE}"
    if len(section) < (MIN_CHARS_WITH_HEADER if header_found else MIN_CHARS):
        return f"only {len(section)} characters of ingredient text"
    letters = sum(c.isalpha() for c in section)
    if letters / len(section) < MIN_LETTER_RATIO:
        return "text is mostly numbers or symbols (probably not an ingredient list)"
    # Without an "Ingredients" header we only trust text that looks like a
    # list: at least two separators, counted at any bracket depth, because
    # "wheat flour (84%), multigrain mix [soya, gram, oat]" is one long item at
    # the top level. (With a header, a single ingredient is fine.)
    if not header_found and len(re.findall(r"[,;]", section)) < 2:
        return "no 'Ingredients' heading and the text does not look like a list"
    return None


def extract_from_text(text: str, ocr_confidence: float | None = None, engine: str | None = None) -> Extraction:
    """Text in (OCR output or pasted text), gated ingredient list out."""
    section, header_found = find_ingredient_section(text or "")
    ingredients = normalise(section) if section else ""
    n = len(split_ingredients(ingredients)) if ingredients else 0
    reason = quality_gate(section, n, header_found, ocr_confidence)
    return Extraction(
        status="ok" if reason is None else "could_not_read",
        reason=reason,
        ingredients=ingredients,
        raw_section=section,
        header_found=header_found,
        n_ingredients=n,
        ocr_confidence=ocr_confidence,
        engine=engine,
    )


def scan(image, engine: str = "rapidocr") -> Extraction:
    """Photo in, gated ingredient list out. `image` is a path or a PIL image."""
    from labellens.ocr.engines import get_engine

    result = get_engine(engine).read(image)
    start, end, _ = locate_section(result.text)
    confidence = section_confidence(result.lines, start, end)
    # No lines in the section (nothing found): fall back to the whole image.
    return extract_from_text(result.text, result.confidence if confidence is None else confidence, result.engine)
