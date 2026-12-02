"""Turns an API response into plain language for the UI.

Pure functions (no Streamlit), so they can be unit-tested. Everything shown is
derived from the API response; nothing here changes a prediction.
"""

from __future__ import annotations

import re

NOVA = {
    1: ("Unprocessed or minimally processed",
        "Whole foods with little or nothing added, such as milk, rice, plain dal or fresh vegetables."),
    2: ("Processed culinary ingredient",
        "A cooking ingredient extracted from a food, such as oil, butter, sugar or salt."),
    3: ("Processed food",
        "A simple food with salt, sugar or oil added, such as cheese, bread, pickles or salted nuts."),
    4: ("Ultra-processed",
        "Made largely from industrial ingredients and additives (flavourings, colours, emulsifiers, syrups) "
        "that you would not use in a home kitchen."),
}

NUTRISCORE = {
    "a": "Among the healthiest choices in its kind.",
    "b": "A fairly healthy choice.",
    "c": "Middle of the scale.",
    "d": "Less healthy: best eaten occasionally.",
    "e": "Least healthy end of the scale: best eaten occasionally and in small amounts.",
}

NOVA_COLOURS = {1: "#2e7d32", 2: "#9e9d24", 3: "#ef6c00", 4: "#c62828"}
NUTRI_COLOURS = {"a": "#038141", "b": "#85bb2f", "c": "#fecb02", "d": "#ee8100", "e": "#e63e11"}


def certainty(confidence: float) -> str:
    """Model probability in words. Thresholds are for display only."""
    if confidence >= 0.9:
        return "very sure"
    if confidence >= 0.6:
        return "fairly sure"
    return "unsure"


def shorten(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip(" ,(") + "…"


_MARKER_NOTE = re.compile(r"^'(?P<phrase>[^']+)' is a NOVA (?P<group>\d) ")
_ADDITIVE_NOTE = re.compile(r"(?P<code>e\d{3,4}[a-z]?): (?P<what>[^;(]+?)(?: \((?P<name>[^)]+)\))?(?:;|$)")


def plain_note(note: str | None) -> str | None:
    """'e322: antioxidant, emulsifier (lecithins)' -> 'additive E322 (lecithins): antioxidant, emulsifier'
    "'flavour' is a NOVA 4 ultra-processing marker ..." -> 'contains flavour, a typical ultra-processed ingredient'"""
    if not note:
        return None
    if m := _MARKER_NOTE.match(note):
        kind = ("a typical ultra-processed ingredient" if m["group"] == "4"
                else "a typical processed-food ingredient")
        return f"contains '{m['phrase']}', {kind}"
    parts = []
    for m in _ADDITIVE_NOTE.finditer(note):
        name = f" ({m['name']})" if m["name"] else ""
        parts.append(f"additive {m['code'].upper()}{name}: {m['what'].strip()}")
    return "; ".join(parts) if parts else note


def top_reasons(result: dict, k: int = 3) -> list[dict]:
    """The ingredients that pushed the model hardest towards its NOVA verdict."""
    pushed = [i for i in result.get("ingredients", []) if (i.get("influence") or 0) > 0]
    return [{"ingredient": shorten(i["text"]), "why": plain_note(i.get("note")) or "pushed the model towards this verdict"}
            for i in pushed[:k]]


def flagged_ingredients(result: dict) -> list[str]:
    """Additives and ultra-processing ingredients named in the list, from the
    Open Food Facts taxonomy notes (independent of the model's verdict)."""
    found = []
    for item in result.get("ingredients", []):
        note = item.get("note") or ""
        if m := _MARKER_NOTE.match(note):
            if m["group"] == "4":
                found.append(m["phrase"])
        for m in _ADDITIVE_NOTE.finditer(note):
            label = m["code"].upper() + (f" {m['name']}" if m["name"] else "")
            found.append(label)
    seen, unique = set(), []
    for f in found:
        if f.lower() not in seen:
            seen.add(f.lower())
            unique.append(f)
    return unique


def label_order(result: dict) -> list[dict]:
    """Ingredients back in label order. An ingredient listed twice ("palm oil"
    in the main list and in a topping) gets each of its own positions."""
    text = result.get("ingredients_text", "")
    taken: set[int] = set()

    def position(item: dict) -> int:
        start = text.find(item["text"])
        while start in taken:
            start = text.find(item["text"], start + 1)
        taken.add(start)
        return start if start >= 0 else len(text)

    return sorted(result.get("ingredients", []), key=position)
