"""Generate the synthetic label images used by tests/test_ocr.py.

Run once (the PNGs are committed):  python tests/fixtures/make_fixtures.py

They are drawn with PIL, so they are our own images: small, deterministic, and
free of third-party packaging artwork. They are easy for OCR on purpose: the
tests check that the pipeline is wired correctly (engine -> reading order ->
section extractor -> quality gate), not how good an OCR engine is. Real-photo
accuracy is measured in M5.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent

# name -> (lines of text, expected ingredient text or None if it must be rejected, style)
LABELS = {
    "clean": (
        "INGREDIENTS: Wheat flour, sugar, palm oil, cocoa powder, salt, emulsifier (INS 322), "
        "raising agent (INS 500).\n\nNUTRITIONAL INFORMATION\nEnergy 480 kcal\nProtein 6 g\nTotal Fat 21 g",
        "wheat flour, sugar, palm oil, cocoa powder, salt, emulsifier (e322), raising agent (e500)",
        {},
    ),
    "inverted": (
        "Ingredients: Potato, refined palmolein, iodised salt, maltodextrin, sugar, spices and condiments.\n\n"
        "Store in a cool, dry place.",
        "potato, refined palmolein, iodised salt, maltodextrin, sugar, spices and condiments",
        {"fg": "white", "bg": (20, 30, 90)},
    ),
    "narrow_column": (
        "Ingredients: Milk solids, sugar, liquid glucose, cocoa butter, stabilizer (INS 412), "
        "flavouring substances.\n\nBest before 9 months from packaging.",
        "milk solids, sugar, liquid glucose, cocoa butter, stabilizer (e412), flavouring substances",
        {"wrap": 26, "width": 420},
    ),
    "no_header": (
        "Rice flour, urad dal, edible vegetable oil, salt, cumin seeds, asafoetida\n\nNet Wt 200 g\nMRP Rs. 45",
        "rice flour, urad dal, edible vegetable oil, salt, cumin seeds, asafoetida",
        {},
    ),
    "blurred": (
        "INGREDIENTS: Water, sugar, orange juice concentrate, citric acid, vitamin C, natural flavour.\n\n"
        "Allergen information: none",
        "water, sugar, orange juice concentrate, citric acid, vitamin c, natural flavour",
        {"blur": 0.8},
    ),
    "nutrition_only": (
        "NUTRITIONAL INFORMATION\nPer 100 g\nEnergy 245 kcal\nProtein 3.1 g\nTotal Fat 12 g\nSodium 410 mg",
        None,
        {},
    ),
    "blank": ("", None, {}),
}


def draw_label(text: str, fg="black", bg="white", wrap: int = 46, width: int = 720,
               size: int = 24, blur: float = 0.0) -> Image.Image:
    font = ImageFont.load_default(size=size)
    lines: list[str] = []
    for paragraph in text.split("\n"):
        lines.extend(textwrap.wrap(paragraph, wrap) or [""])
    line_height = int(size * 1.45)
    image = Image.new("RGB", (width, max(line_height * len(lines) + 60, 160)), bg)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((30, 30 + i * line_height), line, font=font, fill=fg)
    return image.filter(ImageFilter.GaussianBlur(blur)) if blur else image


def main() -> None:
    expected = {}
    for name, (text, truth, style) in LABELS.items():
        draw_label(text, **style).save(HERE / f"label_{name}.png", optimize=True)
        expected[f"label_{name}.png"] = truth
    (HERE / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print(f"wrote {len(expected)} images and expected.json to {HERE}")


if __name__ == "__main__":
    main()
