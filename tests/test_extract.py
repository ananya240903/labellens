"""Ingredient-section extractor and quality gate, on messy-text fixtures.
These are plain strings shaped like real OCR output, so they need no OCR engine."""

import pytest

from labellens.ocr.extract import extract_from_text, find_ingredient_section, join_lines

PEPSI = """INGREDIENTS: CARBONATED WATER, COLOUR (150d), ACIDITY REGULATORS (338,
330), SWEETENERS (955, 950), PRESERVATIVE (211), CAFFEINE (13mg/100g),
FLAVOUR (NATURAL FLAVOURING SUBSTANCES), STABILIZER (436).
NUTRITIONAL INFORMATION^
Serve size: 200 ml; 1.5 servings in this pack
Energy 0 kcal 0%
fssai LIC. NO. 10014064000435"""

MAYO = """Dr. Oetker FunFoods Veg Mayonnaise
Ingredients: Refined Soybean Oil, Water, Sugar, Milk Solids, Iodised Salt,
Lemon Juice, Emulsifiers and Stabilizers (INS 415, INS 1442), Acidity
Regulators (INS 260, INS 330), Antioxidant (INS 319), Preserva-
tives (INS 211, INS 202). Contains Milk.
Store in a cool, dry place. Refrigerate after opening.
Mfd by: Dr. Oetker India Pvt Ltd"""

OCR_TYPO_HEADER = "lNGREDlENTS - Wheat Flour (Atta), Sugar, Edible Vegetable Oil, Salt\nBest before 6 months"
NO_HEADER_LIST = "Rice grits, refined palmolein, sugar, spices and condiments, iodized salt\nNet Wt 55 g"
NUTRITION_ONLY = "NUTRITIONAL INFORMATION\nEnergy 245 kcal\nProtein 3.1 g\nTotal Fat 12 g\nSodium 410 mg"
ADDRESS_ONLY = "Customer care: 1800 123 4567\nFSSAI Lic. No. 10012345678901"
SINGLE = "Ingredients: Sugar"
HINDI = "सामग्री: Wheat flour, sugar, edible vegetable oil, iodised salt\nAllergen information: contains wheat"


def test_section_stops_at_next_header_and_drops_surrounding_text():
    section, found = find_ingredient_section(PEPSI)
    assert found
    assert section.startswith("CARBONATED WATER")
    assert section.endswith("STABILIZER (436)")
    assert "NUTRITIONAL" not in section and "fssai" not in section


def test_wrapped_and_hyphenated_lines_are_joined():
    section, _ = find_ingredient_section(MAYO)
    assert "Preservatives (INS 211, INS 202)" in section   # "Preserva-\ntives" rejoined
    assert "\n" not in section
    assert join_lines("carnau-\nba wax,\nsugar") == "carnauba wax, sugar"


def test_product_name_before_and_allergen_statement_after_are_removed():
    section, _ = find_ingredient_section(MAYO)
    assert "FunFoods" not in section
    assert "Contains Milk" not in section
    assert "Store in" not in section and "Mfd" not in section


def test_full_extraction_normalises_text():
    e = extract_from_text(MAYO, ocr_confidence=0.93, engine="paddle")
    assert e.status == "ok" and e.reason is None
    assert e.ingredients.startswith("refined soybean oil, water, sugar")
    assert "e415" in e.ingredients and "e1442" in e.ingredients   # INS numbers unified
    assert e.n_ingredients == 10
    assert e.to_dict()["engine"] == "paddle"


def test_header_misread_by_ocr_is_still_found():
    e = extract_from_text(OCR_TYPO_HEADER, 0.8)
    assert e.header_found and e.status == "ok"
    assert e.ingredients == "wheat flour (atta), sugar, edible vegetable oil, salt"


def test_hindi_header():
    e = extract_from_text(HINDI, 0.9)
    assert e.header_found and e.status == "ok"
    assert e.ingredients == "wheat flour, sugar, edible vegetable oil, iodised salt"


def test_fallback_without_header_accepts_text_that_looks_like_a_list():
    e = extract_from_text(NO_HEADER_LIST, 0.9)
    assert not e.header_found
    assert e.status == "ok"
    assert "net wt" not in e.ingredients


def test_single_ingredient_with_header_is_accepted():
    # Real single-ingredient staples: "INGREDIENT: Durum Wheat. Contains Wheat".
    e = extract_from_text("INGREDIENT: Durum Wheat. Contains Wheat\nNutritional information\nPer 100 g", 0.99)
    assert e.status == "ok" and e.ingredients == "durum wheat"
    assert extract_from_text("Ingredients: Sugar", 0.95).status == "ok"
    assert extract_from_text("Ingredients: a", 0.95).status == "could_not_read"
    # Without a header, the same short text is not trusted.
    assert extract_from_text("Durum Wheat", 0.99).status == "could_not_read"


@pytest.mark.parametrize("tail", [
    "Allergy Information : This product contains cashew nuts",
    "NUTRITIONAL\nUOM\nAPPROX. VALUES\nFACTS",
    "Nutrition\nFacts\n1 Serving per container",
    "CONTAINS FRUIT\nREADY TO SERVE FRUIT BEVERAGE.",
])
def test_section_ends_seen_on_real_labels(tail):
    e = extract_from_text(f"INGREDIENTS: Water, Apple Juice Concentrate, Iodized Salt, Vitamins (B3, B5).\n{tail}", 0.95)
    assert e.ingredients == "water, apple juice concentrate, iodized salt, vitamins (b3, b5)"


@pytest.mark.parametrize("text,confidence,expected_reason", [
    ("", 0.9, "no text"),
    (NUTRITION_ONLY, 0.9, "no text"),                       # header-less, cut at 'Nutritional'
    (ADDRESS_ONLY, 0.9, "no text"),
    (MAYO, 0.35, "confidence"),                             # OCR unsure
    ("Energy 245 12 3.1 410 mg 8 g 100 g 5%", 0.9, "numbers"),
    ("Tasty crunchy snack for the whole family", 0.9, "does not look like a list"),
])
def test_quality_gate_rejects_unusable_input(text, confidence, expected_reason):
    e = extract_from_text(text, confidence)
    assert e.status == "could_not_read"
    assert expected_reason in e.reason


def test_nutrition_table_without_a_heading_ends_the_list():
    text = ("Wheat Flour (Atta) (84.5%), Multigrain Flour Mixture (15.4%), Fenugreek\nSeed Powder.\n"
            "Contains Wheat, Oat, Soy.\nEnergy (kcal) 335, Carbohydrate (g) 71.6\nSodium (mg) 6.3\njssai")
    e = extract_from_text(text, 0.9)
    assert e.status == "ok"
    assert e.ingredients == "wheat flour (atta) (84.5%), multigrain flour mixture (15.4%), fenugreek seed powder"


@pytest.mark.parametrize("tail", ["Storein a cool dry place", "NUTRITIONALINFORMATION Energy", "BestBefore 6 months",
                                  "NetWt 200g", "% RDA per serve"])
def test_section_end_markers_survive_dropped_spaces(tail):
    e = extract_from_text(f"Ingredients: potato, palmolein, iodised salt. {tail}", 0.9)
    assert e.ingredients == "potato, palmolein, iodised salt"


def test_end_markers_do_not_fire_inside_ordinary_ingredients():
    # "stored", "keeping", "internet" etc. must not cut the list short.
    text = "Ingredients: restored milk, sugar, useful bacteria culture, salt"
    assert extract_from_text(text, 0.9).ingredients == "restored milk, sugar, useful bacteria culture, salt"


def test_section_confidence_uses_only_the_ingredient_lines():
    from labellens.ocr.engines import OcrLine
    from labellens.ocr.extract import locate_section, section_confidence

    lines = [
        OcrLine("Brand name", 0.20, (0, 0, 10, 5)),
        OcrLine("Ingredients: sugar, cocoa butter,", 0.95, (0, 6, 10, 11)),
        OcrLine("milk solids, emulsifier", 0.85, (0, 12, 10, 17)),
        OcrLine("Nutritional information", 0.10, (0, 18, 10, 23)),
        OcrLine("Energy 540 kcal", 0.10, (0, 24, 10, 29)),
    ]
    text = "\n".join(line.text for line in lines)
    start, end, found = locate_section(text)
    assert found and text[start:end].startswith("sugar")
    confidence = section_confidence(lines, start, end)
    assert 0.85 < confidence < 0.95          # only the two ingredient lines count
    assert section_confidence(lines, 0, 0) is None


def test_pasted_text_has_no_ocr_confidence():
    e = extract_from_text("sugar, palm oil, cocoa, emulsifier (soy lecithin)")
    assert e.status == "ok" and e.ocr_confidence is None


# --- cases found on the M5 tuning (dev) images ------------------------------


@pytest.mark.parametrize("tail", [
    "\nCommodity: Jaggery Powder\nNUTRITIONAL INFORMATION",
    "\nNUTRIENTS VALUE PER 1OOG APPROX. VALUES\nCARBOHYDRATES 0.68 G",
    ".\n(INS-INTERNATIONAL NUMBERING SYSTEM).\nNUTRITIONAL INFORMATION",
])
def test_section_ends_at_legends_footnotes_and_headingless_tables(tail):
    text = "INGREDIENTS: Urad Dal, Rice Flour,\nJeera, Hing, Oil & Salt" + tail
    assert find_ingredient_section(text)[0] == "Urad Dal, Rice Flour, Jeera, Hing, Oil & Salt"


def test_additive_codes_with_letters_for_digits_are_repaired():
    from labellens.ocr.extract import repair_ocr_slips

    assert repair_ocr_slips("FOOD COLOUR (INS 11O) AND AGENT (INS 90Oa)") == "FOOD COLOUR (INS 110) AND AGENT (INS 900a)"
    assert repair_ocr_slips("emulsifier (E-47l)") == "emulsifier (E-471)"
    assert repair_ocr_slips("Eoli sauce, Insoluble fibre") == "Eoli sauce, Insoluble fibre"   # words untouched
    assert extract_from_text("Ingredients: water, sugar, colour (INS 11O)").ingredients == "water, sugar, colour (e110)"


def test_footnote_marks_are_removed_from_the_list():
    text = 'INGREDIENTS: Rice Meal, Edible Vegetable Oil", *Seasoning (Salt, Spices)'
    assert find_ingredient_section(text)[0] == "Rice Meal, Edible Vegetable Oil, Seasoning (Salt, Spices)"


def test_commodity_line_after_or_before_the_list():
    after = "Ingredients: Organic\nEvaporated sugar cane juice\nCommodity: Jaggery Powder\nNUTRITIONAL INFORMATION"
    assert find_ingredient_section(after)[0] == "Organic Evaporated sugar cane juice"
    # Directly under the heading: keep what follows, drop only the label word.
    before = "Ingredients:\nCommodity: Sunflower Oil\nNUTRITIONAL INFORMATION"
    assert find_ingredient_section(before)[0] == "Sunflower Oil"


def test_line_starting_with_a_footnote_mark_does_not_end_the_list():
    # Regression: a rule that ended the list at ". *" cut real lists in half.
    text = "INGREDIENTS: Potato, Edible Vegetable Oil.\n*Seasoning (Sugar, Salt, Tomato Powder)\nNUTRITIONAL INFORMATION"
    assert find_ingredient_section(text)[0] == "Potato, Edible Vegetable Oil. Seasoning (Sugar, Salt, Tomato Powder)"
