import pandas as pd
import pytest

from labellens.data.clean import (
    ascii_letter_ratio,
    clean_frame,
    dedup_key,
    normalise,
    pick_english,
    split_ingredients,
)


@pytest.mark.parametrize("raw", ["E322", "E-322", "E 322", "e322", "INS 322", "INS-322", "ins322", "INS  322"])
def test_additive_forms_unify(raw):
    assert normalise(f"sugar, emulsifier ({raw}), salt") == "sugar, emulsifier (e322), salt"


def test_additive_with_letter_suffix():
    assert "e150d" in normalise("Colour (INS 150d)")
    assert "e471" in normalise("emulsifier E-471")


def test_additive_regex_does_not_touch_words():
    # "fine 100" and "vitamine 200" must not become e-numbers.
    assert normalise("fine 100 mesh flour, rice 200g") == "fine 100 mesh flour, rice 200g"


def test_normalise_case_whitespace_prefix_html():
    raw = 'INGREDIENTS:  WHEAT flour,\n <span class="allergen">MILK</span> solids ,  _soy_ lecithin.'
    assert normalise(raw) == "wheat flour, milk solids, soy lecithin"


def test_normalise_is_idempotent():
    raw = "Ingredients: Sugar, Palm Oil (INS 319), E-330 , Salt."
    once = normalise(raw)
    assert normalise(once) == once


def test_split_ingredients_respects_brackets():
    text = "sugar, seasoning (salt, spice [chilli, cumin]), oil; water"
    assert split_ingredients(text) == ["sugar", "seasoning (salt, spice [chilli, cumin])", "oil", "water"]


def test_split_ingredients_unbalanced_bracket_does_not_crash():
    assert split_ingredients("a), b, c") == ["a)", "b", "c"]


def test_dedup_key_ignores_punctuation_and_percentages():
    assert dedup_key("sugar (12%), salt, oil") == dedup_key("sugar 12.5 %; salt; oil")
    assert dedup_key("sugar, salt, oil") != dedup_key("sugar, salt, water")


def test_ascii_letter_ratio():
    assert ascii_letter_ratio("sugar, salt") == 1.0
    assert ascii_letter_ratio("चीनी, नमक") == 0.0
    assert ascii_letter_ratio("1234") == 0.0


def test_pick_english():
    assert pick_english("sugar", "sucre", "fr") == "sugar"
    assert pick_english(None, "sugar", "en") == "sugar"
    assert pick_english(None, "sucre", "fr") is None
    assert pick_english("  ", None, "en") is None


def test_language_filter_keeps_english_and_drops_foreign():
    from labellens.data.clean import is_confidently_foreign

    assert not is_confidently_foreign("wheat flour, sugar, palm oil, salt, emulsifier (soy lecithin), flavouring")
    assert not is_confidently_foreign("refined wheat flour (maida), sugar, edible vegetable oil, milk solids, iodised salt")
    assert is_confidently_foreign("farine de blé, sucre, huile de palme, sel, émulsifiant (lécithine de soja), arôme")
    assert is_confidently_foreign("weizenmehl, zucker, palmöl, salz, emulgator (sojalecithin), aroma, wasser")


def _row(code, en, nova=4, ns="d", main=None, lang="en"):
    return {
        "code": code, "ingredients_text_en": en, "ingredients_text_main": main, "lang": lang,
        "nova_group": nova, "nutriscore_grade": ns, "brands": "B", "brands_tags": ["b"],
        "countries_tags": [], "categories_tags": [], "labels_tags": [], "additives_tags": [],
        "product_name": "p", "is_india": False,
    }


def test_clean_frame_filters_and_dedupes():
    df = pd.DataFrame([
        _row("1", "Sugar, salt, oil"),
        _row("2", "SUGAR; SALT; OIL."),          # near-duplicate of 1
        _row("3", "sugar, salt"),                 # < 3 ingredients
        _row("4", None, main="sucre, sel, huile", lang="fr"),  # no English text
        _row("5", "चीनी, नमक, तेल"),               # not Latin script
        _row("6", "wheat flour, water, yeast", nova=3, ns="b"),
    ])
    clean, report = clean_frame(df)
    assert list(clean["code"]) == ["1", "6"]
    assert clean.loc[0, "text"] == "sugar, salt, oil"
    assert report["steps"]["input"] == 6
    assert report["steps"]["after_near_duplicate_removal"] == 2
    assert report["duplicate_label_conflicts"]["duplicate_groups"] == 1
