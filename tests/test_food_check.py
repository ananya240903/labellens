"""The "is this an ingredient list at all?" check, which stops the app from
scoring slides, documents and other text the model was never trained on."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fakes import FakePredictor
from labellens.api.food_check import REASON, FoodTextCheck
from labellens.api.main import create_app
from labellens.api.service import Analyzer
from labellens.ocr.extract import extract_from_text

VOCAB = {"wheat flour", "sugar", "palm oil", "salt", "milk", "emulsifier", "beet", "tomato", "water", "cocoa"}
SLIDE = ("an ai-powered, mobile-first talent assessment platform that brings standardized sports evaluation to "
         "every corner of india, enabling athletes to showcase their potential, offline-ready video analysis, "
         "low-cost smartphones and low-bandwidth networks")
TAXONOMY = Path(__file__).resolve().parents[1] / "data" / "taxonomies" / "ingredients.txt"


@pytest.fixture()
def check():
    return FoodTextCheck(VOCAB)


def test_ingredient_list_scores_high(check):
    assert check.score("Wheat flour, sugar, palm oil, emulsifier (INS 322), salt") == 1.0


def test_plurals_additive_numbers_and_vitamins_count(check):
    assert check.score("beets, tomatoes, e150d, vitamin b12") == 1.0


def test_slide_text_is_rejected(check):
    score, reason = check.check(SLIDE)
    assert score == 0.0 and reason == REASON


def test_heading_lowers_the_bar(check):
    text = "sugar, xylo-blend 7, crunchy bits, flavour dust"   # 1 of 4 items known
    assert check.check(text)[1] == REASON
    assert check.check(text, header_found=True)[1] is None


def test_single_known_ingredient_is_fine(check):
    assert check.check("Milk")[1] is None


def fake_scan_of(text):
    return lambda image, engine="fake": extract_from_text(text, ocr_confidence=0.99, engine=engine)


def png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buf, format="PNG")
    return buf.getvalue()


def test_scan_of_a_slide_is_not_scored(check):
    analyzer = Analyzer(FakePredictor(), engine="fake", scan_fn=fake_scan_of(SLIDE), food_check=check)
    body = TestClient(create_app(analyzer)).post("/scan", files={"image": ("slide.png", png(), "image/png")}).json()
    assert body["status"] == "could_not_read" and body["reason"] == REASON
    assert body["nova"] is None and body["food_score"] == 0.0
    assert body["ingredients_text"]                       # the UI can show what was read


def test_typed_non_food_is_not_scored(check):
    analyzer = Analyzer(FakePredictor(), engine="fake", food_check=check)
    body = TestClient(create_app(analyzer)).post("/analyze", json={"text": "hello, how are you, see you soon"}).json()
    assert body["status"] == "could_not_read" and body["nova"] is None


def test_real_label_still_scored(check):
    analyzer = Analyzer(FakePredictor(), engine="fake", food_check=check)
    body = TestClient(create_app(analyzer)).post("/analyze", json={"text": "Sugar, cocoa, palm oil, milk"}).json()
    assert body["status"] == "ok" and body["food_score"] == 1.0


@pytest.mark.skipif(not TAXONOMY.exists(), reason="taxonomies not downloaded")
def test_real_vocabulary():
    real = FoodTextCheck.from_taxonomies()
    assert len(real.vocabulary) > 5000
    assert real.check("Refined wheat flour (maida), sugar, edible vegetable oil, raising agents (INS 500(ii))")[1] is None
    assert real.check(SLIDE)[1] == REASON
