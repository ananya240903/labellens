"""UI tests: the plain-language helpers, and the Streamlit app clicked through
with Streamlit's AppTest. The app's HTTP calls go to the real FastAPI app with
the fake model (via its test client), so no server or model is needed."""

import sys
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import presentation as P  # noqa: E402

RESULT = {
    "status": "ok",
    "ingredients_text": "palm oil, sugar, topping [palm oil, colour (e102)], flavouring",
    "ingredients": [
        {"text": "flavouring", "influence": 0.9, "nutriscore_influence": 0,
         "note": "'flavouring' is a NOVA 4 ultra-processing marker in Open Food Facts' rules"},
        {"text": "palm oil", "influence": 0.2, "nutriscore_influence": 0, "note": None},
        {"text": "topping [palm oil", "influence": 0.1, "nutriscore_influence": 0, "note": None},
        {"text": "colour (e102)]", "influence": 0.05, "nutriscore_influence": 0,
         "note": "e102: colour (tartrazine)"},
        {"text": "sugar", "influence": -0.3, "nutriscore_influence": 0,
         "note": "'sugar' is a NOVA 3 processed-food marker in Open Food Facts' rules"},
        {"text": "palm oil", "influence": 0.0, "nutriscore_influence": 0, "note": None},
    ],
}


def test_plain_notes():
    assert P.plain_note("e322: antioxidant, emulsifier (lecithins)") == \
        "additive E322 (lecithins): antioxidant, emulsifier"
    assert P.plain_note("'flavour' is a NOVA 4 ultra-processing marker in Open Food Facts' rules") == \
        "contains 'flavour', a typical ultra-processed ingredient"
    assert P.plain_note(None) is None


def test_top_reasons_only_positive_and_in_rank_order():
    reasons = P.top_reasons(RESULT, k=3)
    assert [r["ingredient"] for r in reasons] == ["flavouring", "palm oil", "topping [palm oil"]
    assert "ultra-processed" in reasons[0]["why"]
    assert reasons[1]["why"] == "pushed the model towards this verdict"


def test_flagged_ingredients_from_taxonomy_notes():
    assert P.flagged_ingredients(RESULT) == ["flavouring", "E102 tartrazine"]  # sugar is NOVA 3: not flagged


def test_label_order_places_repeated_ingredients_separately():
    order = [i["text"] for i in P.label_order(RESULT)]
    # The second "palm oil" is the one inside the topping, after "topping [".
    assert order == ["palm oil", "sugar", "topping [palm oil", "palm oil", "colour (e102)]", "flavouring"]


def test_certainty_words():
    assert [P.certainty(c) for c in (0.95, 0.7, 0.4)] == ["very sure", "fairly sure", "unsure"]


def test_long_ingredient_is_shortened():
    assert P.shorten("x" * 100, 20).endswith("…") and len(P.shorten("x" * 100, 20)) == 20


# --- the app, clicked through ----------------------------------------------------

pytest.importorskip("streamlit")
pytest.importorskip("fastapi")


@pytest.fixture()
def app():
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from fakes import FakePredictor
    from labellens.api.main import create_app
    from labellens.api.service import Analyzer
    from test_api import fake_scan

    client = TestClient(create_app(Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan)))
    calls = []

    def post(url, timeout=None, **kwargs):
        path = urlsplit(url).path          # "http://localhost:8000/scan" -> "/scan"
        calls.append(path.strip("/"))
        return client.post(path, **kwargs)

    with mock.patch("requests.post", post):
        at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=30)
        at.calls = calls
        yield at


def click(at, label):
    """Choose an example pill (set through its widget key), or click a button."""
    if label in EXAMPLE_LABELS:
        at.session_state["example"] = label
    else:
        next(b for b in at.button if b.label == label).click()
    at.run()


EXAMPLE_LABELS = {"Brownie (photo)", "Curd", "Mustard oil", "Idli batter", "Chocolate milk"}


def page_text(at) -> str:
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


def test_page_loads_with_examples(app):
    app.run()
    assert not app.exception
    assert app.calls == []                      # nothing is analysed until someone asks
    assert "example" in app.session_state       # the example pills are on the page
    assert app.session_state["example"] is None


def test_text_example_shows_plain_language_verdict(app):
    app.run()
    click(app, "Chocolate milk")
    assert not app.exception
    text = page_text(app)
    assert "NOVA 4" in text and "Ultra-processed" in text
    assert "Nutri-Score" in text and "example: Chocolate milk" in text
    assert app.calls == ["analyze"]
    assert any(h.value == "Why" for h in app.subheader)


def test_photo_example_scans_once_and_offers_correction(app):
    app.run()
    click(app, "Brownie (photo)")
    assert not app.exception and app.calls == ["scan"]
    assert any("misread" in e.label for e in app.expander)
    app.run()                          # any later re-run must not send the photo again
    assert app.calls == ["scan"]


def test_switching_examples_analyses_each_once(app):
    app.run()
    click(app, "Curd")
    click(app, "Brownie (photo)")
    click(app, "Curd")
    assert app.calls == ["analyze", "scan", "analyze"]
    assert "example: Curd" in page_text(app)
    assert app.session_state["photo"] is None  # a text result does not show the old photo


def test_correcting_ocr_text_reanalyses_and_keeps_the_photo(app):
    app.run()
    click(app, "Brownie (photo)")
    form_area = next(t for t in app.text_area if t.label == "Ingredients as read from the photo")
    form_area.set_value("wheat flour, salt")
    next(b for b in app.button if b.label == "Re-analyse").click()
    app.run()
    assert not app.exception
    assert app.calls == ["scan", "analyze"]
    assert "your corrected text" in page_text(app)
    assert app.session_state["photo"] is not None


def test_api_down_shows_a_clear_error():
    from streamlit.testing.v1 import AppTest
    import requests

    def down(*args, **kwargs):
        raise requests.ConnectionError("refused")

    with mock.patch("requests.post", down):
        at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=30)
        at.run()
        click(at, "Curd")
    assert not at.exception
    assert any("Cannot reach the LabelLens service" in e.value for e in at.error)
