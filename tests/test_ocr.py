"""OCR tests.

* Interface tests (reading order, confidence, engine registry) need no engine.
* Image tests run each INSTALLED engine on the synthetic fixture labels and are
  skipped for engines that are not installed. They are slow (models load), so
  they carry the `ocr` marker:  pytest -m "not ocr"  skips them.
"""

import json
from pathlib import Path

import pytest
from rapidfuzz.distance import Levenshtein

from labellens.cli import main as cli_main
from labellens.ocr.engines import ENGINES, OcrLine, OcrResult, available_engines, get_engine, reading_order
from labellens.ocr.extract import scan

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
READABLE = sorted(name for name, truth in EXPECTED.items() if truth)
UNREADABLE = sorted(name for name, truth in EXPECTED.items() if not truth)
# Tesseract is exercised only if someone has installed it.
INSTALLED = available_engines()


def character_error_rate(truth: str, read: str) -> float:
    return Levenshtein.distance(truth, read) / max(len(truth), 1)


# --- no engine needed ------------------------------------------------------


def test_reading_order_sorts_rows_then_columns():
    lines = [
        OcrLine("third", 1.0, (0, 40, 50, 50)),
        OcrLine("second-right", 1.0, (60, 11, 120, 21)),   # same row as "first", slightly lower
        OcrLine("first", 1.0, (0, 10, 50, 20)),
    ]
    assert [l.text for l in reading_order(lines)] == ["first", "second-right", "third"]
    assert reading_order([]) == []


def test_result_text_and_length_weighted_confidence():
    result = OcrResult("x", [OcrLine("a" * 90, 1.0, (0, 0, 1, 1)), OcrLine("b" * 10, 0.0, (0, 2, 1, 3))])
    assert result.text == "a" * 90 + "\n" + "b" * 10
    assert result.confidence == pytest.approx(0.9)       # the long line dominates
    assert OcrResult("x").confidence == 0.0


def test_engine_registry():
    assert set(ENGINES) == {"paddle", "easyocr", "tesseract"}
    with pytest.raises(ValueError):
        get_engine("nope")


def test_fixture_set_is_complete():
    assert 5 <= len(EXPECTED) <= 10
    for name in EXPECTED:
        assert (FIXTURES / name).exists(), f"run tests/fixtures/make_fixtures.py ({name} missing)"


# --- image tests, per installed engine -------------------------------------


@pytest.mark.ocr
@pytest.mark.parametrize("engine", ["paddle", "easyocr"])
@pytest.mark.parametrize("name", READABLE)
def test_readable_fixture_is_extracted(engine, name):
    if engine not in INSTALLED:
        pytest.skip(f"{engine} not installed")
    extraction = scan(FIXTURES / name, engine=engine)
    assert extraction.status == "ok", extraction.reason
    # Clean synthetic text: allow a few character slips, not a different list.
    assert character_error_rate(EXPECTED[name], extraction.ingredients) < 0.10, extraction.ingredients
    assert extraction.engine == engine
    assert 0.6 <= extraction.ocr_confidence <= 1.0


@pytest.mark.ocr
@pytest.mark.parametrize("engine", ["paddle", "easyocr"])
@pytest.mark.parametrize("name", UNREADABLE)
def test_unreadable_fixture_is_rejected_not_guessed(engine, name):
    if engine not in INSTALLED:
        pytest.skip(f"{engine} not installed")
    extraction = scan(FIXTURES / name, engine=engine)
    assert extraction.status == "could_not_read"
    assert extraction.reason


@pytest.mark.ocr
def test_cli_scan_prints_ingredients_or_a_clear_failure(capsys):
    engine = "easyocr" if "easyocr" in INSTALLED else ("paddle" if "paddle" in INSTALLED else None)
    if engine is None:
        pytest.skip("no OCR engine installed")
    assert cli_main(["scan", str(FIXTURES / "label_clean.png"), "--engine", engine]) == 0
    assert "wheat flour" in capsys.readouterr().out
    assert cli_main(["scan", str(FIXTURES / "label_blank.png"), "--engine", engine]) == 2
    assert "Could not read label" in capsys.readouterr().out
