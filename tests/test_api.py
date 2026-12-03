"""API tests (M6): request/response schemas and error handling, with a fake
model and a fake OCR so they run in a second."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fakes import FakePredictor  # noqa: E402
from labellens.api.main import create_app  # noqa: E402
from labellens.api.service import Analyzer  # noqa: E402
from labellens.ocr.extract import extract_from_text  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "encoder_aug"


def fake_scan(image, engine="fake"):
    """Pretend OCR: a mostly-white image is unreadable, anything else reads as a biscuit label."""
    if np.asarray(image.convert("L")).mean() > 250:
        return extract_from_text("", ocr_confidence=0.0, engine=engine)
    return extract_from_text("INGREDIENTS: Wheat flour, Sugar, Emulsifier (INS 322), Salt.\nNutrition information",
                             ocr_confidence=0.91, engine=engine)


@pytest.fixture()
def client():
    app = create_app(Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan))
    with TestClient(app) as c:
        yield c


def png_bytes(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "fake keyword model", "ocr_engine": "fake", "ask_available": False}


def test_analyze_returns_verdict_and_ranked_ingredients(client):
    r = client.post("/analyze", json={"text": "Ingredients: Sugar, Wheat Flour, Emulsifier (INS 322), Salt"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ingredients_text"] == "sugar, wheat flour, emulsifier (e322), salt"  # normalised
    assert body["nova"]["group"] == 4
    assert sum(body["nova"]["probabilities"].values()) == pytest.approx(1)
    assert body["nutriscore"]["grade"] == "e"
    assert body["ingredients"][0]["text"] == "emulsifier (e322)"
    assert body["ocr"] is None
    assert "not dietary or medical advice" in body["disclaimer"]
    assert "model" in body["timings_ms"]


def test_analyze_finds_section_in_whole_label(client):
    r = client.post("/analyze", json={"text": "Net wt 100 g\nINGREDIENTS: rice, salt\nNutrition information per 100 g"})
    assert r.json()["ingredients_text"] == "rice, salt"


def test_analyze_single_ingredient_is_accepted(client):
    body = client.post("/analyze", json={"text": "milk"}).json()
    assert body["status"] == "ok"
    assert body["ingredients"] == [{"text": "milk", "influence": None, "nutriscore_influence": None, "note": None}]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "x" * 5001}, {"words": "sugar"}])
def test_analyze_rejects_bad_requests(client, payload):
    assert client.post("/analyze", json=payload).status_code == 422


def test_analyze_blank_text_could_not_read(client):
    body = client.post("/analyze", json={"text": "   "}).json()
    assert body["status"] == "could_not_read"
    assert body["nova"] is None


def test_scan_reads_photo(client):
    r = client.post("/scan", files={"image": ("label.png", png_bytes("gray"), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ocr"] == {"engine": "fake", "confidence": 0.91, "header_found": True}
    assert body["ingredients_text"] == "wheat flour, sugar, emulsifier (e322), salt"
    assert body["nova"]["group"] == 4
    assert set(body["timings_ms"]) == {"ocr", "model"}


def test_scan_unreadable_photo_asks_for_retake(client):
    body = client.post("/scan", files={"image": ("blank.png", png_bytes("white"), "image/png")}).json()
    assert body["status"] == "could_not_read"
    assert body["reason"]
    assert body["nova"] is None and body["ingredients"] == []


def test_scan_rejects_non_image(client):
    r = client.post("/scan", files={"image": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_scan_requires_file(client):
    assert client.post("/scan").status_code == 422


def test_scan_applies_exif_rotation(client):
    seen = {}

    def recording_scan(image, engine):
        seen["size"] = image.size
        return fake_scan(image, engine)

    client.app.state.analyzer.scan_fn = recording_scan
    img = Image.new("RGB", (40, 20), "gray")
    exif = img.getexif()
    exif[0x0112] = 6  # orientation: rotate 90 degrees, as phones store portrait shots
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    client.post("/scan", files={"image": ("phone.jpg", buf.getvalue(), "image/jpeg")})
    assert seen["size"] == (20, 40)


def test_serves_the_built_web_app_without_hiding_the_api(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<!doctype html><title>LabelLens</title>", encoding="utf-8")
    monkeypatch.setenv("LABELLENS_FRONTEND_DIR", str(tmp_path))
    app = create_app(Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan))
    with TestClient(app) as c:
        assert "<title>LabelLens</title>" in c.get("/").text
        assert c.get("/health").json()["status"] == "ok"        # API routes still win
        assert c.post("/analyze", json={"text": "sugar"}).status_code == 200


def test_no_web_app_when_not_built(tmp_path, monkeypatch):
    monkeypatch.setenv("LABELLENS_FRONTEND_DIR", str(tmp_path))  # empty: nothing built
    app = create_app(Analyzer(FakePredictor(), notes=None, engine="fake", scan_fn=fake_scan))
    with TestClient(app) as c:
        assert c.get("/").status_code == 404


@pytest.mark.ocr
@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="trained model not present")
def test_real_pipeline_on_fixture_photo():
    """The production setup end to end: RapidOCR + ONNX encoder + taxonomy notes."""
    analyzer = Analyzer.load(MODEL_DIR)
    with TestClient(create_app(analyzer)) as c:
        with open(FIXTURES / "label_clean.png", "rb") as f:
            body = c.post("/scan", files={"image": ("label_clean.png", f.read(), "image/png")}).json()
    assert body["status"] == "ok", body
    assert body["nova"]["group"] in (1, 2, 3, 4)
    assert body["ingredients"] and body["ingredients"][0]["influence"] is not None
