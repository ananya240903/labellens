"""The whole inference pipeline in one object, used by the API and the latency script.

    text  -> ingredient-section extractor -> normaliser -> model + occlusion -> response
    photo -> OCR -> (same)

Kept separate from the FastAPI code so it can be tested and timed without HTTP,
and so a fake model can be swapped in for fast tests.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from labellens.explain.occlusion import IngredientNotes, explain
from labellens.ocr.extract import Extraction, extract_from_text
from labellens.utils import REPO_ROOT

DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "encoder_aug"
NOVA = [1, 2, 3, 4]
NUTRISCORE = ["a", "b", "c", "d", "e"]


class Analyzer:
    def __init__(self, predictor, notes: IngredientNotes | None = None, engine: str = "rapidocr", scan_fn=None,
                 food_check=None):
        self.predictor = predictor
        self.notes = notes
        self.engine = engine
        self.food_check = food_check  # FoodTextCheck, or None to accept any text (tests)
        if scan_fn is None:
            from labellens.ocr.extract import scan as scan_fn
        self.scan_fn = scan_fn

    @classmethod
    def load(cls, model_dir: str | Path | None = None, engine: str | None = None) -> "Analyzer":
        """The production setup: ONNX encoder + taxonomy notes + RapidOCR.
        Paths and engine can be overridden with environment variables (Docker)."""
        from labellens.api.food_check import FoodTextCheck
        from labellens.models.onnx_predictor import OnnxPredictor

        model_dir = Path(model_dir or os.environ.get("LABELLENS_MODEL_DIR", DEFAULT_MODEL_DIR))
        engine = engine or os.environ.get("LABELLENS_OCR_ENGINE", "rapidocr")
        return cls(OnnxPredictor.load(model_dir), IngredientNotes.from_taxonomies(), engine,
                   food_check=FoodTextCheck.from_taxonomies())

    def warm_up(self) -> None:
        """Load the OCR models and run the encoder once, so the first real
        request is not slow."""
        from labellens.ocr.engines import get_engine

        get_engine(self.engine)
        self.analyze_text("sugar, wheat flour, salt")

    # --- requests -----------------------------------------------------------

    def analyze_text(self, text: str) -> dict:
        """Pasted text. No OCR quality gate: a person typed it, so even a
        one-word list ("milk") is taken at face value - but it must be food."""
        extraction = extract_from_text(text)
        if not extraction.ingredients:
            return {"status": "could_not_read", "reason": "no ingredient text found"}
        score, reason = self._food(extraction.ingredients, extraction.header_found)
        if reason:
            return {"status": "could_not_read", "reason": reason, "ingredients_text": extraction.ingredients,
                    "food_score": score}
        return {**self._predict(extraction.ingredients, timings={}), "food_score": score}

    def analyze_image(self, image) -> dict:
        start = time.perf_counter()
        extraction: Extraction = self.scan_fn(image, engine=self.engine)
        timings = {"ocr": _ms(start)}
        ocr = {"engine": extraction.engine, "confidence": extraction.ocr_confidence,
               "header_found": extraction.header_found}
        if extraction.status != "ok":
            return {"status": "could_not_read", "reason": extraction.reason, "ocr": ocr,
                    "ingredients_text": extraction.ingredients, "timings_ms": timings}
        # A sharp photo of anything with text passes the OCR gate; check it is food.
        score, reason = self._food(extraction.ingredients, extraction.header_found)
        if reason:
            return {"status": "could_not_read", "reason": reason, "ocr": ocr, "food_score": score,
                    "ingredients_text": extraction.ingredients, "timings_ms": timings}
        return {**self._predict(extraction.ingredients, timings), "ocr": ocr, "food_score": score}

    def _food(self, ingredients: str, header_found: bool) -> tuple[float | None, str | None]:
        if self.food_check is None:
            return None, None
        return self.food_check.check(ingredients, header_found)

    def _predict(self, ingredients: str, timings: dict) -> dict:
        start = time.perf_counter()
        proba, influences = explain(self.predictor.predict_proba, ingredients, self.notes)
        timings["model"] = _ms(start)
        result = {"status": "ok", "reason": None, "ingredients_text": ingredients,
                  "ingredients": [i.to_dict() for i in influences], "timings_ms": timings}
        if "nova" in proba:
            p = proba["nova"]
            result["nova"] = {"group": NOVA[int(p.argmax())], "confidence": float(p.max()),
                              "probabilities": {str(c): float(v) for c, v in zip(NOVA, p)}}
        if "nutriscore" in proba:
            p = proba["nutriscore"]
            result["nutriscore"] = {"grade": NUTRISCORE[int(p.argmax())], "confidence": float(p.max()),
                                    "probabilities": {c: float(v) for c, v in zip(NUTRISCORE, p)}}
        return result


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
