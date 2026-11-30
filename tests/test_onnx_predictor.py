"""The serving predictor (ONNX + standalone tokenizer) must match the PyTorch
checkpoint it was exported from. Skipped when the trained model is not present."""

from pathlib import Path

import numpy as np
import pytest

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "encoder_aug"
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="trained model not present")

TEXTS = [
    "wheat flour, water, yeast, salt",
    "sugar, palm oil, cocoa, emulsifier (e322), flavouring, skimmed milk powder",
    "milk",
    "water, sugar, " + "citric acid, " * 120,  # longer than 256 tokens: truncation must match
    "rice",
    "potato, palmolein, iodised salt, maltodextrin, flavour enhancer (e631), colour (e150d)",
]


@pytest.fixture(scope="module")
def onnx_predictor():
    from labellens.models.onnx_predictor import OnnxPredictor

    return OnnxPredictor.load(MODEL_DIR)


def test_tokenizer_matches_transformers(onnx_predictor):
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
    for text in TEXTS:
        expected = hf(text, truncation=True, max_length=256)["input_ids"]
        assert onnx_predictor.tokenizer.encode(text).ids == expected


def test_matches_pytorch(onnx_predictor):
    torch = pytest.importorskip("torch")
    from labellens.models.encoder import EncoderPredictor

    reference = EncoderPredictor.load(MODEL_DIR, device=torch.device("cpu")).predict_proba(TEXTS)
    served = onnx_predictor.predict_proba(TEXTS)
    for task in ("nova", "nutriscore"):
        assert np.abs(reference[task] - served[task]).max() < 1e-3
        assert (reference[task].argmax(1) == served[task].argmax(1)).all()


def test_batching_does_not_change_results(onnx_predictor):
    one_by_one = np.vstack([onnx_predictor.predict_proba([t])["nova"] for t in TEXTS])
    batched = onnx_predictor.predict_proba(TEXTS)["nova"]
    np.testing.assert_allclose(one_by_one, batched, atol=1e-4)
