"""Occlusion explainer tests (M6). The HANDOFF requirement: removing the
top-ranked ingredient lowers the predicted class probability."""

from pathlib import Path

import numpy as np
import pytest

from fakes import FakePredictor
from labellens.data.clean import split_ingredients
from labellens.explain.occlusion import IngredientNotes, explain, log_odds, occlusion, rank

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "encoder_aug"
TEXT = "sugar, wheat flour, emulsifier (e322), salt"


def predicted_prob(predictor, text: str, task: str = "nova", cls: int | None = None) -> tuple[int, float]:
    p = predictor.predict_proba([text])[task][0]
    cls = int(p.argmax()) if cls is None else cls
    return cls, float(p[cls])


def check_removing_top_lowers_probability(predictor, text: str, tol: float = 1e-3) -> None:
    """`tol`: a real model run on a batch of 1 instead of a padded batch differs
    by ~1e-5 in probability, which near p = 0.999 is a few hundredths in log-odds."""
    _, influences = explain(predictor.predict_proba, text)
    top = influences[0]
    assert top.influence is not None and top.influence > 0
    # Re-run independently of the explainer: the list without the top item.
    cls, before = predicted_prob(predictor, text)
    without = ", ".join(item for item in split_ingredients(text) if item != top.text)
    _, after = predicted_prob(predictor, without, cls=cls)
    assert after < before
    # The influence is the same drop measured in log-odds.
    assert float(log_odds(np.array(before)) - log_odds(np.array(after))) == pytest.approx(top.influence, abs=tol)


def test_removing_top_ranked_ingredient_lowers_probability_fake_model():
    check_removing_top_lowers_probability(FakePredictor(), TEXT)


def test_top_ingredient_is_the_marker():
    _, influences = explain(FakePredictor().predict_proba, TEXT)
    assert influences[0].text == "emulsifier (e322)"
    # Plain ingredients have no effect on the fake model's NOVA score.
    assert {i.text: round(i.influence, 6) for i in influences[1:]} == {"sugar": 0, "wheat flour": 0, "salt": 0}


def test_one_batch_with_full_text_first():
    fake = FakePredictor()
    occlusion(fake.predict_proba, TEXT)
    assert len(fake.calls) == 1
    batch = fake.calls[0]
    assert batch[0] == TEXT and len(batch) == 5
    assert batch[3] == "sugar, wheat flour, salt"


def test_nutriscore_influence_is_measured_too():
    _, influences = explain(FakePredictor().predict_proba, TEXT)
    by_text = {i.text: i for i in influences}
    # The fake predicts grade e because of "sugar" (0.8 -> 0.2 without it).
    assert by_text["sugar"].nutriscore_influence == pytest.approx(2 * np.log(4))
    assert by_text["salt"].nutriscore_influence == pytest.approx(0)


def test_brackets_stay_with_their_ingredient():
    _, influences = occlusion(FakePredictor().predict_proba, "biscuit (wheat flour, sugar), milk, salt")
    assert [i.text for i in influences] == ["biscuit (wheat flour, sugar)", "milk", "salt"]


def test_unclosed_bracket_from_ocr_does_not_swallow_the_list():
    # The label said "topping [sugar, colour (e102)], salt"; OCR dropped the "]".
    _, influences = occlusion(FakePredictor().predict_proba, "flour, topping [sugar, colour (e102), salt, emulsifier")
    assert [i.text for i in influences] == ["flour", "topping [sugar", "colour (e102)", "salt", "emulsifier"]
    # The default (used to build the dataset) is unchanged.
    assert split_ingredients("flour, topping [sugar, salt") == ["flour", "topping [sugar, salt"]


def test_stray_closer_does_not_close_a_different_bracket():
    # OCR lost both "]" after the topping and "(" before "mono-": the ")" at the
    # end must not pair with the "[".
    text = "topping [sugar, colour (e102)), milk, emulsifiers mono- and diglycerides, sodium acids), salt"
    items = split_ingredients(text, repair_brackets=True)
    assert items == ["topping [sugar", "colour (e102))", "milk", "emulsifiers mono- and diglycerides",
                     "sodium acids)", "salt"]
    # Properly nested lists are split exactly as before.
    nested = "biscuit [flour, fat (palm, shea)], salt"
    assert split_ingredients(nested, repair_brackets=True) == split_ingredients(nested) == ["biscuit [flour, fat (palm, shea)]", "salt"]


def test_single_ingredient_is_predicted_but_not_attributed():
    proba, influences = occlusion(FakePredictor().predict_proba, "milk")
    assert proba["nova"].shape == (4,)
    assert [(i.text, i.influence) for i in influences] == [("milk", None)]


def test_rank_puts_unmeasured_last():
    from labellens.explain.occlusion import Influence

    ranked = rank([Influence("a", None, None), Influence("b", 0.1, 0), Influence("c", 0.3, 0)])
    assert [i.text for i in ranked] == ["c", "b", "a"]


class FakeMarkers:
    def markers(self, text):
        return [("maltodextrin", 4, "maltodextrin")] if "maltodextrin" in text else []


def test_notes_for_additives_and_markers():
    notes = IngredientNotes({"e322": ("lecithins", ["emulsifier", "antioxidant"]), "e150": ("caramel", ["colour"])},
                            FakeMarkers())
    assert notes.note("emulsifier (e322)") == "e322: emulsifier, antioxidant (lecithins)"
    assert notes.note("colour (e150d)") == "e150: colour (caramel)"  # falls back to the parent code
    assert "NOVA 4" in notes.note("maltodextrin")
    assert notes.note("wheat flour") is None
    assert notes.note("fine 1000 g") is None  # numbers inside words are not e-numbers


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="trained model not present")
def test_removing_top_ranked_ingredient_lowers_probability_real_model():
    from labellens.models.onnx_predictor import OnnxPredictor

    predictor = OnnxPredictor.load(MODEL_DIR)
    check_removing_top_lowers_probability(
        predictor, "wheat flour, sugar, palm oil, maltodextrin, emulsifier (e471), flavouring, salt", tol=0.1)


@pytest.mark.skipif(not (MODEL_DIR.parents[1] / "data" / "taxonomies" / "additives.txt").exists(),
                    reason="taxonomies not downloaded")
def test_notes_from_real_taxonomies():
    notes = IngredientNotes.from_taxonomies()
    assert "emulsifier" in notes.note("emulsifier (e322)")
    assert notes.note("maltodextrin") is not None
    assert np.all([notes.note(x) is None for x in ["water", "rice"]])
