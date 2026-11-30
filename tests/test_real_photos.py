"""M5 evaluation logic, tested without OCR engines or trained models.

A fake scan function and tiny fake models stand in for the real ones, so these
tests check the bookkeeping: which rows are evaluated, which are excluded, and
how a rejected image is counted.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from labellens.eval import real_photos as R
from labellens.eval.metrics import wilson_interval


@dataclass
class FakeExtraction:
    status: str
    ingredients: str = ""
    reason: str | None = None
    ocr_confidence: float | None = 0.9


class KeywordModel:
    """NOVA 4 if the text mentions an emulsifier, else 1. Nutri-Score always 'c'."""

    name = "keyword"

    def predict(self, texts):
        return {
            "nova": np.array([4 if "emulsifier" in t else 1 for t in texts]),
            "nutriscore": np.array(["c"] * len(texts)),
        }


class NovaOnlyModel(KeywordModel):
    def predict(self, texts):
        return {**super().predict(texts), "nutriscore": None}


def write_sheet(tmp_path, rows) -> "Path":
    path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


SHEET = [
    {"file": "a.png", "usable": "yes", "source": "listing", "category": "snacks", "barcode": "8901111111111",
     "typed_ingredients": "Wheat Flour, Sugar, Emulsifier (E322)", "nova_draft": "4", "nova_reviewed_by_owner": "yes"},
    {"file": "b.png", "usable": "yes", "source": "photo-like", "category": "staples", "barcode": "08902222222222",
     "typed_ingredients": "Rice, Lentils, Salt", "nova_draft": "1", "nova_reviewed_by_owner": "yes"},
    {"file": "c.png", "usable": "yes", "source": "listing", "category": "staples", "barcode": "",
     "typed_ingredients": "Milk, Sugar, Emulsifier (E471)", "nova_draft": "3", "nova_reviewed_by_owner": "no"},
    {"file": "d.png", "usable": "no", "source": "listing", "category": "drinks", "barcode": "8904444444444",
     "typed_ingredients": "", "nova_draft": "", "nova_reviewed_by_owner": ""},
    {"file": "e.png", "usable": "yes", "source": "listing", "category": "drinks", "barcode": "8905555555555",
     "typed_ingredients": "Water, Sugar", "nova_draft": "", "nova_reviewed_by_owner": "no"},   # no label yet
]


# --- label sheet -----------------------------------------------------------


def test_normalise_barcode():
    assert R.normalise_barcode("08901234567890") == R.normalise_barcode(" 8901234567890 ") == "8901234567890"
    assert R.normalise_barcode("") is None
    assert R.normalise_barcode(float("nan")) is None      # empty CSV cell


def test_load_labels_keeps_only_usable_labelled_rows(tmp_path):
    df, info = R.load_labels(write_sheet(tmp_path, SHEET))
    assert df["file"].tolist() == ["a.png", "b.png", "c.png"]
    assert df["nova"].tolist() == [4, 1, 3]
    assert df["truth_text"][0] == "wheat flour, sugar, emulsifier (e322)"   # same normaliser as training
    assert df["barcode_key"].tolist()[:2] == ["8901111111111", "8902222222222"]
    assert pd.isna(df["barcode_key"][2])                        # empty cell = no barcode
    assert info["rows_in_sheet"] == 5 and info["rows_usable"] == 3
    assert info["rows_reviewed_by_owner"] == 2
    assert info["nova_label_column"] == "nova_draft"


def test_load_labels_prefers_nova_manual_and_rejects_bad_sheets(tmp_path):
    rows = [{"file": "a.png", "typed_ingredients": "rice, salt", "nova_manual": "1", "nova_draft": "4"}]
    df, info = R.load_labels(write_sheet(tmp_path, rows))
    assert df["nova"].tolist() == [1] and info["nova_label_column"] == "nova_manual"
    assert df["reviewed"].all()                 # the owner's own column counts as reviewed
    with pytest.raises(ValueError):
        R.load_labels(write_sheet(tmp_path, [{"file": "a.png", "nova_draft": "1"}]))


def test_result_status_needs_every_label_reviewed(tmp_path):
    df, _ = R.load_labels(write_sheet(tmp_path, SHEET))
    assert R.result_status(df, None)[0] == "provisional"
    assert R.result_status(df, None)[2] == "real_photos_provisional.json"
    assert R.result_status(df[df["reviewed"]], None)[2] == "real_photos.json"
    assert R.result_status(df[df["reviewed"]], 5)[2] == "real_photos_smoke.json"   # a smoke run is never final
    # Tuning images never produce the headline file.
    assert R.result_status(df[df["reviewed"]], None, "dev")[2] == "real_photos_dev.json"
    assert R.result_status(df[df["reviewed"]], None, "all")[2] == "real_photos_all.json"


def test_assign_subset_is_stable_and_roughly_proportional():
    names = [f"product-{i}.png" for i in range(2000)]
    subsets = [R.assign_subset(n) for n in names]
    assert subsets == [R.assign_subset(n) for n in names]              # same answer every time
    assert 0.30 < subsets.count("dev") / len(names) < 0.40             # about DEV_PERCENT
    assert R.assign_subset("x.png", dev_percent=0) == "test" and R.assign_subset("x.png", dev_percent=100) == "dev"


# --- barcode exclusion -----------------------------------------------------


def test_exclude_seen_drops_train_and_val_but_not_test(tmp_path):
    df, _ = R.load_labels(write_sheet(tmp_path, SHEET))
    splits = {"train": {"8901111111111"}, "val": set(), "test": {"8902222222222"}, "india": set()}
    kept, info = R.exclude_seen(df, splits)
    assert kept["file"].tolist() == ["b.png", "c.png"]     # a.png was trained on
    assert info["rows_excluded"] == 1 and info["excluded_files"] == ["a.png"]
    assert info["rows_found_in_split"]["test"] == 1         # reported, but kept
    assert info["rows_without_barcode_not_checkable"] == 1


def test_row_without_barcode_is_never_excluded(tmp_path):
    # Regression: a missing barcode is NaN, and NaN leaked into the split's set
    # used to "match" every label row that had no barcode.
    df, _ = R.load_labels(write_sheet(tmp_path, SHEET))
    kept, info = R.exclude_seen(df, {"train": {float("nan"), df["barcode_key"][2]}, "val": set()})
    assert kept["file"].tolist() == ["a.png", "b.png", "c.png"] and info["rows_excluded"] == 0


def test_split_barcodes_ignores_missing_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    for name in R.ALL_SPLITS:
        pd.DataFrame({"code": ["0008901111111111", None]}).to_parquet(tmp_path / f"{name}.parquet")
    assert R.split_barcodes({"paths": {"splits_dir": "."}})["train"] == {"8901111111111"}


def test_lookup_nutriscore_by_barcode(tmp_path):
    cache = tmp_path / "cache.parquet"
    pd.DataFrame({"code": ["0008901111111111", "8902222222222", "8903333333333"],
                  "nutriscore_grade": ["d", "unknown", "a"]}).to_parquet(cache)
    assert R.lookup_nutriscore(["8901111111111", "8902222222222"], cache) == {"8901111111111": "d"}
    assert R.lookup_nutriscore([], cache) == {}
    df, _ = R.load_labels(write_sheet(tmp_path, SHEET))
    grades = R.add_nutriscore(df, cache)["nutriscore"]
    assert grades[0] == "d" and grades[1:].isna().all()


# --- scoring ---------------------------------------------------------------


def test_character_error_rate():
    assert R.character_error_rate("sugar, salt", "sugar, salt") == 0.0
    assert R.character_error_rate("sugar", "sugor") == pytest.approx(0.2)
    assert R.character_error_rate(R.without_spaces("carbonated water"), R.without_spaces("carbonatedwater")) == 0.0


def test_score_counts_no_answer_as_wrong():
    result = R.score([4, 4, 1, 1], [4, None, 1, 4], [1, 2, 3, 4])
    assert result["answered"] == 3 and result["coverage"] == pytest.approx(0.75)
    assert result["end_to_end_accuracy"] == pytest.approx(0.5)             # 2 right of 4
    assert result["on_answered"]["accuracy"] == pytest.approx(2 / 3)       # 2 right of 3 answered
    low, high = result["end_to_end_accuracy_ci95"]
    assert low < 0.5 < high
    assert R.score([4, 1], [None, None], [1, 2, 3, 4])["on_answered"] is None


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(10, 10)
    assert high == 1.0 and 0.6 < low < 0.8          # 10/10 does not prove 100%
    wide, narrow = wilson_interval(8, 10), wilson_interval(800, 1000)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


# --- end to end with fakes -------------------------------------------------


def fake_scan(path, engine):
    """a.png is read with one wrong letter, b.png perfectly, c.png is rejected."""
    texts = {"a.png": "wheat flour, sugar, emulsifler (e322)", "b.png": "rice, lentils, salt"}
    if path.name in texts:
        return FakeExtraction("ok", texts[path.name])
    return FakeExtraction("could_not_read", reason="OCR confidence 0.31 is below 0.6", ocr_confidence=0.31)


def prepared(tmp_path):
    df, _ = R.load_labels(write_sheet(tmp_path, SHEET))
    df["nutriscore"] = ["c", "a", None]
    images = {name: tmp_path / name for name in ("a.png", "b.png", "c.png")}
    return df, images


def test_evaluate_labels_end_to_end(tmp_path):
    df, images = prepared(tmp_path)
    payload, details = R.evaluate_labels(df, images, ["fake"], {"kw": KeywordModel()}, scan_fn=fake_scan)

    ocr = payload["ocr"]["fake"]
    assert ocr["accepted"] == 2 and ocr["acceptance_rate"] == pytest.approx(2 / 3)
    assert ocr["rejection_reasons"] == {"OCR confidence 0.31 is below 0.6": 1}
    assert 0 < ocr["character_error_rate_on_accepted"]["mean"] < 0.05

    model = payload["models"]["kw"]
    # Typed text: a -> 4 (right), b -> 1 (right), c -> 4 but the label says 3.
    assert model["typed"]["nova"]["end_to_end_accuracy"] == pytest.approx(2 / 3)
    # OCR: the misread "emulsifler" flips a.png to 1 (wrong); c.png is unanswered.
    e2e = model["ocr"]["fake"]
    assert e2e["nova"]["answered"] == 2
    assert e2e["nova"]["end_to_end_accuracy"] == pytest.approx(1 / 3)
    assert e2e["nova_prediction_agrees_with_typed"] == pytest.approx(0.5)
    assert e2e["nova_by_source"]["photo-like"] == {"n": 1, "end_to_end_accuracy": 1.0,
                                                   "end_to_end_accuracy_ci95": wilson_interval(1, 1)}
    # Nutri-Score is scored only on the two rows that have a grade.
    assert model["typed"]["nutriscore"]["n"] == 2
    assert model["typed"]["nutriscore"]["end_to_end_accuracy"] == pytest.approx(0.5)

    assert details["kw_ocr_fake"].tolist()[:2] == [1, 1] and pd.isna(details["kw_ocr_fake"][2])
    assert details["fake_status"].tolist() == ["ok", "ok", "could_not_read"]


def test_model_without_nutriscore_and_missing_image(tmp_path):
    df, images = prepared(tmp_path)
    del images["b.png"]
    payload, _ = R.evaluate_labels(df, images, ["fake"], {"rules": NovaOnlyModel()}, scan_fn=fake_scan)
    assert payload["models"]["rules"]["typed"]["nutriscore"] is None
    assert payload["evaluated"]["images_missing"] == 1
    assert payload["ocr"]["fake"]["rejection_reasons"]["image file not found"] == 1
    assert payload["ocr"]["fake"]["accepted"] == 1


@pytest.mark.ocr
def test_fixture_images_with_the_real_default_engine(tmp_path):
    """The whole path on the synthetic fixture labels, as HANDOFF asks."""
    from labellens.ocr.engines import available_engines

    if "rapidocr" not in available_engines():
        pytest.skip("rapidocr not installed")
    import json
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures"
    expected = json.loads((fixtures / "expected.json").read_text(encoding="utf-8"))
    rows = [{"file": name, "usable": "yes", "typed_ingredients": truth, "nova_manual": "4"}
            for name, truth in expected.items() if truth]
    df, _ = R.load_labels(write_sheet(tmp_path, rows))
    df["nutriscore"] = None
    payload, _ = R.evaluate_labels(df, R.find_images(fixtures), ["rapidocr"], {"kw": KeywordModel()})
    assert payload["ocr"]["rapidocr"]["accepted"] == len(rows)
    assert payload["ocr"]["rapidocr"]["character_error_rate_on_accepted"]["median"] < 0.10
