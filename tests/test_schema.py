"""Tests for the M0 schema check. Network tests are marked and can be skipped
with:  pytest -m "not network"
"""

import json

import pytest

from labellens.data.schema import NEEDED_COLUMNS, source_sql
from labellens.utils import RESULTS_DIR, load_config, write_result


def test_source_sql_applies_limit():
    assert "LIMIT 50" in source_sql("x.parquet", 50)
    assert "LIMIT" not in source_sql("x.parquet", None)


def test_config_has_required_keys():
    cfg = load_config("data.yaml")
    assert cfg["source"]["parquet_url"].endswith("food.parquet")
    assert cfg["filters"]["valid_nutriscore"] == ["a", "b", "c", "d", "e"]
    assert abs(cfg["split"]["train"] + cfg["split"]["val"] + cfg["split"]["test"] - 1.0) < 1e-9


def test_write_result_adds_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr("labellens.utils.RESULTS_DIR", tmp_path)
    path = write_result("x.json", {"value": 1}, config={"a": 2})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["value"] == 1
    assert set(record["_meta"]) == {"written_at", "git_commit", "config"}


def test_schema_json_matches_expectations():
    """Once M0 has been run, the committed schema must contain every needed column."""
    path = RESULTS_DIR / "schema.json"
    if not path.exists():
        pytest.skip("results/schema.json not written yet (run labellens.data.schema)")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["needed_columns_missing"] == []
    for col in NEEDED_COLUMNS:
        assert col in record["columns"]
