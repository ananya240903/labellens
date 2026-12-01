"""Zero-shot LLM baseline tests (M7). A fake provider stands in for the LLM,
so these run offline; the real model is exercised by the --limit smoke run."""

import json

import numpy as np
import pandas as pd
import pytest

from labellens.models import llm_zero_shot as L


class FakeProvider:
    name = "fake"
    model = "fake-1b"
    think = False

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.calls = []

    def complete(self, system, user):
        self.calls.append(user)
        for key, reply in self.replies.items():
            if key in user:
                return reply
        return json.dumps({"nova": 4, "nutriscore": "e"})


@pytest.mark.parametrize("reply, expected", [
    ('{"nova": 3, "nutriscore": "C"}', (3, "c")),
    ('{"nova": "2", "nutriscore": "a"}', (2, "a")),
    ('{"nova": 5, "nutriscore": "f"}', (None, None)),   # out of range
    ('{"nova": 4}', (4, None)),                          # missing field
    ("not json", (None, None)),
    ("[1, 2]", (None, None)),
])
def test_parse_answer(reply, expected):
    assert L.parse_answer(reply) == expected


def test_answers_are_cached(tmp_path):
    provider = FakeProvider()
    model = L.LlmZeroShot(provider, cache_dir=tmp_path)
    first = model.predict(["sugar, salt", "rice"], progress_every=0)
    second = model.predict(["sugar, salt", "rice"], progress_every=0)
    assert len(provider.calls) == 2          # the second pass came from disk
    assert list(first["nova"]) == list(second["nova"]) == [4, 4]
    assert model.calls == 2


def test_failed_calls_are_not_cached(tmp_path):
    class Broken(FakeProvider):
        def complete(self, system, user):
            self.calls.append(user)
            raise OSError("connection refused")

    provider = Broken()
    model = L.LlmZeroShot(provider, cache_dir=tmp_path)
    pred = model.predict(["rice"], progress_every=0)
    assert pred["nova"][0] is None
    model.predict(["rice"], progress_every=0)
    assert len(provider.calls) == 2           # retried, not served from a cached failure


def test_prompt_change_invalidates_cache(tmp_path, monkeypatch):
    provider = FakeProvider()
    model = L.LlmZeroShot(provider, cache_dir=tmp_path)
    model.predict(["rice"], progress_every=0)
    monkeypatch.setattr(L, "SYSTEM_PROMPT", L.SYSTEM_PROMPT + "\nBe brief.")
    model.predict(["rice"], progress_every=0)
    assert len(provider.calls) == 2


def test_subset_quotas_and_reproducibility():
    test = pd.DataFrame({"nova_group": [1] * 200 + [2] * 40 + [3] * 300 + [4] * 2000})
    a = L.make_subset(test, seed=42)
    b = L.make_subset(test, seed=42)
    assert len(a) == 500
    assert a.index.equals(b.index)
    counts = a["nova_group"].value_counts().to_dict()
    # NOVA 2 has only 40 rows: all are taken and NOVA 4 fills the gap.
    assert counts == {1: 125, 2: 40, 3: 125, 4: 210}


def test_score_counts_unanswered_as_wrong():
    truth = [4, 4, 3, 1]
    result = L.score(truth, [4, None, 3, 1], L.NOVA_CLASSES, "nova", n_boot=50)
    assert result["coverage"] == 0.75
    assert result["accuracy"] == 0.75
    lo, hi = result["macro_f1_ci95"]
    assert 0 <= lo <= hi <= 1


def test_score_ordinal_on_answered_only():
    result = L.score(["a", "e", "c"], ["b", None, "c"], L.NUTRISCORE_CLASSES, "nutriscore", ordinal=True, n_boot=20)
    assert result["within_one_grade_accuracy_on_answered"] == 1.0
    assert result["mean_absolute_grade_error_on_answered"] == 0.5


def test_score_accepts_numpy_predictions():
    result = L.score(np.array([1, 2]), list(np.array([1, 2])), L.NOVA_CLASSES, "nova", n_boot=10)
    assert result["accuracy"] == 1.0


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LABELLENS_LLM_PROVIDER", "nope")
    with pytest.raises(SystemExit):
        L.provider_from_env()
