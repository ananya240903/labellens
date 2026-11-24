import random

import pytest

from labellens.data import augment as A
from labellens.data.clean import normalise

TEXT = (
    "Wheat flour (60%), sugar, palm oil, emulsifier (E322), raising agent (INS 500), "
    "salt, milk solids 2.5%, colour (E150d), flavouring"
)


def rng(seed=0):
    return random.Random(seed)


@pytest.mark.parametrize("fn", [fn for fn, _ in A.DEFAULT_PIPELINE])
def test_every_function_is_deterministic_and_returns_text(fn):
    a, b = fn(TEXT, rng(7)), fn(TEXT, rng(7))
    assert a == b
    assert isinstance(a, str) and len(a) > 0
    assert fn("", rng(1)) is not None  # empty input must not crash


def test_char_confusions_changes_some_but_not_most_characters():
    out = A.char_confusions(TEXT, rng(), rate=0.5)
    assert out != TEXT
    assert A.char_confusions(TEXT, rng(), rate=0.0) == TEXT


def test_drop_spaces_only_removes_spaces():
    out = A.drop_spaces(TEXT, rng(), rate=0.5)
    assert len(out) < len(TEXT)
    assert out.replace(" ", "") == TEXT.replace(" ", "")


def test_split_words_only_adds_spaces():
    out = A.split_words(TEXT, rng(), rate=0.3)
    assert len(out) > len(TEXT)
    assert out.replace(" ", "") == TEXT.replace(" ", "")


def test_break_lines_respects_width_and_keeps_content():
    out = A.break_lines(TEXT, rng(), width_range=(20, 20))
    assert "\n" in out
    assert all(len(line) <= 21 for line in out.split("\n"))  # 20 + optional hyphen
    assert out.replace("\n", "").replace("-", "") == TEXT.replace("-", "")


def test_drop_commas_reduces_commas():
    out = A.drop_commas(TEXT, rng(), rate=1.0)
    assert "," not in out
    assert A.drop_commas(TEXT, rng(), rate=0.0) == TEXT


def test_truncate_is_a_prefix():
    out = A.truncate(TEXT, rng(), min_keep=0.6)
    assert TEXT.startswith(out)
    assert len(out) >= int(len(TEXT) * 0.6)


def test_add_stray_text_keeps_original_and_adds_snippet():
    out = A.add_stray_text(TEXT, rng())
    assert TEXT in out
    assert any(s in out for s in A.STRAY_SNIPPETS)


def test_change_case_changes_only_case():
    assert A.change_case(TEXT, rng()).lower() == TEXT.lower()


def test_vary_additive_format_keeps_the_numbers():
    for seed in range(20):
        out = A.vary_additive_format(TEXT, rng(seed))
        for number in ("322", "500", "150d"):
            assert number in out


def test_additive_variants_are_undone_by_the_normaliser():
    # Any prefixed variant must normalise back to the same canonical form.
    prefixed = [(fn, p) for fn, p in [(A.vary_additive_format, 1.0)]]
    for seed in range(30):
        out = A.apply_noise("emulsifier (E322), salt, sugar", rng(seed), prefixed)
        assert normalise(out) in {"emulsifier (e322), salt, sugar", "emulsifier (322), salt, sugar"}


def test_vary_percent_format_keeps_the_numbers():
    out = A.vary_percent_format(TEXT, rng(3))
    assert "60" in out and ("2.5" in out or "2,5" in out)


def test_noise_many_is_reproducible_and_actually_noisy():
    texts = [TEXT] * 50
    a, b = A.noise_many(texts, seed=42), A.noise_many(texts, seed=42)
    assert a == b
    assert A.noise_many(texts, seed=43) != a
    changed = sum(x != TEXT for x in a)
    assert changed > 40  # nearly every string gets some corruption
