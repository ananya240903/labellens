import json

import numpy as np
import pandas as pd
import pytest

from labellens.data.split import brand_key, make_splits, stratified_subsample
from labellens.utils import REPO_ROOT, RESULTS_DIR, load_config


def synthetic(n=3000, n_brands=200, seed=0):
    r = np.random.default_rng(seed)
    brands = r.integers(0, n_brands, n)
    return pd.DataFrame({
        "code": [f"{i:08d}" for i in range(n)],
        "text": ["a, b, c"] * n,
        "nova_group": r.choice([1, 2, 3, 4], n, p=[0.15, 0.05, 0.25, 0.55]),
        "nutriscore_grade": r.choice(list("abcde"), n),
        "brands": [f"Brand {b}" for b in brands],
        "brands_tags": [[f"brand-{b}"] for b in brands],
        "is_india": r.random(n) < 0.05,
    })


CFG = {"split": {"seed": 42, "train": 0.8, "val": 0.1, "test": 0.1, "max_rows": 2000}}


def test_no_brand_in_two_splits():
    parts = make_splits(synthetic(), CFG)
    brands = {name: set(parts[name]["brand_key"]) for name in ("train", "val", "test")}
    assert not brands["train"] & brands["val"]
    assert not brands["train"] & brands["test"]
    assert not brands["val"] & brands["test"]


def test_no_product_in_two_splits_and_india_is_held_out():
    parts = make_splits(synthetic(), CFG)
    codes = [c for p in parts.values() for c in p["code"]]
    assert len(codes) == len(set(codes))
    assert parts["india"]["is_india"].all()
    for name in ("train", "val", "test"):
        assert not parts[name]["is_india"].any()


def test_split_sizes_roughly_80_10_10_and_subsampled():
    parts = make_splits(synthetic(), CFG)
    total = sum(len(parts[n]) for n in ("train", "val", "test"))
    assert abs(total - 2000) <= 20  # per-cell rounding
    assert 0.7 < len(parts["train"]) / total < 0.9
    assert 0.04 < len(parts["val"]) / total < 0.17
    assert 0.04 < len(parts["test"]) / total < 0.17


def test_split_is_reproducible():
    a, b = make_splits(synthetic(), CFG), make_splits(synthetic(), CFG)
    assert list(a["test"]["code"]) == list(b["test"]["code"])


def test_subsample_keeps_class_mix():
    df = synthetic(n=10000)
    sub = stratified_subsample(df, 2000, seed=1)
    full_share = df["nova_group"].value_counts(normalize=True)
    sub_share = sub["nova_group"].value_counts(normalize=True)
    assert (full_share - sub_share).abs().max() < 0.01


def test_brand_key():
    assert brand_key("1", ["xx:amul"], "Amul") == "amul"
    assert brand_key("1", [], "Land O Lakes, Land O'Lakes Inc.") == "land-o-lakes"
    assert brand_key("1", None, None) == "nobrand-1"
    assert brand_key("2", None, "  ") == "nobrand-2"
    assert brand_key("3", None, float("nan")) == "nobrand-3"  # pandas missing value


def test_real_splits_have_no_brand_overlap():
    """The same check on the actual files on disk, once they exist."""
    d = REPO_ROOT / load_config("data.yaml")["paths"]["splits_dir"]
    if not (d / "train.parquet").exists():
        pytest.skip("real splits not built yet")
    brands = {n: set(pd.read_parquet(d / f"{n}.parquet", columns=["brand_key"])["brand_key"])
              for n in ("train", "val", "test")}
    assert not brands["train"] & brands["val"]
    assert not brands["train"] & brands["test"]
    assert not brands["val"] & brands["test"]
    card = json.loads((RESULTS_DIR / "dataset_card.json").read_text(encoding="utf-8"))
    assert card["splits"]["train"]["rows"] == len(pd.read_parquet(d / "train.parquet", columns=["code"]))
