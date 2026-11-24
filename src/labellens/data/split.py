"""M1 step 3: India slice, stratified subsample, brand-grouped 80/10/10 split.

Why grouped by brand: one brand sells many near-identical products (same recipe,
different pack size or flavour). If they land in both train and test, the test
score measures memorisation. Grouping keeps each brand in exactly one split.

Why India is held out completely: it is the "does it transfer to local products"
test, so no India-sold product is used for training.

Run:  python -m labellens.data.split
      python -m labellens.data.split --limit 5000
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from labellens.utils import REPO_ROOT, load_config, write_result


def brand_key(code: str, brands_tags, brands: str | None) -> str:
    """Group id for the split.

    Uses OFF's normalised first brand tag when present, else the first name in
    the free-text brands field. Products with no brand each get their own group:
    with no brand information there is nothing to group them by.
    """
    if brands_tags is not None and len(brands_tags) > 0 and brands_tags[0]:
        return str(brands_tags[0]).split(":")[-1]
    # isinstance: pandas hands a missing brand over as NaN (a float).
    if isinstance(brands, str) and brands.strip():
        first = brands.split(",")[0].lower()
        return re.sub(r"[^a-z0-9]+", "-", first).strip("-") or f"nobrand-{code}"
    return f"nobrand-{code}"


def stratified_subsample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Proportional sample per NOVA x Nutri-Score cell, so the class mix of the
    subsample matches the full data."""
    if len(df) <= max_rows:
        return df
    frac = max_rows / len(df)
    parts = [
        cell.sample(n=max(1, round(len(cell) * frac)), random_state=seed)
        for _, cell in df.groupby(["nova_group", "nutriscore_grade"])
    ]
    return pd.concat(parts).sort_values("code").reset_index(drop=True)


def grouped_split(df: pd.DataFrame, train: float, val: float, seed: int) -> pd.Series:
    """Return a 'train'/'val'/'test' label per row; no group spans two splits.

    Fractions apply to groups' rows only approximately, because a brand cannot
    be divided.
    """
    groups = df["brand_key"].to_numpy()
    idx = np.arange(len(df))
    first = GroupShuffleSplit(n_splits=1, train_size=train, random_state=seed)
    train_idx, rest_idx = next(first.split(idx, groups=groups))
    # Split the remainder into val and test in proportion val : test.
    second = GroupShuffleSplit(n_splits=1, train_size=val / (1 - train), random_state=seed)
    val_rel, test_rel = next(second.split(rest_idx, groups=groups[rest_idx]))

    labels = np.empty(len(df), dtype=object)
    labels[train_idx] = "train"
    labels[rest_idx[val_rel]] = "val"
    labels[rest_idx[test_rel]] = "test"
    return pd.Series(labels, index=df.index)


def class_distribution(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "brands": int(df["brand_key"].nunique()),
        "nova": {str(k): int(v) for k, v in df["nova_group"].value_counts().sort_index().items()},
        "nutriscore": {str(k): int(v) for k, v in df["nutriscore_grade"].value_counts().sort_index().items()},
    }


def make_splits(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    s = cfg["split"]
    df = df.copy()
    df["brand_key"] = [
        brand_key(c, t, b) for c, t, b in zip(df["code"], df["brands_tags"], df["brands"])
    ]
    india = df[df["is_india"]].reset_index(drop=True)
    rest = df[~df["is_india"]].reset_index(drop=True)
    rest = stratified_subsample(rest, s["max_rows"], s["seed"])
    rest["split"] = grouped_split(rest, s["train"], s["val"], s["seed"])
    out = {name: rest[rest["split"] == name].drop(columns="split").reset_index(drop=True)
           for name in ("train", "val", "test")}
    out["india"] = india
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only split the first N rows")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    src = Path(args.input) if args.input else REPO_ROOT / cfg["paths"]["clean"]
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / cfg["paths"]["splits_dir"]
    if args.limit and not args.out_dir:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(src)
    if args.limit:
        df = df.head(args.limit)
    splits = make_splits(df, cfg)

    card = {"limit": args.limit, "input_rows": int(len(df)), "splits": {}}
    for name, part in splits.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        card["splits"][name] = class_distribution(part)
        print(f"  {name:6s} {len(part):>8,} rows  {part['brand_key'].nunique():>7,} brands")

    # Brands in the India slice that also appear in train: India is held out by
    # country, not by brand, so this overlap is expected and worth reporting.
    train_brands = set(splits["train"]["brand_key"])
    india_brands = set(splits["india"]["brand_key"])
    card["india_brands_also_in_train"] = len(india_brands & train_brands)
    card["india_rows_with_brand_in_train"] = int(splits["india"]["brand_key"].isin(train_brands).sum())

    path = write_result("dataset_card.json" if not args.limit else "dataset_card_smoke.json", card, config=cfg)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
