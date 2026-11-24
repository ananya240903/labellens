"""Evaluate any model on the three test conditions:

    clean  - held-out OFF test split, cleaned database text
    noisy  - the SAME test rows after synthetic OCR noise (fixed seed)
    india  - products sold in India (held out of training entirely)

Run (M2):  python -m labellens.eval.run_eval --models b0 b1 b1c b2
           python -m labellens.eval.run_eval --models b0 b1 b2 --limit 2000

Models implement  fit(texts, nova, nutriscore)  and  predict(texts).
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from labellens.data.augment import noise_many
from labellens.data.clean import normalise
from labellens.eval.metrics import (
    NOVA_CLASSES,
    NUTRISCORE_CLASSES,
    classification_metrics,
    expected_calibration_error,
    ordinal_metrics,
)
from labellens.utils import REPO_ROOT, load_config, write_result


def load_split(cfg: dict, name: str, limit: int | None = None) -> pd.DataFrame:
    path = REPO_ROOT / cfg["paths"]["splits_dir"] / f"{name}.parquet"
    df = pd.read_parquet(path, columns=["code", "text", "text_raw", "nova_group", "nutriscore_grade"])
    if limit:
        # Random (not head) so a smoke run still sees every class.
        df = df.sample(n=min(limit, len(df)), random_state=cfg["split"]["seed"]).reset_index(drop=True)
    return df


def make_noisy(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Noise is applied to the raw text, then the normal normaliser runs - the
    same order as production: photo -> OCR -> normalise -> model."""
    noisy = df.copy()
    noisy["text"] = [normalise(t) for t in noise_many(list(df["text_raw"]), seed)]
    return noisy


def load_eval_sets(cfg: dict, limit: int | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    test = load_split(cfg, "test", limit)
    india = load_split(cfg, "india", limit)
    noisy = make_noisy(test, cfg["eval"]["noise_seed"])
    sets = {"clean": test, "noisy": noisy, "india": india}

    # Describe the noised set so "noisy" is a measured quantity, not a vibe:
    # character error rate of noisy vs clean text on a sample.
    sample = np.random.default_rng(0).choice(len(test), size=min(2000, len(test)), replace=False)
    clean_s, noisy_s = test["text"].to_numpy()[sample], noisy["text"].to_numpy()[sample]
    edits = sum(Levenshtein.distance(a, b) for a, b in zip(clean_s, noisy_s))
    info = {
        "noise_seed": cfg["eval"]["noise_seed"],
        "noisy_text_sha256": hashlib.sha256("\n".join(noisy["text"]).encode("utf-8")).hexdigest(),
        "noisy_vs_clean_character_error_rate": edits / max(sum(len(a) for a in clean_s), 1),
        "share_of_rows_changed_by_noise": float(np.mean(test["text"].to_numpy() != noisy["text"].to_numpy())),
        "rows": {name: int(len(df)) for name, df in sets.items()},
    }
    return sets, info


def evaluate(model, sets: dict[str, pd.DataFrame]) -> dict:
    """Metrics for one fitted model on every eval set."""
    out = {}
    for set_name, df in sets.items():
        texts = list(df["text"])
        start = time.time()
        pred = model.predict(texts)
        seconds = time.time() - start
        result: dict = {"predict_ms_per_item": 1000 * seconds / max(len(texts), 1)}

        if pred.get("nova") is not None:
            result["nova"] = classification_metrics(df["nova_group"].to_numpy(), pred["nova"], NOVA_CLASSES)
        else:
            result["nova"] = None
        if pred.get("nutriscore") is not None:
            y = df["nutriscore_grade"].to_numpy()
            result["nutriscore"] = {
                **classification_metrics(y, pred["nutriscore"], NUTRISCORE_CLASSES),
                **ordinal_metrics(y, pred["nutriscore"], NUTRISCORE_CLASSES),
            }
        else:
            result["nutriscore"] = None

        # Calibration, for models that output probabilities.
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(texts)
            for task, truth_col, classes in (
                ("nova", "nova_group", NOVA_CLASSES),
                ("nutriscore", "nutriscore_grade", NUTRISCORE_CLASSES),
            ):
                p = proba.get(task)
                if p is None or result[task] is None:
                    continue
                predicted = np.asarray(classes)[p.argmax(axis=1)]
                result[task]["expected_calibration_error"] = expected_calibration_error(
                    p.max(axis=1), predicted == df[truth_col].to_numpy()
                )
        out[set_name] = result
    return out


def robustness_summary(per_set: dict) -> dict:
    """The headline robustness number: macro-F1 lost going from clean to noisy text."""
    summary = {}
    for task in ("nova", "nutriscore"):
        clean, noisy = per_set["clean"][task], per_set["noisy"][task]
        if clean is None or noisy is None:
            summary[task] = None
            continue
        summary[task] = {
            "clean_macro_f1": clean["macro_f1"],
            "noisy_macro_f1": noisy["macro_f1"],
            "drop_points": 100 * (clean["macro_f1"] - noisy["macro_f1"]),
        }
    return summary


def build_baseline(key: str):
    from labellens.models.baselines import MajorityBaseline, TfidfLogReg
    from labellens.models.rules import RuleBaseline

    if key == "b0":
        return MajorityBaseline()
    if key == "b1":
        return TfidfLogReg(analyzer="word")
    if key == "b1c":
        return TfidfLogReg(analyzer="char_wb")
    if key == "b2":
        return RuleBaseline()
    raise ValueError(f"unknown model '{key}'")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["b0", "b1", "b1c", "b2"])
    parser.add_argument("--limit", type=int, default=None, help="rows per split (train and eval)")
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    train = load_split(cfg, "train", args.limit)
    sets, eval_info = load_eval_sets(cfg, args.limit)
    print("Eval sets:", eval_info["rows"],
          f"| noisy CER {eval_info['noisy_vs_clean_character_error_rate']:.3f}")

    models_dir = REPO_ROOT / cfg["eval"]["models_dir"]
    models_dir.mkdir(exist_ok=True)
    results = {}
    for key in args.models:
        model = build_baseline(key)
        start = time.time()
        model.fit(list(train["text"]), train["nova_group"].to_numpy(), train["nutriscore_grade"].to_numpy())
        fit_seconds = time.time() - start
        per_set = evaluate(model, sets)
        results[key] = {
            "name": model.name,
            "fit_seconds": round(fit_seconds, 1),
            "robustness": robustness_summary(per_set),
            "sets": per_set,
        }
        if key == "b2":
            results[key]["rule_table"] = model.stats
            results[key]["nutriscore_note"] = (
                "not applicable: Nutri-Score is a formula over the nutrition table; "
                "no ingredient-text rule exists"
            )
        if key.startswith("b1") and not args.limit:
            # Saved for the real-photo comparison in M5.
            joblib.dump(model, models_dir / f"{key}_tfidf_logreg.joblib")

        for set_name, r in per_set.items():
            nova = f"{r['nova']['macro_f1']:.3f}" if r["nova"] else "  n/a"
            ns = f"{r['nutriscore']['macro_f1']:.3f}" if r["nutriscore"] else "  n/a"
            print(f"  {key:4s} {set_name:6s} NOVA macro-F1 {nova}   Nutri-Score macro-F1 {ns}")

    path = write_result(
        "baselines.json" if not args.limit else "baselines_smoke.json",
        {"limit": args.limit, "train_rows": int(len(train)), "eval": eval_info, "models": results},
        config=cfg,
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
