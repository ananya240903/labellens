"""M5: end-to-end evaluation on the owner's label images.

    image -> OCR -> ingredient section -> quality gate -> model -> NOVA group

The label sheet (photos/labels.csv) gives, per image, the hand-typed ingredient
list (ground truth for OCR error) and a hand-assigned NOVA group.

What is measured:
  * per OCR engine: how many images pass the quality gate, character error
    rate of the extracted list against the typed list, seconds per image;
  * per model, on TYPED text: accuracy with perfect OCR (the ceiling);
  * per model, per OCR engine: end-to-end accuracy, where an image the gate
    rejects counts as "no answer", i.e. wrong.

Products whose barcode is in the training or validation split are removed
first: the model has seen them (train) or was selected on them (val).

Run:  python -m labellens.eval.real_photos
      python -m labellens.eval.real_photos --limit 5 --engines rapidocr

The images are split by a hash of the file name into DEV (35%, used to tune
the extractor and the quality gate) and TEST (65%, never tuned on). The default
run, and results/real_photos.json, use TEST only.  --subset dev  scores the
tuning images.

Until every evaluated row has nova_reviewed_by_owner = yes, the output goes to
results/real_photos_provisional.json, not results/real_photos.json.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from labellens.data.clean import normalise
from labellens.eval.metrics import (
    NOVA_CLASSES,
    NUTRISCORE_CLASSES,
    classification_metrics,
    ordinal_metrics,
    wilson_interval,
)
from labellens.utils import REPO_ROOT, load_config, write_result

REQUIRED_COLUMNS = ["file", "typed_ingredients"]
SEEN_SPLITS = ("train", "val")          # a barcode in these is excluded
ALL_SPLITS = ("train", "val", "test", "india")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# Share of images set aside as the DEV subset. The section extractor's rules and
# the quality-gate thresholds are tuned by looking at dev images only; the
# reported result uses the remaining TEST images, which were never tuned on.
DEV_PERCENT = 35


# --- label sheet -----------------------------------------------------------


def normalise_barcode(value) -> str | None:
    """Digits only, leading zeros removed, so '08901234567890', '8901234567890'
    and ' 8901234567890 ' compare equal. None when there is no barcode."""
    if not isinstance(value, str):
        return None
    digits = "".join(c for c in value if c.isdigit()).lstrip("0")
    return digits or None


def load_labels(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read the label sheet and keep the rows that can be evaluated.

    Returns (rows, info). The NOVA label is read from `nova_manual` (the
    owner's final label) if that column exists, else from `nova_draft`.
    """
    sheet = pd.read_csv(path, dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in sheet.columns]
    nova_column = next((c for c in ("nova_manual", "nova_draft") if c in sheet.columns), None)
    if missing or nova_column is None:
        raise ValueError(f"{path}: missing columns {missing or ['nova_manual / nova_draft']}")

    df = sheet.copy()
    df["nova"] = pd.to_numeric(df[nova_column], errors="coerce")
    usable = df["usable"].str.strip().str.lower().eq("yes") if "usable" in df else pd.Series(True, index=df.index)
    has_text = df["typed_ingredients"].fillna("").str.strip().ne("")
    has_label = df["nova"].isin(NOVA_CLASSES)
    df = df[usable & has_text & has_label].copy()
    df["nova"] = df["nova"].astype(int)
    df["barcode_key"] = df["barcode"].map(normalise_barcode) if "barcode" in df else None
    df["truth_text"] = df["typed_ingredients"].map(normalise)
    for column in ("source", "category"):
        if column not in df:
            df[column] = "unknown"
        df[column] = df[column].fillna("unknown")

    # A draft label is not ground truth until the owner has checked it.
    if "nova_reviewed_by_owner" in df:
        reviewed = df["nova_reviewed_by_owner"].fillna("").str.strip().str.lower().eq("yes")
    else:
        reviewed = pd.Series(nova_column == "nova_manual", index=df.index)
    df["reviewed"] = reviewed

    info = {
        "sheet": str(path),
        "rows_in_sheet": int(len(sheet)),
        "rows_usable": int(len(df)),
        "rows_dropped_unusable_or_unlabelled": int(len(sheet) - len(df)),
        "nova_label_column": nova_column,
        "rows_reviewed_by_owner": int(reviewed.sum()),
        "rows_with_barcode": int(df["barcode_key"].notna().sum()),
    }
    return df.reset_index(drop=True), info


def assign_subset(file: str, dev_percent: int = DEV_PERCENT) -> str:
    """'dev' or 'test', decided by a hash of the file name.

    A hash (not a random draw over the sheet) keeps an image in the same subset
    when rows are added, removed, reordered or relabelled.
    """
    bucket = int(hashlib.sha256(file.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if bucket < dev_percent else "test"


def find_images(root: Path) -> dict[str, Path]:
    """File name -> path, for every image under `root` (any sub-folder)."""
    return {p.name: p for p in sorted(root.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES}


# --- barcode exclusion and Nutri-Score lookup ------------------------------


def split_barcodes(cfg: dict) -> dict[str, set[str]]:
    """Normalised barcodes of each dataset split."""
    out = {}
    for name in ALL_SPLITS:
        path = REPO_ROOT / cfg["paths"]["splits_dir"] / f"{name}.parquet"
        codes = pd.read_parquet(path, columns=["code"])["code"]
        # isinstance: pandas turns a missing code into NaN, which must not
        # end up in the set (it would "match" every label row with no barcode).
        out[name] = {k for k in codes.map(normalise_barcode) if isinstance(k, str)}
    return out


def exclude_seen(df: pd.DataFrame, barcodes_by_split: dict[str, set[str]]) -> tuple[pd.DataFrame, dict]:
    """Drop rows whose barcode is in a split the model has seen (train, val).

    Rows without a barcode cannot be checked; they are kept and counted, so the
    reader knows how much of the set is unverified.
    """
    membership = {
        name: df["barcode_key"].map(lambda k, codes=codes: isinstance(k, str) and k in codes).astype(bool)
        for name, codes in barcodes_by_split.items()
    }
    seen = np.zeros(len(df), dtype=bool)
    for name in SEEN_SPLITS:
        if name in membership:
            seen |= membership[name].to_numpy()
    info = {
        "excluded_splits": list(SEEN_SPLITS),
        "rows_excluded": int(seen.sum()),
        "excluded_files": sorted(df.loc[seen, "file"]),
        "rows_found_in_split": {name: int(m.sum()) for name, m in membership.items()},
        "rows_without_barcode_not_checkable": int(df["barcode_key"].isna().sum()),
    }
    return df[~seen].reset_index(drop=True), info


def lookup_nutriscore(barcodes: list[str], cache_path: Path) -> dict[str, str]:
    """Nutri-Score grade from Open Food Facts, by barcode (valid grades only)."""
    if not barcodes or not cache_path.exists():
        return {}
    rows = duckdb.execute(
        "SELECT ltrim(code, '0') AS k, nutriscore_grade AS g FROM read_parquet(?) "
        "WHERE ltrim(code, '0') IN (SELECT unnest(?)) AND nutriscore_grade IN (SELECT unnest(?))",
        [str(cache_path), barcodes, NUTRISCORE_CLASSES],
    ).fetchall()
    return dict(rows)


def add_nutriscore(df: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    """Column `nutriscore`: the sheet's value if filled, else OFF's by barcode."""
    df = df.copy()
    sheet = df["nutriscore_off"].str.strip().str.lower() if "nutriscore_off" in df else pd.Series(None, index=df.index)
    looked_up = lookup_nutriscore(sorted(set(df["barcode_key"].dropna())), cache_path)
    df["nutriscore"] = [
        s if s in NUTRISCORE_CLASSES else looked_up.get(k) for s, k in zip(sheet, df["barcode_key"])
    ]
    return df


# --- OCR -------------------------------------------------------------------


def character_error_rate(truth: str, read: str) -> float:
    """Edit distance / length of the truth. 0 = identical; can exceed 1."""
    return Levenshtein.distance(truth, read) / max(len(truth), 1)


def without_spaces(text: str) -> str:
    return "".join(text.split())


def run_ocr(df: pd.DataFrame, images: dict[str, Path], engine: str, scan_fn=None) -> pd.DataFrame:
    """Scan every image with one engine. One row per image: status, text, CER.

    `scan_fn(path, engine=...)` defaults to labellens.ocr.extract.scan; tests
    pass a fake so they need no OCR engine.
    """
    if scan_fn is None:
        from labellens.ocr.extract import scan as scan_fn

    records = []
    for file, truth in zip(df["file"], df["truth_text"]):
        path = images.get(file)
        if path is None:
            records.append({"file": file, "status": "image_missing", "reason": "image file not found",
                            "text": "", "confidence": None, "cer": None, "cer_no_spaces": None, "seconds": None})
            continue
        start = time.time()
        extraction = scan_fn(path, engine=engine)
        seconds = time.time() - start
        ok = extraction.status == "ok"
        records.append({
            "file": file,
            "status": extraction.status,
            "reason": extraction.reason,
            "text": extraction.ingredients if ok else "",
            "confidence": extraction.ocr_confidence,
            "cer": character_error_rate(truth, extraction.ingredients) if ok else None,
            # Engines often glue words ("carbonatedwater"). This second rate
            # ignores spacing, to separate "wrong letters" from "lost spaces".
            "cer_no_spaces": character_error_rate(without_spaces(truth), without_spaces(extraction.ingredients)) if ok else None,
            "seconds": seconds,
        })
    return pd.DataFrame(records)


def ocr_summary(ocr: pd.DataFrame, truth_lengths: np.ndarray) -> dict:
    """Aggregate one engine's scan results."""
    ok = (ocr["status"] == "ok").to_numpy()
    n = len(ocr)
    summary = {
        "images": int(n),
        "accepted": int(ok.sum()),
        "acceptance_rate": float(ok.mean()) if n else None,
        "rejection_reasons": dict(Counter(ocr.loc[~ok, "reason"].fillna("unknown"))),
        "character_error_rate_on_accepted": None,
        # The first image includes model loading, so the median is the fair number.
        "seconds_per_image_median": float(ocr["seconds"].median()) if ocr["seconds"].notna().any() else None,
    }
    if ok.any():
        cer = ocr.loc[ok, "cer"].to_numpy(dtype=float)
        cer_ns = ocr.loc[ok, "cer_no_spaces"].to_numpy(dtype=float)
        lengths = truth_lengths[ok]
        summary["character_error_rate_on_accepted"] = {
            "mean": float(cer.mean()),
            "median": float(np.median(cer)),
            # pooled = total edits / total characters; long labels weigh more
            "pooled": float((cer * lengths).sum() / max(lengths.sum(), 1)),
            "mean_ignoring_spaces": float(cer_ns.mean()),
            "median_ignoring_spaces": float(np.median(cer_ns)),
            "share_of_images_under_5_percent": float((cer < 0.05).mean()),
            "share_of_images_over_20_percent": float((cer > 0.20).mean()),
        }
    return summary


# --- models ----------------------------------------------------------------


def load_models(keys: list[str], cfg: dict, encoder_dir: str) -> dict:
    """Trained models by key: m1 (encoder), b1 / b1c (TF-IDF), b2 (rules)."""
    models_dir = REPO_ROOT / cfg["eval"]["models_dir"]
    models = {}
    for key in keys:
        if key == "m1":
            from labellens.models.encoder import EncoderPredictor  # needs torch

            models[key] = EncoderPredictor.load(REPO_ROOT / encoder_dir)
        elif key in ("b1", "b1c"):
            models[key] = joblib.load(models_dir / f"{key}_tfidf_logreg.joblib")
        elif key == "b2":
            from labellens.models.rules import RuleBaseline

            models[key] = RuleBaseline()
        else:
            raise ValueError(f"unknown model '{key}'")
    return models


def predict_answered(model, texts: list[str], answered: np.ndarray) -> dict[str, list]:
    """Predictions for the answered rows only; None where the gate rejected the
    image. Returns {"nova": [...], "nutriscore": [...] or None}."""
    out: dict[str, list | None] = {"nova": [None] * len(texts), "nutriscore": None}
    if not answered.any():
        return out
    pred = model.predict([t for t, a in zip(texts, answered) if a])
    for task in ("nova", "nutriscore"):
        if pred.get(task) is None:
            continue
        values = iter(pred[task].tolist())
        out[task] = [next(values) if a else None for a in answered]
    return out


def score(truth: list, predicted: list, classes: list, ordinal: bool = False) -> dict:
    """Score predictions where None means "no answer".

    end_to_end_accuracy counts no-answer as wrong (what a user experiences).
    `on_answered` scores only the answered rows (how good the model is when
    the OCR lets it speak). Both are needed: an engine could look accurate by
    rejecting every hard image.
    """
    truth_a = [t for t, p in zip(truth, predicted) if p is not None]
    pred_a = [p for p in predicted if p is not None]
    correct = sum(t == p for t, p in zip(truth_a, pred_a))
    n = len(truth)
    result = {
        "n": n,
        "answered": len(pred_a),
        "coverage": len(pred_a) / n if n else None,
        "end_to_end_accuracy": correct / n if n else None,
        "end_to_end_accuracy_ci95": wilson_interval(correct, n),
        "on_answered": None,
    }
    if pred_a:
        result["on_answered"] = classification_metrics(truth_a, pred_a, classes)
        if ordinal:
            result["on_answered"].update(ordinal_metrics(truth_a, pred_a, classes))
    return result


def score_by_group(truth: list, predicted: list, groups: list) -> dict:
    """End-to-end accuracy per group (e.g. listing graphic vs real photograph)."""
    out = {}
    for group in sorted(set(groups)):
        rows = [i for i, g in enumerate(groups) if g == group]
        correct = sum(predicted[i] is not None and predicted[i] == truth[i] for i in rows)
        out[group] = {"n": len(rows), "end_to_end_accuracy": correct / len(rows),
                      "end_to_end_accuracy_ci95": wilson_interval(correct, len(rows))}
    return out


def evaluate_model(model, df: pd.DataFrame, ocr_by_engine: dict[str, pd.DataFrame]) -> tuple[dict, dict]:
    """One model on typed text and on each engine's OCR text.

    Returns (metrics, predictions): predictions maps a condition name to the
    per-image NOVA predictions, for the per-image details file.
    """
    truth = df["nova"].tolist()
    sources = df["source"].tolist()
    has_ns = df["nutriscore"].notna().to_numpy()
    ns_truth = df.loc[has_ns, "nutriscore"].tolist()
    everyone = np.ones(len(df), dtype=bool)

    def one_condition(texts: list[str], answered: np.ndarray) -> tuple[dict, list]:
        pred = predict_answered(model, texts, answered)
        result = {"nova": score(truth, pred["nova"], NOVA_CLASSES),
                  "nova_by_source": score_by_group(truth, pred["nova"], sources),
                  "nutriscore": None}
        if pred["nutriscore"] is not None and has_ns.any():
            ns_pred = [p for p, keep in zip(pred["nutriscore"], has_ns) if keep]
            result["nutriscore"] = score(ns_truth, ns_pred, NUTRISCORE_CLASSES, ordinal=True)
        return result, pred["nova"]

    metrics, predictions = {"ocr": {}}, {}
    metrics["typed"], predictions["typed"] = one_condition(df["truth_text"].tolist(), everyone)
    typed_pred = predictions["typed"]
    for engine, ocr in ocr_by_engine.items():
        answered = (ocr["status"] == "ok").to_numpy()
        result, pred = one_condition(ocr["text"].tolist(), answered)
        # Of the images the engine read, how often did OCR errors change the
        # model's answer compared with the typed text?
        both = [(a, b) for a, b in zip(typed_pred, pred) if b is not None]
        result["nova_prediction_agrees_with_typed"] = (
            sum(a == b for a, b in both) / len(both) if both else None
        )
        metrics["ocr"][engine] = result
        predictions[f"ocr_{engine}"] = pred
    return metrics, predictions


# --- orchestration ---------------------------------------------------------


def evaluate_labels(df: pd.DataFrame, images: dict[str, Path], engines: list[str], models: dict,
                    scan_fn=None) -> tuple[dict, pd.DataFrame]:
    """Run every engine and every model on the prepared rows.

    Returns (result payload, per-image details table).
    """
    truth_lengths = df["truth_text"].str.len().to_numpy()
    details = df[["file", "source", "category", "nova", "nutriscore", "truth_text"]].copy()

    ocr_by_engine, ocr_results = {}, {}
    for engine in engines:
        print(f"OCR with {engine} on {len(df)} images ...", flush=True)
        ocr = run_ocr(df, images, engine, scan_fn)
        ocr_by_engine[engine] = ocr
        ocr_results[engine] = ocr_summary(ocr, truth_lengths)
        for column in ("status", "reason", "confidence", "cer", "text"):
            details[f"{engine}_{column}"] = ocr[column].to_numpy()

    model_results = {}
    for key, model in models.items():
        metrics, predictions = evaluate_model(model, df, ocr_by_engine)
        model_results[key] = {"name": getattr(model, "name", key), **metrics}
        for condition, pred in predictions.items():
            details[f"{key}_{condition}"] = pred

    payload = {
        "evaluated": {
            "rows": int(len(df)),
            "nova_support": {str(c): int((df["nova"] == c).sum()) for c in NOVA_CLASSES},
            "by_source": {k: int(v) for k, v in df["source"].value_counts().items()},
            "by_category": {k: int(v) for k, v in df["category"].value_counts().items()},
            "rows_with_nutriscore": int(df["nutriscore"].notna().sum()),
            "images_missing": int(sum(f not in images for f in df["file"])),
        },
        "ocr": ocr_results,
        "models": model_results,
    }
    return payload, details


SUBSET_NOTES = {
    "test": "held-out images: never looked at while tuning the extractor or the gate",
    "dev": "tuning images: the extractor and gate were adjusted on these, so OCR numbers here are optimistic",
    "all": "dev and test together: includes tuning images, so OCR numbers here are optimistic",
}


def result_status(df: pd.DataFrame, limit: int | None, subset: str = "test") -> tuple[str, str, str]:
    """(status, note, results filename). Only a full run on owner-reviewed
    labels, on the held-out test subset, may be written to real_photos.json."""
    stem = "real_photos" if subset == "test" else f"real_photos_{subset}"
    if limit:
        return "smoke", f"smoke run on {limit} rows; not a result", f"{stem}_smoke.json"
    unreviewed = int((~df["reviewed"]).sum())
    if unreviewed:
        return ("provisional",
                f"{unreviewed} of {len(df)} NOVA labels are unreviewed drafts. Accuracy here is agreement "
                "with those drafts, not with ground truth. Do not quote these numbers.",
                f"{stem}_provisional.json")
    return "final", "all NOVA labels reviewed by the owner", f"{stem}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", default="photos/labels.csv")
    parser.add_argument("--images-dir", default="photos")
    parser.add_argument("--engines", nargs="+", default=None, help="default: every installed engine")
    parser.add_argument("--models", nargs="+", default=["m1", "b1", "b2"])
    parser.add_argument("--encoder", default="models/encoder_aug", help="checkpoint directory for m1")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N usable rows")
    parser.add_argument("--subset", choices=["test", "dev", "all"], default="test",
                        help="test = held-out images (the reported result); dev = images used for tuning")
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    df, label_info = load_labels(REPO_ROOT / args.labels)
    df, exclusion_info = exclude_seen(df, split_barcodes(cfg))
    df = add_nutriscore(df, REPO_ROOT / cfg["paths"]["cache"])
    subset_of = df["file"].map(assign_subset)
    subset_info = {"subset": args.subset, "note": SUBSET_NOTES[args.subset], "dev_percent": DEV_PERCENT,
                   "rows_dev": int((subset_of == "dev").sum()), "rows_test": int((subset_of == "test").sum())}
    if args.subset != "all":
        df = df[subset_of == args.subset].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    status, note, filename = result_status(df, args.limit, args.subset)
    print(f"{len(df)} rows to evaluate, subset '{args.subset}' "
          f"({exclusion_info['rows_excluded']} excluded by barcode) - {status}")

    if args.engines is None:
        from labellens.ocr.engines import available_engines

        args.engines = available_engines()
    images = find_images(REPO_ROOT / args.images_dir)
    models = load_models(args.models, cfg, args.encoder)
    payload, details = evaluate_labels(df, images, args.engines, models)

    # Per-image table for error analysis. Stays out of git with the photos.
    details_path = REPO_ROOT / "data" / "eval" / filename.replace(".json", "_details.csv")
    details_path.parent.mkdir(parents=True, exist_ok=True)
    details.to_csv(details_path, index=False, encoding="utf-8")

    path = write_result(
        filename,
        {"status": status, "status_note": note, "limit": args.limit, "subset": subset_info,
         "labels": label_info,
         "barcode_exclusion": exclusion_info, "encoder_checkpoint": args.encoder, **payload},
        config=cfg,
    )

    for engine, r in payload["ocr"].items():
        cer = r["character_error_rate_on_accepted"]
        cer_text = f"median CER {cer['median']:.3f}" if cer else "no image accepted"
        print(f"  {engine:9s} accepted {r['accepted']}/{r['images']}  {cer_text}  "
              f"{r['seconds_per_image_median']:.1f} s/image")
    for key, r in payload["models"].items():
        line = f"  {key:3s} typed {r['typed']['nova']['end_to_end_accuracy']:.3f}"
        for engine, e in r["ocr"].items():
            line += f" | {engine} {e['nova']['end_to_end_accuracy']:.3f}"
        print(line + "   (NOVA end-to-end accuracy)")
    print(f"[{status}] {note}")
    print(f"Wrote {path} and {details_path}")


if __name__ == "__main__":
    main()
