"""Reliability-diagram data for the encoder: does "90% confident" mean right
90% of the time?

Predictions are grouped into 10 bins by confidence (the top class probability);
for each bin we record how many predictions fell in it, their mean confidence
and their accuracy. A perfectly calibrated model has accuracy = confidence in
every bin. The expected calibration error (ECE) is the gap, weighted by bin size.

Writes results/calibration_<run>.json, which eval/report.py plots.

Run:  python -m labellens.eval.calibration --checkpoint models/encoder_aug
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from labellens.eval.metrics import NOVA_CLASSES, NUTRISCORE_CLASSES, expected_calibration_error
from labellens.utils import REPO_ROOT, load_config, write_result

N_BINS = 10


def reliability_bins(confidence: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Same bin rule as expected_calibration_error: (lo, hi], first bin includes 0.
        mask = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        bins.append({"lower": round(float(lo), 2), "upper": round(float(hi), 2), "count": int(mask.sum()),
                     "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
                     "accuracy": float(correct[mask].mean()) if mask.any() else None})
    return bins


def main() -> None:
    import torch

    from labellens.eval.run_eval import load_eval_sets
    from labellens.models.encoder import EncoderPredictor

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default="models/encoder_aug")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    directory = Path(args.checkpoint) if Path(args.checkpoint).is_absolute() else REPO_ROOT / args.checkpoint
    predictor = EncoderPredictor.load(directory)
    print(f"{predictor.name} on {predictor.device}")
    sets, info = load_eval_sets(cfg, args.limit)

    out = {}
    for name in ("clean", "noisy"):
        df = sets[name]
        proba = predictor.predict_proba(list(df["text"]))
        out[name] = {}
        for task, column, classes in (("nova", "nova_group", NOVA_CLASSES),
                                      ("nutriscore", "nutriscore_grade", NUTRISCORE_CLASSES)):
            p = proba[task]
            confidence = p.max(axis=1)
            correct = np.asarray(classes)[p.argmax(axis=1)] == df[column].to_numpy()
            out[name][task] = {"n": int(len(df)),
                               "expected_calibration_error": expected_calibration_error(confidence, correct),
                               "bins": reliability_bins(confidence, correct)}
            print(f"  {name:5s} {task:10s} ECE {out[name][task]['expected_calibration_error']:.4f}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run = directory.name.removeprefix("encoder_")
    path = write_result(f"calibration_{run}_smoke.json" if args.limit else f"calibration_{run}.json",
                        {"checkpoint": str(directory.relative_to(REPO_ROOT)), "limit": args.limit,
                         "n_bins": N_BINS, "eval": info, "sets": out}, config=cfg)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
