"""Export a trained checkpoint to ONNX and check it matches PyTorch.

ONNX is a framework-neutral model file. onnxruntime runs it on CPU without
installing PyTorch, which keeps the serving Docker image small and fast.

Run:  python -m labellens.models.export_onnx --checkpoint models/encoder_aug
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from labellens.models.encoder import EncoderPredictor, TwoHeadClassifier
from labellens.utils import REPO_ROOT, write_result

SAMPLE_TEXTS = [
    "wheat flour, water, yeast, salt",
    "sugar, palm oil, cocoa, emulsifier (e322), flavouring, skimmed milk powder",
    "potato, palmolein, iodised salt, maltodextrin, flavour enhancer (e631), colour (e150d)",
    "milk",
]


class _TupleOutput(torch.nn.Module):
    """ONNX graphs return a fixed tuple of tensors, not a dict."""

    def __init__(self, model: TwoHeadClassifier):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        logits = self.model(input_ids, attention_mask)
        return tuple(logits[t] for t in self.model.tasks)


def export(model: TwoHeadClassifier, tokenizer, path: Path, max_length: int = 256) -> Path:
    model = model.cpu().eval()
    enc = tokenizer(SAMPLE_TEXTS, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _TupleOutput(model),
        (enc["input_ids"], enc["attention_mask"]),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=[f"{t}_logits" for t in model.tasks],
        # Batch size and sequence length vary at serving time.
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            **{f"{t}_logits": {0: "batch"} for t in model.tasks},
        },
        opset_version=17,
        dynamo=False,  # the classic exporter; well-tested with DeBERTa
    )
    return path


def onnx_logits(path: Path, tokenizer, texts: list[str], max_length: int = 256) -> list[np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="np")
    return session.run(None, {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    })


@torch.no_grad()
def parity(model: TwoHeadClassifier, tokenizer, path: Path, texts: list[str], max_length: int = 256) -> dict:
    """Largest absolute difference between PyTorch and ONNX logits, per task,
    and whether the predicted classes agree."""
    model = model.cpu().eval()
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    torch_out = model(enc["input_ids"], enc["attention_mask"])
    onnx_out = onnx_logits(path, tokenizer, texts, max_length)
    report = {}
    for task, ort_logits in zip(model.tasks, onnx_out):
        pt_logits = torch_out[task].numpy()
        report[task] = {
            "max_abs_diff": float(np.abs(pt_logits - ort_logits).max()),
            "same_predictions": bool((pt_logits.argmax(1) == ort_logits.argmax(1)).all()),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True, help="directory written by encoder.train")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    directory = Path(args.checkpoint)
    if not directory.is_absolute():
        directory = REPO_ROOT / directory
    predictor = EncoderPredictor.load(directory, device=torch.device("cpu"))
    path = export(predictor.model, predictor.tokenizer, directory / "model.onnx", predictor.cfg["max_length"])
    # Check on texts of different lengths and batch size than the export sample,
    # to prove the dynamic axes work.
    texts = SAMPLE_TEXTS + ["water, sugar, " + "citric acid, " * 60, "rice"]
    report = parity(predictor.model, predictor.tokenizer, path, texts, predictor.cfg["max_length"])
    ok = all(r["max_abs_diff"] < args.tolerance and r["same_predictions"] for r in report.values())
    size_mb = round(path.stat().st_size / 1e6, 1)
    print(f"{path} ({size_mb} MB)  parity: {report}  -> {'OK' if ok else 'MISMATCH'}")
    write_result(
        f"onnx_parity_{directory.name}.json",
        {"checkpoint": str(directory), "onnx_mb": size_mb, "tolerance": args.tolerance,
         "parity": report, "passed": ok},
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
