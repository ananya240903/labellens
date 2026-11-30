"""Serving-time predictor: the exported ONNX encoder, run with onnxruntime.

Why a separate class from EncoderPredictor: serving must work in a small
CPU-only Docker image. This file needs only `onnxruntime`, `tokenizers` and
numpy - no PyTorch and no `transformers` (together about 2 GB). The tokenizer
is the same `tokenizer.json` the training code saved; a test checks both give
identical token ids and predictions.

    predictor = OnnxPredictor.load("models/encoder_aug")
    predictor.predict_proba(["sugar, palm oil, emulsifier (e322)"])["nova"]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from labellens.eval.metrics import NOVA_CLASSES, NUTRISCORE_CLASSES

TASK_CLASSES = {"nova": NOVA_CLASSES, "nutriscore": NUTRISCORE_CLASSES}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)  # subtract the max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class OnnxPredictor:
    """Same interface as the other models: predict_proba / predict."""

    def __init__(self, session, tokenizer, cfg: dict, batch_size: int = 16):
        self.session = session
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.batch_size = batch_size
        self.tasks = [o.name.removesuffix("_logits") for o in session.get_outputs()]
        self.name = f"M1 encoder ONNX ({cfg.get('model', '?')}, run '{cfg.get('run', '?')}')"

    @classmethod
    def load(cls, directory: str | Path, threads: int | None = None) -> "OnnxPredictor":
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(directory)
        cfg = json.loads((directory / "train_config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # Same settings as training: cut at max_length tokens, pad each batch to
        # its own longest item.
        tokenizer.enable_truncation(cfg["max_length"])
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]") or 0, pad_token="[PAD]")
        options = ort.SessionOptions()
        threads = threads or int(os.environ.get("LABELLENS_THREADS", "0"))
        if threads:
            options.intra_op_num_threads = threads  # 0 = let onnxruntime use every core
        session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])
        return cls(session, tokenizer, cfg)

    def logits(self, texts: list[str]) -> dict[str, np.ndarray]:
        texts = list(texts)
        # Sort by length so each batch pads little; restore the order afterwards.
        order = np.argsort([len(t) for t in texts], kind="stable")
        out: dict[str, list[np.ndarray]] = {t: [] for t in self.tasks}
        for start in range(0, len(texts), self.batch_size):
            batch = [texts[i] for i in order[start:start + self.batch_size]]
            encodings = self.tokenizer.encode_batch(batch)
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            for task, value in zip(self.tasks, self.session.run(None, feeds)):
                out[task].append(value)
        inverse = np.argsort(order)
        return {t: np.concatenate(v)[inverse] for t, v in out.items()}

    def predict_proba(self, texts) -> dict:
        logits = self.logits(list(texts))
        return {t: softmax(logits[t]) if t in logits else None for t in TASK_CLASSES}

    def predict(self, texts) -> dict:
        proba = self.predict_proba(texts)
        return {t: None if p is None else np.asarray(TASK_CLASSES[t])[p.argmax(axis=1)] for t, p in proba.items()}
