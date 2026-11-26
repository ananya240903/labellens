"""OCR engines behind one interface.

Every engine takes an image and returns an OcrResult: the text lines in reading
order, each with a confidence, plus an overall confidence. The rest of the
project never touches an OCR library directly, so engines can be compared (M5)
or swapped without changing other code.

    get_engine("rapidocr").read("photo.jpg").text

Default engine: "rapidocr". It runs the PaddleOCR models through ONNX Runtime.
On a 12-label spot check it was as accurate as PaddleOCR itself and about 15x
faster on CPU (1.1 s against 18.5 s per image); M5 measures this properly.

Engines are imported lazily: only the one you ask for needs to be installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class OcrLine:
    text: str
    confidence: float                       # 0..1, as reported by the engine
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


@dataclass
class OcrResult:
    engine: str
    lines: list[OcrLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def confidence(self) -> float:
        """Mean line confidence, weighted by line length so that a long
        ingredient line counts for more than a stray 'g' or '%'."""
        weights = [max(len(line.text), 1) for line in self.lines]
        if not weights:
            return 0.0
        return float(np.average([line.confidence for line in self.lines], weights=weights))


def load_image(image, scale: float = 1.0) -> Image.Image:
    """Path or PIL image -> RGB PIL image, optionally enlarged."""
    img = Image.open(image) if isinstance(image, (str, Path)) else image
    img = img.convert("RGB")
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Sort top-to-bottom, then left-to-right within a row.

    Engines return boxes in detection order, which is not always reading order.
    Two boxes are on the same row when their vertical centres are within half a
    typical line height of each other.
    """
    if not lines:
        return []
    height = float(np.median([line.box[3] - line.box[1] for line in lines])) or 1.0
    ordered = sorted(lines, key=lambda l: (l.box[1] + l.box[3]) / 2)
    rows: list[list[OcrLine]] = [[ordered[0]]]
    for line in ordered[1:]:
        previous = rows[-1][-1]
        same_row = abs((line.box[1] + line.box[3]) / 2 - (previous.box[1] + previous.box[3]) / 2) < height / 2
        rows[-1].append(line) if same_row else rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda l: l.box[0])]


class PaddleEngine:
    """PaddleOCR (PP-OCRv5) through the PaddlePaddle runtime. Kept as a
    comparison engine: accurate, but 10-30 s per image on CPU here."""

    name = "paddle"

    def __init__(self, scale: float = 1.0, **model_options):
        # On Windows, PyTorch must be loaded BEFORE Paddle when both are in one
        # process, or PyTorch later fails with "WinError 127 ... shm.dll".
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        # Skip PaddleOCR's start-up check of model download mirrors.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        self.scale = scale
        self.ocr = PaddleOCR(
            lang="en",
            # Labels are photographed upright and flat enough; the document
            # orientation / unwarping / line-rotation models only add latency.
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # PaddlePaddle 3.3 crashes in its oneDNN CPU path
            # ("ConvertPirAttribute2RuntimeAttribute not support"), so it is off.
            enable_mkldnn=False,
            **model_options,
        )

    def read(self, image) -> OcrResult:
        rgb = np.asarray(load_image(image, self.scale))
        result = self.ocr.predict(rgb[:, :, ::-1].copy())[0]  # Paddle expects BGR
        lines = [
            OcrLine(str(text), float(score), tuple(float(v) / self.scale for v in box))
            for text, score, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"])
            if str(text).strip()
        ]
        return OcrResult(self.name, reading_order(lines))


class RapidOcrEngine:
    """RapidOCR: the PaddleOCR (PP-OCR) models converted to ONNX and run with
    ONNX Runtime. The default engine. No Paddle or PyTorch needed, so it suits
    the CPU-only Docker image, and it avoids the PaddlePaddle CPU slowdown."""

    name = "rapidocr"

    def __init__(self, scale: float = 1.0, params: dict | None = None):
        from rapidocr import RapidOCR

        self.scale = scale
        self.ocr = RapidOCR(params=params) if params else RapidOCR()

    def read(self, image) -> OcrResult:
        rgb = np.asarray(load_image(image, self.scale))
        result = self.ocr(rgb[:, :, ::-1].copy())  # expects BGR, like OpenCV
        lines = []
        if result.txts:  # None when nothing is detected
            for points, text, score in zip(result.boxes, result.txts, result.scores):
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                box = tuple(float(v) / self.scale for v in (min(xs), min(ys), max(xs), max(ys)))
                if text.strip():
                    lines.append(OcrLine(text, float(score), box))
        return OcrResult(self.name, reading_order(lines))


class EasyOcrEngine:
    """EasyOCR. Runs on the GPU through PyTorch when one is available."""

    name = "easyocr"

    def __init__(self, scale: float = 2.0, gpu: bool | None = None):
        import easyocr
        import torch

        # Small print reads better enlarged: on a 360-px-wide label, 2x turned
        # "(z.0%)" into "(2.0%)".
        self.scale = scale
        use_gpu = torch.cuda.is_available() if gpu is None else gpu
        self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    def read(self, image) -> OcrResult:
        rgb = np.asarray(load_image(image, self.scale))
        lines = []
        for points, text, confidence in self.reader.readtext(rgb, paragraph=False):
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            box = tuple(float(v) / self.scale for v in (min(xs), min(ys), max(xs), max(ys)))
            if text.strip():
                lines.append(OcrLine(text, float(confidence), box))
        return OcrResult(self.name, reading_order(lines))


class TesseractEngine:
    """Tesseract via pytesseract. Needs the Tesseract program installed
    separately (https://github.com/UB-Mannheim/tesseract/wiki on Windows)."""

    name = "tesseract"

    def __init__(self, scale: float = 2.0):
        import pytesseract

        pytesseract.get_tesseract_version()  # raises a clear error if the program is missing
        self.pytesseract = pytesseract
        self.scale = scale

    def read(self, image) -> OcrResult:
        img = load_image(image, self.scale)
        data = self.pytesseract.image_to_data(img, output_type=self.pytesseract.Output.DICT)
        # Tesseract reports single words; group them back into lines.
        grouped: dict[tuple, list[int]] = {}
        for i, word in enumerate(data["text"]):
            if word.strip() and float(data["conf"][i]) >= 0:
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                grouped.setdefault(key, []).append(i)
        lines = []
        for indices in grouped.values():
            x0 = min(data["left"][i] for i in indices)
            y0 = min(data["top"][i] for i in indices)
            x1 = max(data["left"][i] + data["width"][i] for i in indices)
            y1 = max(data["top"][i] + data["height"][i] for i in indices)
            confidence = float(np.mean([float(data["conf"][i]) for i in indices])) / 100.0
            text = " ".join(data["text"][i] for i in indices)
            lines.append(OcrLine(text, confidence, tuple(v / self.scale for v in (x0, y0, x1, y1))))
        return OcrResult(self.name, reading_order(lines))


ENGINES = {"paddle": PaddleEngine, "rapidocr": RapidOcrEngine, "easyocr": EasyOcrEngine,
           "tesseract": TesseractEngine}


@lru_cache(maxsize=None)
def get_engine(name: str = "rapidocr"):
    """Create an engine once and reuse it: loading OCR models takes seconds."""
    if name not in ENGINES:
        raise ValueError(f"unknown OCR engine '{name}'; choose from {sorted(ENGINES)}")
    try:
        return ENGINES[name]()
    except ImportError as error:
        raise RuntimeError(f"OCR engine '{name}' is not installed: {error}") from error


def available_engines() -> list[str]:
    """Names of the engines that can actually be loaded on this machine."""
    import importlib.util

    modules = {"paddle": "paddleocr", "rapidocr": "rapidocr", "easyocr": "easyocr", "tesseract": "pytesseract"}
    found = [name for name, module in modules.items() if importlib.util.find_spec(module) is not None]
    if "tesseract" in found:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except Exception:
            found.remove("tesseract")
    return found
