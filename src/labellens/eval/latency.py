"""Measure serving latency on CPU and write results/latency.json (M6).

What is timed: a full HTTP request through the FastAPI app (in-process client,
so no network), with the production setup - ONNX encoder, occlusion
explanation and RapidOCR. The first requests are warm-up and not counted.

  * /analyze  on ingredient texts sampled from the OFF test split
              (model + explanation; target < 300 ms)
  * /scan     on the held-out real label photos, or the test fixtures if
              there are no photos (OCR + model + explanation; target < 3 s)

Run:  python -m labellens.eval.latency
      python -m labellens.eval.latency --limit 10        (smoke test)
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

from labellens.utils import REPO_ROOT, load_config, write_result

TARGET_MS = {"analyze": 300, "scan": 3000}


def summarise(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"requests": len(a), "median_ms": round(float(np.median(a)), 1),
            "p90_ms": round(float(np.percentile(a, 90)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1),
            "mean_ms": round(float(a.mean()), 1), "max_ms": round(float(a.max()), 1)}


def time_requests(send, items, warm_up: int = 3) -> tuple[list[float], list[dict]]:
    for item in items[:warm_up]:
        send(item)
    times, bodies = [], []
    for item in items:
        start = time.perf_counter()
        body = send(item)
        times.append((time.perf_counter() - start) * 1000)
        bodies.append(body)
    return times, bodies


def scan_images(limit: int | None) -> tuple[list, str]:
    """Held-out real photos if present, else the synthetic test fixtures."""
    from labellens.eval.real_photos import assign_subset, find_images, load_labels

    labels = REPO_ROOT / "photos" / "labels.csv"
    if labels.exists():
        df, _ = load_labels(labels)
        images = find_images(REPO_ROOT / "photos")
        files = sorted(f for f in df["file"] if assign_subset(f) == "test" and f in images)
        paths = [images[f] for f in files]
        source = "held-out real label photos (photos/, test subset)"
    else:
        paths = sorted((REPO_ROOT / "tests" / "fixtures").glob("*.png"))
        source = "synthetic test fixtures (no photos/ found)"
    return paths[:limit] if limit else paths, source


def machine() -> dict:
    import onnxruntime

    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "onnxruntime": onnxruntime.__version__,
            "threads": int(os.environ.get("LABELLENS_THREADS", "0")) or "onnxruntime default (all cores)",
            "in_docker": os.path.exists("/.dockerenv")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--texts", type=int, default=200, help="number of /analyze requests")
    parser.add_argument("--limit", type=int, default=None, help="smoke run: N requests per endpoint")
    parser.add_argument("--out", default="latency.json")
    args = parser.parse_args()

    from fastapi.testclient import TestClient

    from labellens.api.main import create_app
    from labellens.api.service import Analyzer
    from labellens.data.clean import split_ingredients
    from labellens.eval.run_eval import load_split

    cfg = load_config("data.yaml")
    n_texts = args.limit or args.texts
    texts = list(load_split(cfg, "test", limit=n_texts)["text_raw"])
    paths, image_source = scan_images(args.limit)

    start = time.perf_counter()
    analyzer = Analyzer.load()
    load_seconds = time.perf_counter() - start
    analyzer.warm_up()

    with TestClient(create_app(analyzer)) as client:
        def analyze(text):
            r = client.post("/analyze", json={"text": text})
            r.raise_for_status()
            return r.json()

        def scan(path):
            r = client.post("/scan", files={"image": (path.name, path.read_bytes(), "image/png")})
            r.raise_for_status()
            return r.json()

        print(f"/analyze: {len(texts)} texts")
        analyze_ms, analyze_bodies = time_requests(analyze, texts)
        print(f"/scan: {len(paths)} images")
        scan_ms, scan_bodies = time_requests(scan, paths, warm_up=1)

    n_items = np.array([len(split_ingredients(b.get("ingredients_text", ""))) for b in analyze_bodies])
    analyze_ms_a = np.asarray(analyze_ms)
    by_size = {}
    for lo, hi in [(1, 5), (6, 15), (16, 30), (31, 1000)]:
        mask = (n_items >= lo) & (n_items <= hi)
        if mask.any():
            by_size[f"{lo}-{hi if hi < 1000 else 'more'} ingredients"] = summarise(list(analyze_ms_a[mask]))

    ocr_ms = [b["timings_ms"]["ocr"] for b in scan_bodies if "ocr" in b.get("timings_ms", {})]
    payload = {
        "status": "smoke" if args.limit else "final",
        "machine": machine(),
        "model": analyzer.predictor.name,
        "ocr_engine": analyzer.engine,
        "startup_seconds": round(load_seconds, 1),
        "what_is_timed": "full HTTP request through the FastAPI app with an in-process client "
                         "(no network); warm-up requests excluded",
        "targets_ms": TARGET_MS,
        "analyze": {**summarise(analyze_ms), "texts": "random sample of the OFF test split (raw text)",
                    "median_ingredients": float(np.median(n_items)),
                    "meets_target_at_median": bool(np.median(analyze_ms) < TARGET_MS["analyze"]),
                    "by_list_length": by_size},
        "scan": {**summarise(scan_ms), "images": image_source,
                 "ocr_only": summarise(ocr_ms) if ocr_ms else None,
                 "could_not_read": sum(b["status"] != "ok" for b in scan_bodies),
                 "meets_target_at_median": bool(np.median(scan_ms) < TARGET_MS["scan"])},
    }
    out = args.out.replace(".json", "_smoke.json") if args.limit else args.out
    path = write_result(out, payload)
    print(f"/analyze median {payload['analyze']['median_ms']} ms, p95 {payload['analyze']['p95_ms']} ms")
    print(f"/scan    median {payload['scan']['median_ms']} ms, p95 {payload['scan']['p95_ms']} ms")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
