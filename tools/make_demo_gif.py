"""Record the README demo GIF by driving the real app in a browser.

Starts the API and the Streamlit UI, opens the UI in the installed Microsoft
Edge (or Chrome) through Playwright, uploads a label image on the "Upload
photo" tab, captures frames while it is read and explained, and writes an
optimised GIF. Nothing is mocked: the GIF shows the real OCR, model and
explanation output for that image.

    python tools/make_demo_gif.py --image path\\to\\your_packet_photo.jpg
    python tools/make_demo_gif.py --image tests\\fixtures\\label_clean.png    (synthetic label)

Use a photo you took yourself: the GIF goes into a public README, so do not
use product images copied from shops or brand websites.

Needs:  pip install -e ".[serve,ocr,demo]"   and the model in models/encoder_aug/.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
API_PORT, UI_PORT = 8765, 8766  # unusual ports, so a server you already run is not disturbed
MAX_WAIT_FRAMES = 6             # frames kept from the "Reading the label..." wait


def wait_for(url: str, seconds: float = 120) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"{url} did not come up within {seconds:.0f} s")


def start_servers() -> list[subprocess.Popen]:
    env = {**os.environ, "LABELLENS_API_URL": f"http://localhost:{API_PORT}", "PYTHONUTF8": "1"}
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "cwd": REPO, "env": env}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "labellens.api.main:app", "--port", str(API_PORT)], **quiet)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                           "--server.port", str(UI_PORT), "--server.headless", "true",
                           "--browser.gatherUsageStats", "false"], **quiet)  # rest: .streamlit/config.toml
    wait_for(f"http://localhost:{API_PORT}/health")
    wait_for(f"http://localhost:{UI_PORT}")
    return [api, ui]


def record(image: Path, width: int, height: int) -> list[tuple[Image.Image, int]]:
    """Returns (frame, milliseconds to show it) pairs."""
    from playwright.sync_api import sync_playwright

    frames: list[tuple[Image.Image, int]] = []

    def shot(page, ms: int) -> None:
        frames.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), ms))

    with sync_playwright() as p:
        browser = None
        for channel in ("msedge", "chrome"):  # an installed browser: no 150 MB download
            try:
                browser = p.chromium.launch(channel=channel, headless=True)
                break
            except Exception:  # noqa: BLE001 - try the next browser
                continue
        if browser is None:
            raise SystemExit("Neither Microsoft Edge nor Google Chrome could be started.")
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        page.goto(f"http://localhost:{UI_PORT}", wait_until="networkidle")
        page.get_by_role("heading", name="LabelLens").wait_for(timeout=60_000)
        # "Upload photo" is the first tab ("Take photo" would only show the
        # browser's camera-permission message in a headless browser).
        page.get_by_role("tab", name="Upload photo").click()
        time.sleep(1.0)
        shot(page, 1800)                                    # the landing page

        page.locator('input[type="file"]').first.set_input_files(str(image))
        verdict = page.get_by_role("heading", name="Why")
        waiting_from = len(frames)
        deadline = time.time() + 60
        while time.time() < deadline and not verdict.count():
            shot(page, 300)                                  # upload + "Reading the label..."
            time.sleep(0.25)
        if not verdict.count():
            raise SystemExit("No verdict after 60 s: the label may have been rejected; try a clearer image.")
        # The wait can be long (first scan after start-up); a few frames are
        # enough to show it, the rest would only make the GIF long and large.
        waiting = frames[waiting_from:]
        if len(waiting) > MAX_WAIT_FRAMES:
            keep = sorted({round(i * (len(waiting) - 1) / (MAX_WAIT_FRAMES - 1)) for i in range(MAX_WAIT_FRAMES)})
            frames[waiting_from:] = [waiting[i] for i in keep]
        time.sleep(1.5)                                      # the app scrolls to the result itself

        page.mouse.move(width // 2, height // 2)
        shot(page, 3000)                                     # the verdict
        for _ in range(8):                                   # down through "Why" and the additives
            page.mouse.wheel(0, 90)
            time.sleep(0.25)
            shot(page, 160)
        shot(page, 3000)
        for _ in range(5):                                   # on to the highlighted list
            page.mouse.wheel(0, 90)
            time.sleep(0.25)
            shot(page, 160)
        page.mouse.move(5, 5)    # off the page content, so no hover effects are in the frame
        time.sleep(0.3)
        shot(page, 3200)                                     # highlighted list + reasons table
        browser.close()
    return frames


def write_gif(frames: list[tuple[Image.Image, int]], out: Path, width: int) -> None:
    """Shrink, give each frame its own 256-colour palette, and loop forever.
    (One shared palette, built from a mostly-white frame, posterised the photo.)"""
    resized = []
    for img, ms in frames:
        h = round(img.height * width / img.width)
        resized.append((img.resize((width, h), Image.LANCZOS), ms))
    images = [img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
              for img, _ in resized]
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=[ms for _, ms in resized],
                   loop=0, optimize=True, disposal=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", required=True, help="label photo to scan in the demo")
    parser.add_argument("--out", default="docs/demo.gif")
    parser.add_argument("--width", type=int, default=720, help="GIF width in pixels")
    args = parser.parse_args()

    image = Path(args.image).resolve()
    if not image.exists():
        raise SystemExit(f"{image} not found")
    servers = start_servers()
    try:
        # Record at about the GIF's width, so the text is barely scaled and stays sharp.
        frames = record(image, width=args.width + 40, height=round((args.width + 40) * 1.15))
    finally:
        for s in servers:
            s.terminate()
    out = REPO / args.out
    write_gif(frames, out, args.width)
    seconds = sum(ms for _, ms in frames) / 1000
    print(f"Wrote {out}: {len(frames)} frames, {seconds:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
