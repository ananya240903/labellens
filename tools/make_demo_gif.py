"""Record the README demo GIF by driving the real web app in a browser.

Starts the API (which also serves the built React app), opens it in the
installed Microsoft Edge (or Chrome) through Playwright, uploads a label
image, captures frames while it is read and explained, then (if the local LLM
is running) asks one suggested question in "Ask about this label", and writes
an optimised GIF. Nothing is mocked: the GIF shows the real OCR, model,
explanation and LLM output for that image.

    python tools/make_demo_gif.py --image path\\to\\your_packet_photo.jpg
    python tools/make_demo_gif.py --image docs\\demo_label.jpg --no-ask

Use a photo you took yourself: the GIF goes into a public README, so do not
use product images copied from shops or brand websites.

Needs:  pip install -e ".[serve,ocr,demo]", the model in models/encoder_aug/,
the web app built (cd frontend; npm run build), and for the Ask part Ollama
with qwen3:4b running.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
API_PORT = 8765        # an unusual port, so a server you already run is not disturbed
MAX_WAIT_FRAMES = 6    # frames kept from each wait ("Reading the label...", "Thinking...")


def wait_for(url: str, seconds: float = 120) -> bytes:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            return urllib.request.urlopen(url, timeout=2).read()
        except OSError:
            time.sleep(0.5)
    raise SystemExit(f"{url} did not come up within {seconds:.0f} s")


def start_server() -> tuple[subprocess.Popen, dict]:
    if not (REPO / "frontend" / "dist" / "index.html").exists():
        raise SystemExit("The web app is not built: run  cd frontend; npm run build")
    # In-memory database: the demo scan is not added to your real history.
    env = {**os.environ, "LABELLENS_DATABASE_URL": "sqlite://", "PYTHONUTF8": "1"}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "labellens.api.main:app", "--port", str(API_PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO, env=env)
    health = json.loads(wait_for(f"http://localhost:{API_PORT}/health"))
    return api, health


def keep_some(frames: list, start: int) -> None:
    """A long wait only needs a few frames to show it; the rest would make the GIF long and large."""
    waiting = frames[start:]
    if len(waiting) > MAX_WAIT_FRAMES:
        keep = sorted({round(i * (len(waiting) - 1) / (MAX_WAIT_FRAMES - 1)) for i in range(MAX_WAIT_FRAMES)})
        frames[start:] = [waiting[i] for i in keep]


def record(image: Path, width: int, height: int, ask: bool) -> list[tuple[Image.Image, int]]:
    """Returns (frame, milliseconds to show it) pairs."""
    from playwright.sync_api import sync_playwright

    frames: list[tuple[Image.Image, int]] = []

    def shot(page, ms: int) -> None:
        frames.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), ms))

    def scroll(page, steps: int, ms: int = 160, by: int = 90) -> None:
        for _ in range(steps):
            page.mouse.wheel(0, by)
            time.sleep(0.25)
            shot(page, ms)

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
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1,
                                color_scheme="light")
        page.goto(f"http://localhost:{API_PORT}/", wait_until="networkidle")
        page.get_by_role("heading", name="LabelLens").wait_for(timeout=60_000)
        time.sleep(1.0)
        shot(page, 2000)                                     # the landing page

        page.locator('input[type="file"]').first.set_input_files(str(image))
        verdict = page.get_by_role("heading", name="Why")
        start, deadline = len(frames), time.time() + 90
        while time.time() < deadline and not verdict.count():
            shot(page, 300)                                  # "Reading the label..."
            time.sleep(0.25)
        if not verdict.count():
            raise SystemExit("No verdict after 90 s: the label may have been rejected; try a clearer image.")
        keep_some(frames, start)
        time.sleep(1.5)                                      # the app scrolls to the result itself

        page.mouse.move(width // 2, height // 2)
        shot(page, 3000)                                     # the verdict
        scroll(page, 7)                                      # down through "Why"
        shot(page, 3000)
        scroll(page, 5)                                      # the highlighted list
        page.mouse.move(5, 5)                                # no hover effects in the frame
        time.sleep(0.3)
        shot(page, 3000)

        panel = page.locator("section.ask")
        if ask and panel.count():
            top = panel.evaluate("el => el.getBoundingClientRect().top")
            scroll(page, max(1, min(12, int(top // 90))))     # down to "Ask about this label"
            chip = panel.locator(".chip-row .chip").first
            chip.click()
            answer = panel.locator(".answers li p.a")
            start, deadline = len(frames), time.time() + 150
            while time.time() < deadline and not answer.count():
                shot(page, 300)                              # "Thinking..."
                time.sleep(0.4)
            if not answer.count():
                raise SystemExit("The LLM did not answer within 150 s.")
            keep_some(frames, start)
            box = panel.locator(".answers li").first
            box.evaluate("el => el.scrollIntoView({block: 'center'})")
            page.mouse.move(5, 5)
            time.sleep(0.4)
            shot(page, 3500)                                 # the answer
            panel.locator(".answers details summary").first.click()   # then the facts it used
            time.sleep(0.4)
            box.evaluate("el => el.scrollIntoView({block: 'start'})")
            page.mouse.move(5, 5)
            time.sleep(0.4)
            shot(page, 5000)                                 # the answer and its cited facts
        elif ask:
            print("Ask panel not shown (is Ollama running?); recording without it.")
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
    parser.add_argument("--no-ask", action="store_true", help="skip the 'Ask about this label' part")
    args = parser.parse_args()

    image = Path(args.image).resolve()
    if not image.exists():
        raise SystemExit(f"{image} not found")
    server, health = start_server()
    ask = not args.no_ask
    if ask and not health.get("ask_available"):
        print("The local LLM is not available (start Ollama with qwen3:4b); recording without Ask.")
        ask = False
    try:
        # Record at about the GIF's width, so the text is barely scaled and stays sharp.
        frames = record(image, width=args.width + 40, height=round((args.width + 40) * 1.15), ask=ask)
    finally:
        server.terminate()
    out = REPO / args.out
    write_gif(frames, out, args.width)
    seconds = sum(ms for _, ms in frames) / 1000
    print(f"Wrote {out}: {len(frames)} frames, {seconds:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
