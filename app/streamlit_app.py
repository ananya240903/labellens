"""LabelLens web UI. A thin client: every prediction comes from the FastAPI
service, so the model is loaded once (in the API) and the UI holds no ML code.

Run (API first):
    uvicorn labellens.api.main:app --port 8000
    streamlit run app/streamlit_app.py

LABELLENS_API_URL points the UI at the API (default http://localhost:8000).
"""

from __future__ import annotations

import html
import os

import requests
import streamlit as st

API_URL = os.environ.get("LABELLENS_API_URL", "http://localhost:8000").rstrip("/")

NOVA_NAMES = {
    1: "Unprocessed or minimally processed",
    2: "Processed culinary ingredient",
    3: "Processed food",
    4: "Ultra-processed",
}
NOVA_COLOURS = {1: "#2e7d32", 2: "#9e9d24", 3: "#ef6c00", 4: "#c62828"}
NUTRI_COLOURS = {"a": "#038141", "b": "#85bb2f", "c": "#fecb02", "d": "#ee8100", "e": "#e63e11"}
LOW_CONFIDENCE = 0.6


def call_api(path: str, **kwargs) -> dict | None:
    try:
        r = requests.post(f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"Cannot reach the LabelLens API at {API_URL}. Is it running?")
        return None
    if r.status_code != 200:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"The API returned {r.status_code}: {detail}")
        return None
    return r.json()


def badge(text: str, colour: str) -> str:
    return (f"<span style='background:{colour};color:white;padding:0.25rem 0.7rem;border-radius:0.4rem;"
            f"font-weight:600;font-size:1.4rem'>{html.escape(text)}</span>")


def highlighted_list(result: dict) -> str:
    """The ingredient list in label order, each item shaded by how strongly it
    pushed the NOVA verdict (red = towards it, blue = away from it)."""
    text = result["ingredients_text"]
    # Back into label order. An ingredient listed twice ("palm oil" in the main
    # list and in a topping) gets each of its occurrences, not the first one twice.
    taken: set[int] = set()

    def position(item: dict) -> int:
        start = text.find(item["text"])
        while start in taken:
            start = text.find(item["text"], start + 1)
        taken.add(start)
        return start if start >= 0 else len(text)

    items = sorted(result["ingredients"], key=position)
    measured = [abs(i["influence"]) for i in items if i["influence"] is not None]
    scale = max(measured) if measured and max(measured) > 0 else 1.0
    spans = []
    for item in items:
        value = item["influence"] or 0.0
        alpha = min(abs(value) / scale, 1.0) * 0.6
        colour = f"rgba(198,40,40,{alpha:.2f})" if value > 0 else f"rgba(21,101,192,{alpha:.2f})"
        tip = html.escape(item["note"] or "", quote=True)
        spans.append(f"<span title='{tip}' style='background:{colour};padding:0.1rem 0.2rem;"
                     f"border-radius:0.25rem'>{html.escape(item['text'])}</span>")
    return "<div style='line-height:2.1'>" + ", ".join(spans) + "</div>"


def show(result: dict) -> None:
    if result["status"] != "ok":
        st.warning(f"Could not read this label: {result['reason']}.")
        st.info("Retake the photo: lay the packet flat, avoid glare, and fill the frame with the ingredient list.")
        if result.get("ingredients_text"):
            with st.expander("What the OCR read"):
                st.write(result["ingredients_text"])
        return

    nova, nutri = result["nova"], result["nutriscore"]
    left, right = st.columns(2)
    with left:
        st.caption("Processing level (NOVA)")
        st.markdown(badge(f"NOVA {nova['group']}", NOVA_COLOURS[nova["group"]]), unsafe_allow_html=True)
        st.write(f"**{NOVA_NAMES[nova['group']]}** · confidence {nova['confidence']:.0%}")
    with right:
        st.caption("Nutrition grade (Nutri-Score, from ingredients only)")
        st.markdown(badge(nutri["grade"].upper(), NUTRI_COLOURS[nutri["grade"]]), unsafe_allow_html=True)
        st.write(f"confidence {nutri['confidence']:.0%}")
    if nova["confidence"] < LOW_CONFIDENCE:
        st.warning("The model is unsure about the processing level; treat this verdict with caution.")
    if nutri["confidence"] < LOW_CONFIDENCE:
        st.caption("Nutri-Score is estimated without the nutrition table, so it is often uncertain.")

    st.subheader("Ingredients")
    st.markdown(highlighted_list(result), unsafe_allow_html=True)
    st.caption("Red: pushed the model towards its NOVA verdict. Blue: pulled away from it. "
               "Hover over an ingredient for a note.")

    rows = [{"ingredient": i["text"],
             "influence": None if i["influence"] is None else round(i["influence"], 2),
             "note": i["note"] or ""}
            for i in result["ingredients"][:8]]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")

    with st.expander("Details"):
        if result.get("ocr"):
            ocr = result["ocr"]
            conf = f"{ocr['confidence']:.2f}" if ocr["confidence"] is not None else "n/a"
            st.write(f"OCR engine: {ocr['engine']}, confidence {conf}")
        st.write(f"Timings (ms): {result['timings_ms']}")
        st.json(result, expanded=False)


def main() -> None:
    st.set_page_config(page_title="LabelLens", page_icon="🔍", layout="centered")
    st.title("LabelLens")
    st.write("Photograph the ingredient list on a food packet to estimate how processed it is "
             "(NOVA 1–4) and its nutrition grade (Nutri-Score A–E).")

    camera, upload, paste = st.tabs(["Take photo", "Upload photo", "Paste text"])
    result = None
    with camera:
        # Browsers only allow camera access on https:// or localhost. On a phone
        # opening http://<laptop-ip>:8501, use "Upload photo": it offers the camera too.
        shot = st.camera_input("Ingredient list")
        if shot is not None:
            with st.spinner("Reading the label..."):
                result = call_api("/scan", files={"image": ("camera.jpg", shot.getvalue(), "image/jpeg")})
    with upload:
        file = st.file_uploader("Photo of the ingredient list", type=["jpg", "jpeg", "png", "webp"])
        if file is not None:
            st.image(file, caption="Your photo", width=360)  # so the user can check what is being read
            with st.spinner("Reading the label..."):
                result = call_api("/scan", files={"image": (file.name, file.getvalue(), file.type or "image/jpeg")})
    with paste:
        text = st.text_area("Ingredient list", placeholder="Wheat flour, sugar, palm oil, emulsifier (INS 322)...")
        if st.button("Analyse", disabled=not text.strip()):
            result = call_api("/analyze", json={"text": text})

    if result:
        show(result)

    st.divider()
    st.caption("Informational only: an estimate from the ingredient list, not dietary or medical advice. "
               "Trained on data from Open Food Facts (ODbL).")


main()
