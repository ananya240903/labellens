"""LabelLens web UI. A thin client: every prediction comes from the FastAPI
service, so the model is loaded once (in the API) and the UI holds no ML code.

Run (API first):
    uvicorn labellens.api.main:app --port 8000
    streamlit run app/streamlit_app.py

LABELLENS_API_URL points the UI at the API (default http://localhost:8000).
"""

from __future__ import annotations

import hashlib
import html
import os
from pathlib import Path

import requests
import streamlit as st
import streamlit.components.v1 as components

from presentation import (NOVA, NOVA_COLOURS, NUTRI_COLOURS, NUTRISCORE, certainty, flagged_ingredients,
                          label_order, plain_note, top_reasons)

API_URL = os.environ.get("LABELLENS_API_URL", "http://localhost:8000").rstrip("/")
REPO_URL = "https://github.com/ananya240903/labellens"
EXAMPLES_DIR = Path(__file__).parent / "examples"

# One-tap examples so anyone can try the app without a packet in hand. The
# photo is a real phone photo; the text lists are typical Indian labels.
EXAMPLES = [
    ("Brownie (photo)", "image", "brownie.jpg"),
    ("Curd", "text", "Pasteurised toned milk, active lactic cultures"),
    ("Mustard oil", "text", "Mustard oil"),
    ("Idli batter", "text", "Rice, urad dal, salt, water"),
    ("Chocolate milk", "text", "Toned milk, sugar, cocoa solids, emulsifier (INS 322), stabiliser (INS 407), "
                               "added flavour (vanilla)"),
]


# --- talking to the API -------------------------------------------------------


def call_api(path: str, **kwargs) -> dict | None:
    try:
        r = requests.post(f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"Cannot reach the LabelLens service at {API_URL}. Is the API running?")
        return None
    if r.status_code != 200:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"The service returned an error ({r.status_code}): {detail}")
        return None
    return r.json()


def analyse_photo(data: bytes, name: str, label: str, slot: str | None = None) -> None:
    """Scan a photo. Streamlit re-runs this script on every click, and a photo
    stays in its uploader afterwards, so each input (`slot`) remembers the last
    photo it sent and only a NEW photo is scanned. slot=None always scans
    (an example button that was just clicked)."""
    key = hashlib.sha1(data).hexdigest()
    seen = st.session_state.setdefault("scanned", {})
    if slot is not None and seen.get(slot) == key:
        return
    with st.spinner("Reading the label (a couple of seconds)…"):
        result = call_api("/scan", files={"image": (name, data, "image/jpeg")})
    if result is not None:
        if slot is not None:
            seen[slot] = key
        st.session_state.update(result=result, photo=data, source=label, scroll=True)


def analyse_text(text: str, label: str, keep_photo: bool = False) -> None:
    """keep_photo: a correction of a scanned photo keeps showing that photo."""
    with st.spinner("Analysing…"):
        result = call_api("/analyze", json={"text": text})
    if result is not None:
        st.session_state.update(result=result, source=label, scroll=True)
        if not keep_photo:
            st.session_state["photo"] = None


# --- display ------------------------------------------------------------------


def badge(text: str, colour: str, dark_text: bool = False) -> str:
    fg = "#222" if dark_text else "white"
    return (f"<span style='background:{colour};color:{fg};padding:0.3rem 0.8rem;border-radius:0.5rem;"
            f"font-weight:700;font-size:1.6rem;display:inline-block'>{html.escape(text)}</span>")


def chips(items: list[str]) -> str:
    return " ".join(f"<span style='border:1px solid #c6282855;background:#c628280f;border-radius:1rem;"
                    f"padding:0.1rem 0.6rem;margin:0.15rem;display:inline-block;font-size:0.9rem'>"
                    f"{html.escape(i)}</span>" for i in items)


def highlighted_list(result: dict) -> str:
    """The ingredient list in label order, each item shaded by how strongly it
    pushed the NOVA verdict (red = towards it, blue = away from it)."""
    items = label_order(result)
    measured = [abs(i["influence"]) for i in items if i["influence"] is not None]
    scale = max(measured) if measured and max(measured) > 0 else 1.0
    spans = []
    for item in items:
        value = item["influence"] or 0.0
        alpha = min(abs(value) / scale, 1.0) * 0.6
        colour = f"rgba(198,40,40,{alpha:.2f})" if value > 0 else f"rgba(21,101,192,{alpha:.2f})"
        tip = html.escape(plain_note(item["note"]) or "", quote=True)
        spans.append(f"<span title='{tip}' style='background:{colour};padding:0.1rem 0.2rem;"
                     f"border-radius:0.25rem'>{html.escape(item['text'])}</span>")
    return "<div style='line-height:2.1'>" + ", ".join(spans) + "</div>"


NOT_FOOD = "this does not look like a food ingredient list"


def show_unreadable(result: dict) -> None:
    if (result.get("reason") or "").startswith(NOT_FOOD):
        # Readable text that is not an ingredient list (a document, a slide, a
        # menu) or a label in another language. Answering anyway would be a guess.
        st.warning("This doesn't look like a food ingredient list, so LabelLens won't guess a score for it.")
        st.markdown("LabelLens reads the **ingredients** section printed on food packets (in English), for "
                    "example *\"Ingredients: wheat flour, sugar, palm oil, emulsifier (INS 322)\"*. "
                    "Photograph that part of the packet, or try one of the examples above.")
        with st.expander("What was read from the photo"):
            st.write(result.get("ingredients_text") or "(nothing)")
        return
    st.warning(f"Could not read this label: {result['reason']}.")
    st.markdown("**Tips for a better photo:** lay the packet flat, avoid glare from lights, "
                "and fill the frame with the ingredient list.")
    st.markdown("Or type the ingredients yourself:")
    with st.form("type_instead"):
        typed = st.text_area("Ingredients", value=result.get("ingredients_text") or "", height=100)
        if st.form_submit_button("Analyse", type="primary") and typed.strip():
            analyse_text(typed, "typed after an unreadable photo")
            st.rerun()


def scroll_to_result() -> None:
    """Bring a NEW result into view. On a phone it appears below the inputs, off
    screen, and the page would otherwise look as if nothing happened. The
    component's iframe is same-origin, so it can scroll the page around it."""
    if not st.session_state.pop("scroll", False):
        return
    components.html("<script>const a = window.parent.document.getElementById('result-anchor');"
                    "if (a) { a.scrollIntoView({behavior: 'smooth', block: 'start'}); }</script>", height=0)


def show(result: dict) -> None:
    st.divider()
    st.markdown("<div id='result-anchor'></div>", unsafe_allow_html=True)
    scroll_to_result()
    if result["status"] != "ok":
        show_unreadable(result)
        return

    nova, nutri = result["nova"], result["nutriscore"]
    title, meaning = NOVA[nova["group"]]

    # Verdict first: on a phone the columns stack, and the photo (which the
    # visitor has just taken) would otherwise fill the screen above the answer.
    if st.session_state.get("photo"):
        verdict, side = st.columns([2.2, 1])
        side.image(st.session_state["photo"], caption="Scanned photo", width="stretch")
    else:
        verdict = st.container()
    with verdict:
        st.caption(f"Result for: {st.session_state.get('source', '')}")
        group = nova["group"]
        st.markdown(f"{badge(f'NOVA {group}', NOVA_COLOURS[group])} &nbsp; **{title}**", unsafe_allow_html=True)
        st.write(meaning)
        st.caption(f"Processing level · the model is {certainty(nova['confidence'])} "
                   f"({nova['confidence']:.0%})")
        grade = nutri["grade"]
        st.markdown(f"{badge(grade.upper(), NUTRI_COLOURS[grade], dark_text=grade == 'c')} &nbsp; "
                    f"**Nutri-Score {grade.upper()}**", unsafe_allow_html=True)
        st.write(NUTRISCORE[grade])
        st.caption(f"Estimated from the ingredients only (the official score uses the nutrition table), "
                   f"so treat it as rough · the model is {certainty(nutri['confidence'])} ({nutri['confidence']:.0%})")
    if nova["confidence"] < 0.6:
        st.warning("The model is unsure about the processing level. Check the ingredient text below; "
                   "if the photo was misread, correct it and re-analyse.")

    reasons = top_reasons(result)
    if reasons:
        st.subheader("Why")
        for r in reasons:
            st.markdown(f"- **{html.escape(r['ingredient'])}** — {html.escape(r['why'])}")
    flagged = flagged_ingredients(result)
    if flagged:
        st.markdown("**Additives and ultra-processed ingredients on this label**")
        st.markdown(chips(flagged), unsafe_allow_html=True)
        st.caption("Looked up in Open Food Facts' ingredient lists, separately from the model.")

    st.subheader("The whole list")
    st.markdown(highlighted_list(result), unsafe_allow_html=True)
    st.caption("Red: pushed the model towards its verdict. Blue: pulled away from it. "
               "On a computer, hover over an ingredient for a note.")

    if result.get("ocr"):
        with st.expander("Did the camera misread something? Edit the text and re-analyse"):
            with st.form("correct_ocr"):
                corrected = st.text_area("Ingredients as read from the photo", value=result["ingredients_text"],
                                         height=150)
                if st.form_submit_button("Re-analyse", type="primary") and corrected.strip():
                    analyse_text(corrected, "your corrected text", keep_photo=True)
                    st.rerun()

    with st.expander("Details for the curious"):
        st.markdown("**Influence of each ingredient** (drop in the model's log-odds for its verdict when "
                    "the ingredient is removed; positive = pushed towards it)")
        st.dataframe([{"ingredient": i["text"],
                       "influence": None if i["influence"] is None else round(i["influence"], 2),
                       "note": i["note"] or ""} for i in result["ingredients"]],
                     hide_index=True, width="stretch")
        if result.get("ocr"):
            ocr = result["ocr"]
            conf = f"{ocr['confidence']:.2f}" if ocr["confidence"] is not None else "n/a"
            st.write(f"OCR engine: {ocr['engine']}, confidence {conf}")
        st.write(f"Time taken (ms): {result['timings_ms']}")
        st.json(result, expanded=False)


def about() -> None:
    with st.sidebar:
        st.header("About LabelLens")
        st.write("LabelLens reads the ingredient list on a food packet and estimates two things: how "
                 "processed the food is (the NOVA scale, 1–4) and its nutrition grade (Nutri-Score, A–E).")
        st.markdown("**How it works**\n"
                    "1. OCR reads the text in the photo.\n"
                    "2. The ingredient list is found and cleaned up.\n"
                    "3. A fine-tuned language model (DeBERTa-v3-small) predicts both scores.\n"
                    "4. Each ingredient is removed in turn to see how much it mattered.")
        st.markdown("**Limits**\n"
                    "- These are estimates. The model makes mistakes: for example, it calls plain whole "
                    "wheat flour 'processed'.\n"
                    "- The Nutri-Score is rough without the nutrition table.\n"
                    "- Blurry, curved or glossy photos may not be readable.")
        st.markdown(f"Accuracy, tests and code: [GitHub]({REPO_URL})")
        st.caption("Informational only, not dietary or medical advice. Trained on data from Open Food Facts (ODbL).")


# --- page -----------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="LabelLens", page_icon="🔍", layout="centered")
    about()
    st.title("LabelLens")
    st.write("Photograph the ingredient list on a food packet to see **how processed** it is and "
             "**which ingredients** make it so.")

    # Pills wrap onto one or two lines on a phone, where five buttons would stack
    # into a tall column and push the result off screen.
    examples = {label: (kind, value) for label, kind, value in EXAMPLES}
    choice = st.pills("No packet handy? Try an example:", list(examples), key="example")
    if choice and choice != st.session_state.get("example_shown"):
        kind, value = examples[choice]
        if kind == "image":
            analyse_photo((EXAMPLES_DIR / value).read_bytes(), value, f"example: {choice}")
        else:
            analyse_text(value, f"example: {choice}")
    st.session_state["example_shown"] = choice

    upload, camera, paste = st.tabs(["Upload photo", "Take photo", "Paste text"])
    with upload:
        # On a phone this also offers the camera, and works over plain http.
        file = st.file_uploader("Photo of the ingredient list", type=["jpg", "jpeg", "png", "webp"])
        if file is not None:
            analyse_photo(file.getvalue(), file.name, f"your photo ({file.name})", slot="upload")
    with camera:
        # Browsers allow live camera access only on https:// or localhost.
        st.caption("Live camera works on https:// pages or on this computer. On a phone, "
                   "use **Upload photo**, which also opens the camera.")
        shot = st.camera_input("Point at the ingredient list")
        if shot is not None:
            analyse_photo(shot.getvalue(), "camera.jpg", "your camera photo", slot="camera")
    with paste:
        with st.form("paste"):
            text = st.text_area("Ingredient list",
                                placeholder="Wheat flour, sugar, palm oil, emulsifier (INS 322)…")
            if st.form_submit_button("Analyse", type="primary") and text.strip():
                analyse_text(text, "pasted text")

    if st.session_state.get("result"):
        show(st.session_state["result"])

    st.divider()
    st.caption("Informational only: an estimate from the ingredient list, not dietary or medical advice.")


main()
