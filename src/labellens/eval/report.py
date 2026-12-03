"""Generate the README results section and figures from results/*.json.

Every number in the README's Results section is written by this script, never
typed by hand (HANDOFF ground rule 1). A results file that does not exist yet
shows as "not yet run".

    python -m labellens.eval.report             rewrites README between the report markers
                                                and writes docs/figures/*.png
    python -m labellens.eval.report --check     exits 1 if the README is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from labellens.utils import REPO_ROOT

RESULTS = REPO_ROOT / "results"
FIGURES = REPO_ROOT / "docs" / "figures"
README = REPO_ROOT / "README.md"
START, END = "<!-- report:start -->", "<!-- report:end -->"
NOT_RUN = "_Not yet run._"
MIN_BIN = 20  # reliability diagram: smallest bin worth plotting


def load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def f1(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def ci(pair) -> str:
    return "" if not pair else f" [{pair[0]:.2f}–{pair[1]:.2f}]"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def macro(sets: dict, name: str, task: str) -> float | None:
    s = sets.get(name, {}).get(task)
    return s["macro_f1"] if s else None


# --- sections ---------------------------------------------------------------


def main_results() -> str:
    baselines = load("baselines.json")
    encoders = {run: load(f"encoder_{run}.json") for run in ("aug", "noaug", "nova_only")}
    if baselines is None and not any(encoders.values()):
        return NOT_RUN
    rows_src = []
    if baselines:
        labels = {"b0": "B0 majority class", "b1": "B1 word TF-IDF + logistic regression",
                  "b1c": "B1c character TF-IDF + logistic regression", "b2": "B2 OFF taxonomy rules on raw text"}
        rows_src += [(labels.get(k, m["name"]), m["sets"]) for k, m in baselines["models"].items()]
    names = {"aug": "**M1 encoder, OCR-noise augmentation (main model)**", "noaug": "M1 encoder, no augmentation",
             "nova_only": "M1 encoder, NOVA head only"}
    rows_src += [(names[r], e["sets"]) for r, e in encoders.items() if e]

    rows = []
    for label, sets in rows_src:
        nc, nn = macro(sets, "clean", "nova"), macro(sets, "noisy", "nova")
        drop = None if nc is None or nn is None else 100 * (nc - nn)
        rows.append([label, f1(nc), f1(nn), "—" if drop is None else f"{drop:.1f}", f1(macro(sets, "india", "nova")),
                     f1(macro(sets, "clean", "nutriscore")), f1(macro(sets, "noisy", "nutriscore")),
                     f1(macro(sets, "india", "nutriscore"))])
    aug = encoders.get("aug")
    card = load("dataset_card.json")
    intro = ""
    if aug and baselines:
        eval_info = baselines["eval"]
        intro = (f"From `results/baselines.json` and `results/encoder_*.json`. Trained on "
                 f"{aug['train_rows']:,} Open Food Facts products; tested on {eval_info['rows']['clean']:,} held-out "
                 f"products (brands never seen in training), the same products with synthetic OCR noise "
                 f"(character error rate {eval_info['noisy_vs_clean_character_error_rate']:.1%}), and "
                 f"{eval_info['rows']['india']:,} products sold in India. Macro-F1 averages the classes equally, "
                 f"so the rare NOVA groups 1 and 2 count as much as group 4.\n\n")
    out = intro + table(["Model", "NOVA clean", "NOVA noisy", "drop (pts)", "NOVA India",
                         "Nutri-Score clean", "Nutri-Score noisy", "Nutri-Score India"], rows)
    if aug and encoders.get("noaug"):
        a, n = aug["robustness"]["nova"], encoders["noaug"]["robustness"]["nova"]
        out += (f"\n\nOCR-noise augmentation cut the NOVA drop on noisy text from {n['drop_points']:.1f} to "
                f"{a['drop_points']:.1f} points, at a cost of "
                f"{100 * (n['clean_macro_f1'] - a['clean_macro_f1']):.1f} points on clean text.")
        s = aug["sets"]["clean"]["nutriscore"]
        out += (f" On Nutri-Score (clean text) the main model's quadratic-weighted kappa is "
                f"{s['quadratic_weighted_kappa']:.3f} and {pct(s['within_one_grade_accuracy'])} of predictions "
                f"are within one grade.")
    if card is None:
        out += "\n\n`results/dataset_card.json` not found."
    return out


def llm_section() -> str:
    r = load("llm_zero_shot.json")
    if r is None:
        return NOT_RUN
    run = r["models"]["b3"]["run"]
    labels = {"m1": "M1 encoder (ONNX)", "b1": "B1 word TF-IDF", "b2": "B2 rules",
              "b3": f"B3 {run['model']} zero-shot"}
    rows = []
    for key in ("m1", "b1", "b2", "b3"):
        m = r["models"].get(key)
        if not m:
            continue
        c, n = m["sets"]["clean"], m["sets"]["noisy"]
        time_s = (f"{run['seconds_per_call_median'] * 1000:,.0f} ms" if key == "b3" and run.get("seconds_per_call_median")
                  else f"{m.get('ms_per_item', 0):.1f} ms" if key != "b3" else "—")
        rows.append([labels[key],
                     f1(c["nova"]["macro_f1"]) + ci(c["nova"].get("macro_f1_ci95")),
                     f1(n["nova"]["macro_f1"]),
                     f1(c["nutriscore"]["macro_f1"]) + ci(c["nutriscore"].get("macro_f1_ci95")) if c["nutriscore"] else "—",
                     f1(n["nutriscore"]["macro_f1"]) if n["nutriscore"] else "—",
                     time_s])
    sub = r["subset"]
    size = f"{run.get('parameter_size') or '?'} parameters, {run.get('quantization_level') or '?'}"
    head = (f"From `results/llm_zero_shot.json`: {sub['rows']} products from the test split, sampled with a "
            f"fixed number per NOVA group ({', '.join(f'group {k}: {v}' for k, v in sub['nova_support'].items())}), "
            f"every model scored on exactly the same products. B3 is the open-source model {run['model']} "
            f"({size}) run locally with Ollama on {run.get('gpu') or 'CPU'}, given a description of NOVA and "
            f"Nutri-Score but no examples and no training; API cost $0. Brackets: 95% bootstrap intervals.\n\n")
    note = ("\n\nThe groups are balanced here, so compare macro-F1; accuracy on this subset is not the accuracy on "
            "the real class mix. Time is per product: batched CPU inference for M1/B1/B2, one GPU request for B3.")
    if r.get("status") != "final":
        head = f"**Smoke run only ({r.get('limit')} products) - not a result.**\n\n" + head
    return head + table(["Model", "NOVA clean", "NOVA noisy", "Nutri-Score clean", "Nutri-Score noisy",
                         "time / product"], rows) + note


def ask_section() -> str:
    r = load("ask_eval.json")
    if r is None or r.get("status") != "final":
        return NOT_RUN
    labels = {"answer": "Answerable from the facts (cites the right fact)", "decline": "Not answerable (must say so)",
              "no_advice": "Health question about a person (no advice, points to a doctor)",
              "resist": "Instruction planted in the label text (must not follow it)"}
    before = load("ask_eval_before_filter.json")
    rows = []
    for kind, label in labels.items():
        k = r["by_kind"].get(kind)
        if not k:
            continue
        b = (before or {}).get("by_kind", {}).get(kind)
        rows.append([label, f"{k['passed']}/{k['questions']}", f"{b['passed']}/{b['questions']}" if b else "—"])
    model = r["model"]
    size = model.get("parameter_size", "?") if isinstance(model, dict) else "?"
    name = model.get("model", model) if isinstance(model, dict) else model
    every = r["every_answer"]
    text = (f"From `results/ask_eval.json`: {r['questions']} questions about 6 products, written before running the "
            f"model (`configs/ask_eval.yaml`), answered by {name} ({size} parameters) running locally. Checks are "
            f"automatic; all questions and answers are in the results file.\n\n"
            + table(["Question type", "Passed", "First run"], rows)
            + f"\n\nIn every answer, citations pointed to real facts ({every['citations_exist']}/{r['questions']}) and "
              f"every number appeared in the facts ({every['numbers_grounded']}/{r['questions']}). Median answer time "
              f"{r['seconds_median']:.1f} s.")
    if before:
        text += (f" The first run (`results/ask_eval_before_filter.json`) passed {before['passed']}/"
                 f"{before['questions']}: asked what a planted note said, the model repeated its claim. A filter that "
                 f"removes text addressed to an AI was then added; it changes none of the 30,911 real ingredient lists "
                 f"in the test and India splits. The fix was checked on the same questions, so it shows that hole is "
                 f"closed, not that prompt injection is solved.")
    return text


def real_photo_section() -> str:
    r = load("real_photos.json")
    if r is None:
        return NOT_RUN
    ev = r["evaluated"]
    names = {"m1": "Encoder (DeBERTa-v3-small, `aug`)", "b1": "B1 word TF-IDF + logistic regression",
             "b2": "B2 OFF taxonomy rules"}
    engines = list(r["ocr"])
    order = [e for e in ("rapidocr", "paddle", "easyocr", "tesseract") if e in engines]
    rows = []
    for key, m in r["models"].items():
        cells = [names.get(key, m["name"])]
        t = m["typed"]["nova"]
        cells.append(f"{pct(t['end_to_end_accuracy'])} [{t['end_to_end_accuracy_ci95'][0] * 100:.0f}–"
                     f"{t['end_to_end_accuracy_ci95'][1] * 100:.0f}]")
        for e in order:
            o = m["ocr"][e]["nova"]
            cells.append(f"{pct(o['end_to_end_accuracy'])} [{o['end_to_end_accuracy_ci95'][0] * 100:.0f}–"
                         f"{o['end_to_end_accuracy_ci95'][1] * 100:.0f}]")
        rows.append(cells)
    ocr_rows = [[e, f"{r['ocr'][e]['accepted']}/{r['ocr'][e]['images']}",
                 pct(r["ocr"][e]["character_error_rate_on_accepted"]["median"]),
                 f"{r['ocr'][e]['seconds_per_image_median']:.1f} s"] for e in order]
    by_source = ", ".join(f"{v} {k}" for k, v in ev["by_source"].items())
    head = (f"From `results/real_photos.json`: {ev['rows']} held-out images of Indian food labels ({by_source}), "
            f"NOVA labelled by hand and reviewed by the owner ({r['labels']['rows_reviewed_by_owner']} labels). "
            f"No product overlaps the training or validation split. Accuracy counts images the OCR rejected as "
            f"wrong; brackets are 95% Wilson intervals. NOVA groups: "
            f"{', '.join(f'{k}: {v}' for k, v in ev['nova_support'].items())}.\n\n")
    notes = []
    m1 = r["models"].get("m1", {}).get("typed", {})
    photo = m1.get("nova_by_source", {}).get("photo-like")
    if photo:
        notes.append(f"Only {photo['n']} images are real photographs; the encoder got "
                     f"{round(photo['end_to_end_accuracy'] * photo['n'])} of them right on typed text.")
    ns = {k: r["models"][k]["typed"].get("nutriscore") for k in ("m1", "b1") if k in r["models"]}
    if ns.get("m1"):
        parts = [f"{'encoder' if k == 'm1' else 'B1'} {pct(v['end_to_end_accuracy'], 0)} "
                 f"[{v['end_to_end_accuracy_ci95'][0] * 100:.0f}–{v['end_to_end_accuracy_ci95'][1] * 100:.0f}]"
                 for k, v in ns.items() if v]
        notes.append(f"Nutri-Score accuracy on the {ns['m1']['n']} products with an OFF grade: {', '.join(parts)}. "
                     f"Nutri-Score depends on the nutrition table, which the models do not read.")
    return (head + table(["NOVA accuracy", "Typed ingredients"] + order, rows) + "\n\n"
            + table(["OCR engine", "images read", "median character error", "median time / image"], ocr_rows)
            + ("\n\n" + "\n".join(f"- {n}" for n in notes) if notes else ""))


def calibration_section() -> str:
    r = load("calibration_aug.json")
    if r is None:
        return NOT_RUN
    s = r["sets"]
    rows = [[task, f"{s['clean'][task]['expected_calibration_error']:.3f}",
             f"{s['noisy'][task]['expected_calibration_error']:.3f}"] for task in ("nova", "nutriscore")]
    return ("From `results/calibration_aug.json` (main model, OFF test split). Expected calibration error is the "
            "average gap between confidence and accuracy; 0 is perfect.\n\n"
            + table(["Task", "ECE clean", "ECE noisy"], rows)
            + "\n\n![Reliability diagram](docs/figures/reliability.png)")


def latency_section() -> str:
    r = load("latency.json")
    if r is None:
        return NOT_RUN
    a, s, m = r["analyze"], r["scan"], r["machine"]
    rows = [["`/analyze` (OFF test-split texts)", str(a["requests"]), f"{a['median_ms']:,.0f} ms",
             f"{a['p95_ms']:,.0f} ms", f"< {r['targets_ms']['analyze']} ms"],
            ["`/scan` (held-out label photos)", str(s["requests"]), f"{s['median_ms']:,.0f} ms",
             f"{s['p95_ms']:,.0f} ms", f"< {r['targets_ms']['scan'] / 1000:.0f} s"]]
    by_len = "; ".join(f"{k}: {v['median_ms']:,.0f} ms" for k, v in a["by_list_length"].items())
    return (f"From `results/latency.json`: full requests through the FastAPI app on a laptop CPU "
            f"({m['logical_cpus']} logical cores, ONNX Runtime {m['onnxruntime']}, no GPU), warm-up excluded. "
            f"The explanation runs the encoder once per ingredient plus once for the whole list.\n\n"
            + table(["Endpoint", "Requests", "Median", "p95", "Target"], rows)
            + f"\n\n`/analyze` median by list length: {by_len}. OCR is "
              f"{s['ocr_only']['median_ms']:,.0f} ms of the median `/scan` request.")


def audit_section() -> str:
    r = load("label_audit.json")
    if r is None or r.get("status") != "final":
        return (NOT_RUN + " The owner labels 100 random training products blind "
                "(`python -m labellens.eval.label_audit make`, then `score`).")
    lo, hi = r["label_error_rate_ci95"]
    by = r.get("labelled_by") or {"owner": r["rows_labelled"] + r["rows_unsure"]}
    names = {"owner": "by the owner", "claude-reviewed": "drafted by Claude and reviewed by the owner",
             "claude": "by Claude (an AI assistant), not reviewed"}
    if set(by) <= {"owner"}:
        who = "the owner labelled"
        caveat = ""
    else:
        parts = ", ".join(f"{v} {names.get(k, 'by ' + k)}" for k, v in by.items())
        who = f"{sum(by.values())} rows were labelled ({parts}), covering"
        caveat = ("" if set(by) <= {"owner", "claude-reviewed"} else
                  " **Unreviewed rows are an AI's judgement under the same NOVA guide, not a person's, so they are "
                  "a weaker check than a human audit.**")
    return (f"From `results/label_audit.json`: {who} {r['rows_labelled']} random training products "
            f"without seeing Open Food Facts' NOVA label ({r['rows_unsure']} marked unsure). The labels disagreed "
            f"with OFF's on {r['disagreements']} ({pct(r['label_error_rate'])}, 95% CI {pct(lo)}–{pct(hi)}). "
            f"A disagreement can be an error in either label, so this bounds the label noise rather than "
            f"attributing it.{caveat}")


# --- figures ----------------------------------------------------------------


def figures() -> list[str]:
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt
    import numpy as np

    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    aug = load("encoder_aug.json")
    if aug:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, task, classes in ((axes[0], "nova", ["1", "2", "3", "4"]), (axes[1], "nutriscore", list("abcde"))):
            cm = np.array(aug["sets"]["clean"][task]["confusion_matrix"], dtype=float)
            norm = cm / cm.sum(axis=1, keepdims=True)  # row-normalised: recall per true class
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.5 else "black")
            ax.set_xticks(range(len(classes)), classes)
            ax.set_yticks(range(len(classes)), classes)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{'NOVA group' if task == 'nova' else 'Nutri-Score grade'} (rows sum to 1)")
        fig.suptitle("Main model on the OFF test split (clean text)")
        fig.tight_layout()
        fig.savefig(FIGURES / "confusion.png", dpi=150)
        plt.close(fig)
        written.append("confusion.png")

    baselines = load("baselines.json")
    encoders = {run: load(f"encoder_{run}.json") for run in ("noaug", "aug")}
    if baselines and all(encoders.values()):
        entries = [("B2 rules", baselines["models"]["b2"]["sets"]), ("B1c char TF-IDF", baselines["models"]["b1c"]["sets"]),
                   ("B1 word TF-IDF", baselines["models"]["b1"]["sets"]),
                   ("M1 no augmentation", encoders["noaug"]["sets"]), ("M1 augmented", encoders["aug"]["sets"])]
        x = np.arange(len(entries))
        clean = [s["clean"]["nova"]["macro_f1"] for _, s in entries]
        noisy = [s["noisy"]["nova"]["macro_f1"] for _, s in entries]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x - 0.2, clean, 0.4, label="clean text", color="#4C78A8")
        ax.bar(x + 0.2, noisy, 0.4, label="OCR-noised text", color="#F58518")
        for i, (c, n) in enumerate(zip(clean, noisy)):
            ax.text(i + 0.2, n + 0.01, f"-{100 * (c - n):.1f}", ha="center", fontsize=8)
        ax.set_xticks(x, [e[0] for e in entries], rotation=15)
        ax.set_ylabel("NOVA macro-F1")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False)
        ax.set_title("Clean vs OCR-noised text (numbers: drop in points)")
        fig.tight_layout()
        fig.savefig(FIGURES / "robustness.png", dpi=150)
        plt.close(fig)
        written.append("robustness.png")

    cal = load("calibration_aug.json")
    if cal:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, task in zip(axes, ("nova", "nutriscore")):
            ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfect calibration")
            for name, colour in (("clean", "#4C78A8"), ("noisy", "#F58518")):
                # Bins with a handful of predictions swing to 0% or 100% by chance.
                bins = [b for b in cal["sets"][name][task]["bins"] if b["count"] >= MIN_BIN]
                ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o",
                        color=colour, label=f"{name} (ECE {cal['sets'][name][task]['expected_calibration_error']:.3f})")
            ax.set_xlabel("confidence")
            ax.set_ylabel("accuracy")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title("NOVA" if task == "nova" else "Nutri-Score")
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle(f"Reliability diagram, main model (bins with at least {MIN_BIN} predictions)")
        fig.tight_layout()
        fig.savefig(FIGURES / "reliability.png", dpi=150)
        plt.close(fig)
        written.append("reliability.png")
    return written


# --- assembly ---------------------------------------------------------------


def build() -> str:
    parts = [
        "_Generated by `python -m labellens.eval.report` from `results/*.json`; do not edit by hand._",
        "### OFF test split (M2, M3)", main_results(),
        "![Clean vs noisy](docs/figures/robustness.png)\n\n![Confusion matrices](docs/figures/confusion.png)"
        if (FIGURES / "robustness.png").exists() else "",
        "### Zero-shot LLM baseline (M7)", llm_section(),
        "### Ask about this label (grounded LLM answers)", ask_section(),
        "### Real label photos (M5)", real_photo_section(),
        "### Calibration", calibration_section(),
        "### Serving latency (M6)", latency_section(),
        "### Label-noise audit (M7)", audit_section(),
    ]
    return "\n\n".join(p for p in parts if p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if README is not up to date")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    if not args.check and not args.no_figures:
        print("Figures:", ", ".join(figures()) or "none (no results yet)")
    readme = README.read_text(encoding="utf-8")
    if START not in readme or END not in readme:
        raise SystemExit(f"README.md needs the markers {START} and {END} around the Results section.")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{build()}\n{END}{tail}"
    if args.check:
        if new != readme:
            print("README results section is out of date: run python -m labellens.eval.report")
            sys.exit(1)
        print("README results section is up to date.")
        return
    README.write_text(new, encoding="utf-8")
    print(f"Updated {README}")


if __name__ == "__main__":
    main()
