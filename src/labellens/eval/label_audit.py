"""Label-noise audit: how often is Open Food Facts' NOVA label wrong?

OFF computes NOVA with rules over crowd-entered ingredient lists, so some
training labels are wrong. This script samples 100 random training rows for
the owner to label by hand, then measures the disagreement.

The audit is BLIND: the sheet the owner fills in does not show OFF's label (it
goes to a separate key file), so the owner's judgement is not anchored by it.

    python -m labellens.eval.label_audit make     writes data/audit/label_audit.csv (to fill in)
                                                    and data/audit/label_audit_key.csv (do not open)
    python -m labellens.eval.label_audit score    writes results/label_audit.json

In label_audit.csv, fill `nova_owner` with 1-4 using docs/nova_guide.md, or
"?" when the list is too garbled to judge, and `labelled_by` with who decided
that row: "owner" (you labelled it), "claude-reviewed" (Claude drafted it and
you checked it) or "claude" (Claude's draft, unchecked). The result records the
split, so an unchecked AI draft is never reported as the owner's work. Only NOVA is
audited: Nutri-Score is computed from the nutrition table, which the dataset
does not include.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from labellens.eval.metrics import NOVA_CLASSES, wilson_interval
from labellens.utils import REPO_ROOT, load_config, write_result

AUDIT_DIR = REPO_ROOT / "data" / "audit"
SHEET = AUDIT_DIR / "label_audit.csv"
KEY = AUDIT_DIR / "label_audit_key.csv"
N_ROWS = 100
# labelled_by values: "owner" (labelled by hand), "claude-reviewed" (Claude's
# draft, checked by the owner), "claude" (Claude's draft, not checked).
HUMAN_CHECKED = {"owner", "claude-reviewed"}


def make(cfg: dict, n: int = N_ROWS, force: bool = False) -> None:
    from labellens.eval.run_eval import load_split

    if SHEET.exists() and not force:
        raise SystemExit(f"{SHEET} exists; it may hold your answers. Use --force to overwrite.")
    train = load_split(cfg, "train")
    # A plain random sample (not balanced): the question is how often a label
    # the model actually trains on is wrong.
    sample = train.sample(n=n, random_state=cfg["split"]["seed"]).reset_index(drop=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    sheet = pd.DataFrame({"row": range(1, n + 1), "code": sample["code"].astype(str),
                          "ingredients": sample["text_raw"], "nova_owner": "", "labelled_by": "", "notes": ""})
    sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")  # -sig: Excel opens it as UTF-8
    sample.assign(row=range(1, n + 1))[["row", "code", "nova_group"]].to_csv(KEY, index=False)
    print(f"Wrote {SHEET} ({n} rows to label) and {KEY}.")


def score(cfg: dict) -> None:
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    # Join on the row number only: Excel often saves barcodes as numbers
    # (0850514004304 -> 850514004304 or 8.51E+11), so the sheet's `code` column
    # cannot be trusted after an edit. The key file holds the real codes.
    key = pd.read_csv(KEY, dtype={"row": str, "code": str})
    sheet["row"] = sheet["row"].str.strip()
    df = sheet.drop(columns=["code"], errors="ignore").merge(key, on="row", how="inner", validate="one_to_one")
    if len(df) != len(key):
        raise SystemExit(f"{len(key) - len(df)} rows of the key are missing from {SHEET}; was a row deleted?")
    answer = df["nova_owner"].str.strip()
    labelled = answer.isin([str(c) for c in NOVA_CLASSES])
    unsure = answer == "?"
    blank = ~(labelled | unsure)

    # Who made each decision. A blank means the sheet's owner filled it in by hand.
    if "labelled_by" not in df.columns:
        df["labelled_by"] = ""
    who = df.loc[~blank, "labelled_by"].str.strip().str.lower().replace("", "owner")
    by = {k: int(v) for k, v in who.value_counts().items()}

    rows = df[labelled]
    owner = rows["nova_owner"].astype(int).to_numpy()
    off = rows["nova_group"].to_numpy()
    disagree = int((owner != off).sum())
    complete = not blank.any()
    confusion = pd.crosstab(pd.Categorical(off, NOVA_CLASSES), pd.Categorical(owner, NOVA_CLASSES), dropna=False)

    payload = {
        "status": "final" if complete else "incomplete",
        "status_note": ("all rows answered" if complete else
                        f"{int(blank.sum())} rows still blank: do not quote these numbers"),
        "design": "blind: each row was labelled from the ingredient list without seeing OFF's label",
        "labelled_by": by,
        "labelled_by_note": (
            "all rows labelled by the owner" if set(by) <= {"owner"} else
            "every row was labelled or checked by the owner (claude-reviewed = drafted by Claude, then reviewed "
            "and if needed corrected by the owner)" if set(by) <= HUMAN_CHECKED else
            "some or all rows were labelled by Claude (an AI assistant) and not reviewed by the owner; "
            "an AI judgement is a weaker check than a person's"),
        "rows_sampled": int(len(df)),
        "rows_labelled": int(labelled.sum()),
        "rows_unsure": int(unsure.sum()),
        "rows_blank": int(blank.sum()),
        "disagreements": disagree,
        "label_error_rate": disagree / len(rows) if len(rows) else None,
        "label_error_rate_ci95": wilson_interval(disagree, len(rows)),
        "off_label_distribution": {str(c): int((off == c).sum()) for c in NOVA_CLASSES},
        # rows = OFF's label, columns = owner's label
        "confusion_off_vs_owner": confusion.to_numpy().tolist(),
        "note": "a disagreement can be an OFF error or an owner error; the rate bounds the label noise, "
                "it does not attribute it",
    }
    path = write_result("label_audit.json", payload, config=cfg)
    rate = payload["label_error_rate"]
    print(f"{payload['status']}: {disagree}/{len(rows)} disagree"
          + (f" ({rate:.1%}, 95% CI {payload['label_error_rate_ci95'][0]:.1%}-"
             f"{payload['label_error_rate_ci95'][1]:.1%})" if rate is not None else ""))
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["make", "score"])
    parser.add_argument("--force", action="store_true", help="make: overwrite an existing sheet")
    args = parser.parse_args()
    cfg = load_config("data.yaml")
    make(cfg, force=args.force) if args.command == "make" else score(cfg)


if __name__ == "__main__":
    main()
