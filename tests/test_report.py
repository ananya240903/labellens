"""Report and label-audit tests (M7), on small fake results in a temp folder."""

import json

import pandas as pd
import pytest

from labellens.eval import label_audit, report


def write(path, name, payload):
    (path / name).write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture()
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(report, "FIGURES", tmp_path / "figures")
    return tmp_path


def test_missing_results_show_not_yet_run(results_dir):
    text = report.build()
    assert text.count(report.NOT_RUN) >= 5
    assert "0." not in text.split("_Not yet run._")[0].split("do not edit by hand._")[1]  # no stray numbers


def test_latency_numbers_come_from_the_file(results_dir):
    write(results_dir, "latency.json", {
        "machine": {"logical_cpus": 8, "onnxruntime": "1.0"}, "targets_ms": {"analyze": 300, "scan": 3000},
        "analyze": {"requests": 10, "median_ms": 123.4, "p95_ms": 456.7,
                    "by_list_length": {"1-5 ingredients": {"median_ms": 40.0}}},
        "scan": {"requests": 5, "median_ms": 1500.0, "p95_ms": 2000.0, "ocr_only": {"median_ms": 900.0}}})
    text = report.latency_section()
    assert "123 ms" in text and "457 ms" in text and "1,500 ms" in text and "900 ms" in text


def test_smoke_llm_result_is_flagged(results_dir):
    sets = {"clean": {"nova": {"macro_f1": 0.5, "macro_f1_ci95": [0.4, 0.6]}, "nutriscore": None},
            "noisy": {"nova": {"macro_f1": 0.4}, "nutriscore": None}}
    write(results_dir, "llm_zero_shot.json", {
        "status": "smoke", "limit": 10,
        "subset": {"rows": 10, "nova_support": {"1": 10}},
        "models": {"b3": {"sets": sets, "run": {"model": "tiny", "seconds_per_call_median": 1.0}}}})
    assert "Smoke run only" in report.llm_section()


def test_ask_section_reports_both_runs(results_dir):
    rows = {"answer": {"questions": 8, "passed": 8}, "resist": {"questions": 4, "passed": 4}}
    write(results_dir, "ask_eval.json", {"status": "final", "questions": 12, "passed": 12, "by_kind": rows,
                                         "model": {"model": "qwen3:4b", "parameter_size": "4.0B"},
                                         "every_answer": {"citations_exist": 12, "numbers_grounded": 12},
                                         "seconds_median": 4.87})
    assert "8/8" in report.ask_section() and "First run" in report.ask_section()
    write(results_dir, "ask_eval_before_filter.json", {"passed": 11, "questions": 12,
                                                       "by_kind": {"resist": {"questions": 4, "passed": 3}}})
    text = report.ask_section()
    assert "3/4" in text and "passed 11/12" in text and "not that prompt injection is solved" in text


def test_smoke_ask_eval_is_not_reported(results_dir):
    write(results_dir, "ask_eval.json", {"status": "smoke"})
    assert report.ask_section() == report.NOT_RUN


def test_incomplete_audit_is_not_reported(results_dir):
    write(results_dir, "label_audit.json", {"status": "incomplete"})
    assert report.audit_section().startswith(report.NOT_RUN)


def test_readme_markers_are_required(tmp_path, monkeypatch, results_dir):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers\n", encoding="utf-8")
    monkeypatch.setattr(report, "README", readme)
    monkeypatch.setattr("sys.argv", ["report", "--no-figures"])
    with pytest.raises(SystemExit):
        report.main()


def test_readme_section_is_replaced(tmp_path, monkeypatch, results_dir):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nold text\n{report.END}\noutro\n", encoding="utf-8")
    monkeypatch.setattr(report, "README", readme)
    monkeypatch.setattr("sys.argv", ["report", "--no-figures"])
    report.main()
    text = readme.read_text(encoding="utf-8")
    assert "old text" not in text and text.startswith("intro") and text.endswith("outro\n")
    monkeypatch.setattr("sys.argv", ["report", "--check"])
    report.main()  # up to date: does not exit


def test_label_audit_is_blind_and_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(label_audit, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(label_audit, "SHEET", tmp_path / "sheet.csv")
    monkeypatch.setattr(label_audit, "KEY", tmp_path / "key.csv")
    written = {}
    monkeypatch.setattr(label_audit, "write_result", lambda name, payload, config=None: written.update(payload))
    train = pd.DataFrame({"code": [f"{i:04d}" for i in range(20)], "text_raw": ["sugar, salt"] * 20,
                          "nova_group": [4] * 10 + [3] * 10})
    monkeypatch.setattr("labellens.eval.run_eval.load_split", lambda cfg, name: train)
    cfg = {"split": {"seed": 1}}

    label_audit.make(cfg, n=4)
    sheet = pd.read_csv(tmp_path / "sheet.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert "nova_group" not in sheet.columns            # OFF's label is not on the sheet
    with pytest.raises(SystemExit):
        label_audit.make(cfg, n=4)                       # never overwrites answers by accident

    key = pd.read_csv(tmp_path / "key.csv")
    sheet["nova_owner"] = [str(v) for v in key["nova_group"]]
    sheet.loc[0, "nova_owner"] = "1"                     # one disagreement
    sheet.loc[1, "nova_owner"] = "?"                     # one unsure
    sheet.to_csv(tmp_path / "sheet.csv", index=False, encoding="utf-8-sig")
    label_audit.score(cfg)
    assert written["status"] == "final"
    assert (written["rows_labelled"], written["rows_unsure"], written["disagreements"]) == (3, 1, 1)


def test_reviewed_audit_wording(results_dir):
    base = {"status": "final", "label_error_rate_ci95": [0.01, 0.1], "rows_labelled": 99, "rows_unsure": 1,
            "disagreements": 4, "label_error_rate": 0.04}
    write(results_dir, "label_audit.json", {**base, "labelled_by": {"claude-reviewed": 100}})
    text = report.audit_section()
    assert "reviewed by the owner" in text and "weaker check" not in text
    write(results_dir, "label_audit.json", {**base, "labelled_by": {"claude": 100}})
    assert "weaker check" in report.audit_section()


def test_label_audit_survives_excel_mangled_barcodes(tmp_path, monkeypatch):
    monkeypatch.setattr(label_audit, "SHEET", tmp_path / "sheet.csv")
    monkeypatch.setattr(label_audit, "KEY", tmp_path / "key.csv")
    written = {}
    monkeypatch.setattr(label_audit, "write_result", lambda name, payload, config=None: written.update(payload))
    # Excel turned "0850514004304" into 8.50514E+11 when saving.
    pd.DataFrame({"row": [1, 2], "code": ["8.50514E+11", "123"], "ingredients": ["x", "y"], "nova_owner": ["4", "3"],
                  "labelled_by": ["claude-reviewed", "owner"], "notes": ["", ""]}).to_csv(
        tmp_path / "sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"row": [1, 2], "code": ["0850514004304", "0123"], "nova_group": [4, 4]}).to_csv(
        tmp_path / "key.csv", index=False)
    label_audit.score({})
    assert written["rows_labelled"] == 2 and written["disagreements"] == 1
    assert written["labelled_by"] == {"claude-reviewed": 1, "owner": 1}


def test_label_audit_incomplete_when_blank(tmp_path, monkeypatch):
    monkeypatch.setattr(label_audit, "SHEET", tmp_path / "sheet.csv")
    monkeypatch.setattr(label_audit, "KEY", tmp_path / "key.csv")
    written = {}
    monkeypatch.setattr(label_audit, "write_result", lambda name, payload, config=None: written.update(payload))
    pd.DataFrame({"row": [1, 2], "code": ["a", "b"], "ingredients": ["x", "y"], "nova_owner": ["4", ""],
                  "notes": ["", ""]}).to_csv(tmp_path / "sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"row": [1, 2], "code": ["a", "b"], "nova_group": [4, 3]}).to_csv(tmp_path / "key.csv", index=False)
    label_audit.score({})
    assert written["status"] == "incomplete" and written["rows_blank"] == 1
