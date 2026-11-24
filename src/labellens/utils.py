"""Small helpers shared by every script: config loading and result provenance."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels above src/labellens/.
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"


def load_config(name: str = "data.yaml") -> dict[str, Any]:
    """Load a YAML file from configs/."""
    with open(REPO_ROOT / "configs" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    """Current commit hash, or 'uncommitted' if git has no commit yet.

    Every results file records this so a number can be traced to the code
    that produced it (HANDOFF ground rule 5).
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def write_result(filename: str, payload: dict[str, Any], config: dict[str, Any] | None = None) -> Path:
    """Write a results JSON with provenance (timestamp, commit, config) attached."""
    RESULTS_DIR.mkdir(exist_ok=True)
    record = {
        "_meta": {
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "config": config,
        },
        **payload,
    }
    path = RESULTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, default=str)
    return path
