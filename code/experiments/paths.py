"""Keep new runs separate from the archived measurements."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "outputs" / "reproduction"
PUBLISHED_DATA = ROOT / "data"
REPEAT_DATA = ROOT / "audit" / "current" / "reproduction" / "data"


def output_path(name):
    run = Path(os.environ.get("GNOPT_OUTPUT_DIR", DEFAULT_RUN))
    path = (run / name).resolve()
    if path in (PUBLISHED_DATA, REPEAT_DATA):
        raise ValueError(f"Choose a different output directory to preserve the archived CSVs: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path
