"""Persistent run history: save each completed evaluation run as a timestamped CSV."""
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import RESULTS_DIR


def save_run(final_evaluations: list[dict], group_col: str, eval_method: str) -> Path:
    """Write evaluation results to a timestamped CSV in the results/ directory."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_mode = group_col.replace(" ", "_").lower()
    filename = f"{timestamp}_{safe_mode}_{eval_method.lower()}.csv"
    path = RESULTS_DIR / filename
    pd.DataFrame(final_evaluations).to_csv(path, index=False)
    return path


def load_run_history() -> list[dict]:
    """Return metadata for every saved run, newest first."""
    if not RESULTS_DIR.exists():
        return []
    runs = []
    for csv_path in sorted(RESULTS_DIR.glob("*.csv"), reverse=True):
        parts = csv_path.stem.split("_", 3)
        runs.append({
            "file": csv_path,
            "timestamp": f"{parts[0][:4]}-{parts[0][4:6]}-{parts[0][6:]} {parts[1][:2]}:{parts[1][2:4]}:{parts[1][4:]}",
            "mode": parts[2].replace("_", " ").title() if len(parts) > 2 else "—",
            "eval": parts[3].upper() if len(parts) > 3 else "—",
        })
    return runs
