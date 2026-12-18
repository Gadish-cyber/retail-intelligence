from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def save_experiment_results(results: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)
    records = json.loads(results.to_json(orient="records", date_format="iso"))
    path.with_suffix(".json").write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
    return path