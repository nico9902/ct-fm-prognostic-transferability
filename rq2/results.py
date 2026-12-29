"""Saving of the per-fold results shared by rq2.train_heads and rq2.train_adaptation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def fold_record(info: dict, patients: pd.DataFrame, risk: np.ndarray, survival: np.ndarray, metrics: dict) -> dict:
    predictions = [{"fold": info["fold"], "patient_id": pid, "os_time_days": float(t), "os_event": int(e), "risk": float(r),
                    **{f"survival_{j:02d}": float(v) for j, v in enumerate(curve)}}
                   for pid, t, e, r, curve in zip(patients.patient_id, patients.os_time_days, patients.os_event, risk, survival)]
    return {"metrics": {**info, **{k: float(v) for k, v in metrics.items()}}, "predictions": predictions}


def save_fold(output: Path, record: dict) -> None:
    path = output / "folds" / f"fold_{record['metrics']['fold']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def aggregate(output: Path) -> None:
    """Out-of-fold predictions and mean-fold metrics, once the five folds are complete."""
    records = [json.loads(path.read_text()) for path in sorted((output / "folds").glob("fold_*.json"))]
    if len(records) != 5:
        return
    metrics = pd.DataFrame([r["metrics"] for r in records])
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame([p for r in records for p in r["predictions"]]).to_csv(
        output / "out_of_fold_predictions.csv", index=False)
    print(f"{output}: mean-fold Uno C {metrics.uno_c_36m.mean():.3f}", flush=True)
