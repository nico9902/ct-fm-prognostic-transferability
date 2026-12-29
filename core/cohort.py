"""Cohort tables. Kept free of heavy dependencies so that every environment can import it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cohort(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype={"patient_id": str, "ct_series_uid": str})
    data = data.loc[data.region_status.eq("ready")].sort_values("patient_id").reset_index(drop=True)
    if data.patient_id.duplicated().any() or data.empty:
        raise ValueError("Eligible cohort must have unique patient IDs")
    data["os_time_days"] = pd.to_numeric(data.os_time_days, errors="raise")
    data["os_event"] = pd.to_numeric(data.os_event, errors="raise").astype(int)
    if not np.isfinite(data.os_time_days).all() or (data.os_time_days <= 0).any():
        raise ValueError("OS times must be positive and finite")
    if not data.os_event.isin((0, 1)).all() or data.os_event.nunique() != 2:
        raise ValueError("OS event must be binary with both outcomes present")
    return data
