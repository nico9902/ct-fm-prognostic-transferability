"""Reference models: Stage+Volume and GTV radiomics (107 features), at the same label budgets as rq1.frozen_linear.

    python -m rq1.references
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from core.stats import write_json
from rq1.frozen_linear import BUDGETS, N_DRAWS, inner_assignments, make_subsets, run_fits
from core.paths import DEVELOPMENT
from core.survival import (
    BASE_ALPHAS, COHORT, FOLDS, GRID, ROOT, cohort, fit_cox, fold_metrics,
    locked_folds, predict, sha256, uno_c,
)


OUTPUT = ROOT / "outputs/rq1/references"
RADIOMICS = ROOT / "outputs/features" / DEVELOPMENT / "radiomics_features.csv"
BASELINES = ("stage_volume", "radiomics")


def features(data: pd.DataFrame, name: str, radiomics_path: Path) -> tuple[np.ndarray, dict]:
    if name == "stage_volume":
        stage = data.overall_stage.astype(str).str.lower()
        known = ("i", "ii", "iiia", "iiib")
        if not stage.isin((*known, "nan")).all():
            raise ValueError("Unexpected clinical stage label")
        volume = np.log1p(pd.to_numeric(data.gtv_volume_cm3, errors="raise").to_numpy(dtype=float))
        array = np.column_stack([(stage == label).to_numpy(dtype=float)
                                 for label in ("ii", "iiia", "iiib", "nan")] + [volume])
        return array, {"columns": ["stage_II", "stage_IIIa", "stage_IIIb",
                                   "stage_missing", "log1p_gtv_volume_cm3"],
                       "stage_encoding": "one-hot with stage I reference; missingness indicator"}
    table = pd.read_csv(radiomics_path, dtype={"patient_id": str}).set_index("patient_id")
    if table.index.duplicated().any() or not set(data.patient_id) <= set(table.index):
        raise ValueError("Radiomics table does not cover the cohort")
    columns = sorted(column for column in table if column.startswith("original_"))
    if not columns:
        raise ValueError("No PyRadiomics features found")
    array = table.loc[data.patient_id, columns].to_numpy(dtype=float)
    if np.isinf(array).any():
        array[np.isinf(array)] = np.nan
    return array, {"features_sha256": sha256(radiomics_path), "n_features": len(columns),
                   "columns": columns, "image_type": "PyRadiomics Original"}


def impute(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train = np.asarray(train, dtype=float)
    other = np.asarray(other, dtype=float)
    with np.errstate(all="ignore"):
        medians = np.nanmedian(train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    return np.where(np.isfinite(train), train, medians), np.where(np.isfinite(other), other, medians)


def select_alpha(x: np.ndarray, subset: pd.DataFrame, inner: pd.DataFrame) -> tuple[float, float]:
    scores = []
    for alpha in BASE_ALPHAS:
        fold_scores = []
        for inner_fold in range(3):
            validation = subset.patient_id.isin(
                inner.loc[inner.inner_fold == inner_fold, "patient_id"]).to_numpy()
            training = ~validation
            train_x, validation_x = impute(x[training], x[validation])
            train = subset.iloc[np.flatnonzero(training)]
            valid = subset.iloc[np.flatnonzero(validation)]
            fitted = fit_cox(train_x, train.os_time_days.to_numpy(float),
                             train.os_event.to_numpy(int), alpha, 0)
            risk, _ = predict(fitted, validation_x, GRID)
            score = uno_c(train.os_time_days.to_numpy(float), train.os_event.to_numpy(int),
                          valid.os_time_days.to_numpy(float), valid.os_event.to_numpy(int), risk)
            if not np.isfinite(score):
                raise ValueError("Undefined inner Uno C")
            fold_scores.append(score)
        scores.append(float(np.mean(fold_scores)))
    best = int(np.argmax(scores))
    return BASE_ALPHAS[best], scores[best]


def one_fit(data: pd.DataFrame, matrix: np.ndarray, train_indices: np.ndarray,
            test_indices: np.ndarray, development_indices: np.ndarray,
            name: str, fold: int, draw: int, budget: int, last_death: float) -> dict:
    subset = data.iloc[train_indices].reset_index(drop=True)
    inner = inner_assignments(subset, fold, draw, budget)
    alpha, inner_score = select_alpha(matrix[train_indices], subset, inner)
    train_x, test_x = impute(matrix[train_indices], matrix[test_indices])
    fitted = fit_cox(train_x, subset.os_time_days.to_numpy(float),
                     subset.os_event.to_numpy(int), alpha, 0)
    risk, survival = predict(fitted, test_x, GRID)
    test = data.iloc[test_indices]
    development = data.iloc[development_indices]
    eval_time = development.os_time_days.to_numpy(float)
    eval_event = development.os_event.to_numpy(int)
    test_time = test.os_time_days.to_numpy(float)
    test_event = test.os_event.to_numpy(int)
    metrics = fold_metrics(eval_time, eval_event, test_time, test_event, risk, survival)
    metrics["harrell_c_full"] = float(concordance_index(test_time, -risk, test_event))
    metrics["uno_c_full"] = uno_c(eval_time, eval_event, test_time, test_event, risk,
                                  tau=last_death)
    if not np.isfinite(metrics["uno_c_36m"]):
        raise ValueError(f"Undefined primary metric: {name}, {fold}, {draw}, {budget}")
    predictions = [
        {"patient_id": str(pid), "os_time_days": float(time), "os_event": int(event),
         "risk": float(score), "risk_36m": float(-np.log(np.clip(curve[-1], 1e-12, 1.0)))}
        for pid, time, event, score, curve in zip(test.patient_id, test_time, test_event, risk, survival)
    ]
    return {"model": name, "fold": fold, "draw": draw, "budget_pct": budget,
            "n_train": len(subset), "n_test": len(test),
            "events_train_full": int(subset.os_event.sum()),
            "events_train_36m": int(((subset.os_event == 1) &
                                     (subset.os_time_days <= GRID[-1])).sum()),
            "censored_train": int((subset.os_event == 0).sum()),
            "alpha": float(alpha), "inner_uno_c_36m": float(inner_score),
            "metrics": {key: float(value) if np.isfinite(value) else None
                        for key, value in metrics.items()}, "predictions": predictions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    subsets, _ = make_subsets(data, folds)
    matrices = {name: features(data, name, RADIOMICS)[0] for name in BASELINES}
    write_json(OUTPUT / "protocol.json", {
        "cohort_sha256": sha256(COHORT), "folds_sha256": sha256(FOLDS), "radiomics_sha256": sha256(RADIOMICS),
        "budgets_pct": list(BUDGETS), "subset_draws": N_DRAWS, "penalties": list(BASE_ALPHAS),
        "cox": "standardized features, median imputation on training patients, L2 penalty"})
    run_fits(one_fit, matrices, data, folds, subsets, OUTPUT, args.workers)


if __name__ == "__main__":
    main()
