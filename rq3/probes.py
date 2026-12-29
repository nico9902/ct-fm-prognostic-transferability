"""Cox models on the vectors of one region or condition, and their paired comparisons.

Every (encoder, feature) pair gets its own Cox model (full vector) on the locked folds, with the penalty chosen on inner
folds, exactly as the full-data models of rq1.frozen_linear.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples, test_ids
from core.survival import GRID, fit_cox, fold_metrics, predict, select_penalty
from rq1.frozen_linear import inner_assignments


def fit_fold(data: pd.DataFrame, matrix: np.ndarray, test: np.ndarray, fold: int) -> tuple[dict, pd.DataFrame]:
    train = data.loc[~test].reset_index(drop=True)
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    alpha, scores = select_penalty(matrix[~test], train, inner_assignments(train, fold, 0, 100))
    fitted = fit_cox(matrix[~test], time[~test], event[~test], alpha)
    risk, survival = predict(fitted, matrix[test], GRID)
    metrics = fold_metrics(time[~test], event[~test], time[test], event[test], risk, survival)
    predictions = pd.DataFrame({"fold": fold, "patient_id": data.patient_id[test], "os_time_days": time[test],
                                "os_event": event[test], "risk": risk})
    return {"fold": fold, "alpha": alpha, "inner_uno_c_36m": max(scores), **metrics}, predictions


def fit_features(data: pd.DataFrame, folds: pd.DataFrame, matrices: dict[tuple[str, str], np.ndarray], output: Path,
                 workers: int) -> None:
    """Fit {(encoder, feature): matrix} and write fold_metrics.csv and out_of_fold_predictions.csv."""
    held = [data.patient_id.isin(test_ids(folds, fold)).to_numpy() for fold in range(5)]
    metrics, predictions = [], []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(key, pool.submit(fit_fold, data, matrix, held[fold], fold))
                for key, matrix in matrices.items() for fold in range(5)]
        for i, ((model, feature), job) in enumerate(jobs, 1):
            row, frame = job.result()
            metrics.append({"model": model, "feature": feature, **row})
            frame.insert(0, "feature", feature)
            frame.insert(0, "model", model)
            predictions.append(frame)
            if i % 50 == 0 or i == len(jobs):
                print(f"{output.name}: {i}/{len(jobs)} fits", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(predictions).to_csv(output / "out_of_fold_predictions.csv", index=False)


def compare(data: pd.DataFrame, folds: pd.DataFrame, output: Path, contrasts, n_boot: int, seed: int,
            holm_family=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intervals of the features named in the contrasts, and paired differences, for every encoder.

    p values are given only for the contrasts of holm_family, adjusted together over the encoders.
    """
    counts, development = fold_resamples(data, folds, n_boot, seed)
    predictions = pd.read_csv(output / "out_of_fold_predictions.csv", dtype={"patient_id": str})
    means = pd.read_csv(output / "fold_metrics.csv").groupby(["model", "feature"]).uno_c_36m.mean()
    used = {feature for pair in contrasts for feature in pair}
    boot, point = {}, {}
    for (model, feature), rows in predictions.groupby(["model", "feature"], sort=False):
        if feature in used:
            by_fold = [rows[rows.fold == f].sort_values("patient_id").to_dict("records") for f in range(5)]
            boot[f"{model}/{feature}"] = bootstrap_mean_fold(by_fold, counts, development)
            point[f"{model}/{feature}"] = float(means[(model, feature)])
    models = list(dict.fromkeys(predictions.model))
    summary = pd.DataFrame([{"model": name.split("/")[0], "feature": name.split("/")[1], "uno_c_36m": point[name],
                             "ci95_lower": np.percentile(draws, 2.5), "ci95_upper": np.percentile(draws, 97.5)}
                            for name, draws in boot.items()])
    frames = []
    for family, pairs in (("", [p for p in contrasts if p not in holm_family]), ("holm", list(holm_family))):
        if pairs:
            rows = contrast_rows(family, [(f"{m}/{a}", f"{m}/{b}") for m in models for a, b in pairs], boot, point)
            frame = pd.DataFrame(rows)
            frame.insert(0, "contrast_name", [f"{a} - {b}" for _ in models for a, b in pairs])
            frame.insert(0, "model", [m for m in models for _ in pairs])
            if not family:
                frame[["p", "p_holm"]] = np.nan
            frames.append(frame)
    differences = pd.concat(frames)[["model", "contrast_name", "difference", "ci95_lower", "ci95_upper", "ci90_lower",
                                     "ci90_upper", "p", "p_holm"]].rename(columns={"contrast_name": "contrast"})
    return summary, differences
