"""Exploratory: which part of the risk predicted by an encoder holds in the external cohort.

    python -m rq4.risk_split                     # every encoder; --models to choose

The linear predictor of a Cox model on the full vector is the sum of the contributions of the principal
components of the standardized vector. It is split into components 1-32 and the remaining ones, and Uno C at
36 months is computed for each part. LUNG1: models of rq1.frozen_linear refitted in each outer fold with their
saved penalty. NSCLC-Radiogenomics: models of rq4.freeze_models. This analysis was carried out after the external
results were known. Writes summary.csv and correlations.csv to outputs/rq4/risk_split/.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core.models import ENCODERS
from core.stats import test_ids
from core.survival import COHORT, FOLDS, OUTER_FOLDS, ROOT, cohort, fit_cox, load_features, locked_folds, uno_c
from rq1.comparisons import saved_fit
from rq4.external_validation import FEATURES, external_cohort, frozen_models

OUTPUT = ROOT / "outputs/rq4/risk_split"
LEADING = 32
BOOTSTRAP_LUNG1, BOOTSTRAP_EXTERNAL = 400, 1000
STAGES = {"I": 1, "II": 2, "IIIa": 3, "IIIb": 4}


def split_risk(fitted: tuple, training: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Risk of `features` due to the leading and to the remaining components of the training vectors."""
    scaler, _, model, _ = fitted
    axes = np.linalg.svd(scaler.transform(training), full_matrices=False)[2]
    parts = (scaler.transform(features) @ axes.T) * (axes @ model.coef_)
    return np.column_stack([parts[:, :LEADING].sum(axis=1), parts[:, LEADING:].sum(axis=1)])


def analyse(name: str, frozen: dict) -> tuple[list[dict], list[dict]]:
    data, external = cohort(COHORT), external_cohort(outcomes=True)
    folds = locked_folds(data, FOLDS)
    t, e = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    tx, ex = external.os_time_days.to_numpy(float), external.os_event.to_numpy(int)
    x = load_features(name, data)
    held = [np.flatnonzero(data.patient_id.isin(test_ids(folds, fold))) for fold in range(OUTER_FOLDS)]
    development = [np.setdiff1d(np.arange(len(data)), rows) for rows in held]

    internal, fold_of = np.zeros((len(data), 2)), np.zeros(len(data), dtype=int)
    for fold, (dev, test) in enumerate(zip(development, held)):
        saved = saved_fit(name, fold)
        fitted = fit_cox(x[dev], t[dev], e[dev], saved["alpha"])
        internal[test], fold_of[test] = split_risk(fitted, x[dev], x[test]), fold
        whole = uno_c(t[dev], e[dev], t[test], e[test], internal[test].sum(axis=1))
        if not np.isclose(whole, saved["metrics"]["uno_c_36m"], atol=1e-3):
            raise ValueError(f"{name}, fold {fold}: the two parts do not reproduce the saved model")
    applied = split_risk(frozen["fitted"], x, load_features(name, external, FEATURES))

    def score_lung1(risk, samples):
        return np.mean([uno_c(t[dev], e[dev], t[rows], e[rows], risk[rows]) for dev, rows in zip(development, samples)])

    def score_external(risk, rows):
        return uno_c(tx, ex, tx[rows], ex[rows], risk[rows])

    draws = []
    for seed in range(BOOTSTRAP_LUNG1):
        rng = np.random.default_rng(seed)
        draws.append([rows[rng.integers(0, len(rows), len(rows))] for rows in held])
    draws_external = [np.random.default_rng(seed).integers(0, len(tx), len(tx)) for seed in range(BOOTSTRAP_EXTERNAL)]

    rows = []
    for part, columns in (("whole", [0, 1]), (f"1-{LEADING}", [0]), (f"{LEADING + 1}+", [1])):
        for where, parts, score, everyone, resamples in (
                ("LUNG1", internal, score_lung1, held, draws),
                ("NSCLC-Radiogenomics", applied, score_external, np.arange(len(tx)), draws_external)):
            risk = parts[:, columns].sum(axis=1)
            lower, upper = np.percentile([score(risk, sample) for sample in resamples], [2.5, 97.5])
            rows.append({"model": name, "components": part, "cohort": where, "uno_c_36m": score(risk, everyone),
                         "ci95_lower": lower, "ci95_upper": upper})

    # What the remaining components follow in LUNG1; risks are standardized within fold.
    remaining = pd.Series(internal[:, 1]).groupby(fold_of).transform(lambda r: (r - r.mean()) / r.std())
    known = {"log_volume": np.log1p(data.gtv_volume_cm3), "age": data.age, "stage": data.overall_stage.map(STAGES)}
    correlations = [{"model": name, "variable": key, "spearman": spearmanr(remaining, value, nan_policy="omit")[0]}
                    for key, value in known.items()]
    return rows, correlations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=ENCODERS, default=list(ENCODERS))
    models = parser.parse_args().models
    frozen = frozen_models()
    with ProcessPoolExecutor(len(models)) as pool:
        results = list(pool.map(analyse, models, [frozen[name] for name in models]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(("summary.csv", "correlations.csv")):
        table = pd.DataFrame([row for result in results for row in result[index]])
        table.to_csv(OUTPUT / filename, index=False)
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
