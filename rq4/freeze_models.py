"""Refit every model of the external evaluation on all LUNG1 patients and store it with its hash.

    python -m rq4.freeze_models

Each model keeps the selection procedure of the internal analysis: penalties from the same grids by 3-fold
event-stratified cross-validation, transforms fitted on all patients. Nothing is read from the external cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.models import ENCODERS, TUMOUR_NETWORKS
from core.survival import (
    ALPHAS, BASE_ALPHAS, COHORT, ROOT, cohort, fit_cox, load_features, select_penalty, sha256, uno_c,
)
from rq1.combined_models import design_matrix, fit, fit_blocks, model_blocks, penalty_grid
from rq1.frozen_linear import inner_assignments
from rq1.references import RADIOMICS, features as reference_features, impute, select_alpha

OUTPUT = ROOT / "outputs/rq4/frozen_models"
FULL_FIT_FOLD = 5  # inner split of the refit on all patients (the outer folds are 0-4)


def fit_combined(blocks: dict[str, np.ndarray], data: pd.DataFrame, inner: pd.DataFrame, components: int) -> dict:
    """rq1.combined_models.fit_fold on the whole cohort."""
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)

    def transform(fitted: dict, rows: np.ndarray) -> pd.DataFrame:
        return design_matrix(fitted, {name: x[rows] for name, x in blocks.items()})

    grid = penalty_grid(blocks, components)
    splits = []
    for inner_fold in range(3):
        valid = data.patient_id.isin(inner.loc[inner.inner_fold == inner_fold, "patient_id"]).to_numpy()
        train_rows, valid_rows = np.flatnonzero(~valid), np.flatnonzero(valid)
        fitted = fit_blocks({name: x[train_rows] for name, x in blocks.items()}, components)
        splits.append((~valid, valid, transform(fitted, train_rows), transform(fitted, valid_rows)))
    scores = []
    for clinical_alpha, block_alpha in grid:
        fold_scores = []
        for train, valid, x_train, x_valid in splits:
            model = fit(x_train, time[train], event[train], clinical_alpha, block_alpha)
            risk = model.predict_log_partial_hazard(x_valid).to_numpy().reshape(-1)
            fold_scores.append(uno_c(time[train], event[train], time[valid], event[valid], risk))
        scores.append(float(np.mean(fold_scores)))
    clinical_alpha, block_alpha = grid[int(np.argmax(scores))]
    fitted = fit_blocks(blocks, components)
    model = fit(transform(fitted, np.arange(len(data))), time, event, clinical_alpha, block_alpha)
    return {"kind": "combined", "transforms": fitted, "cox": model, "clinical_alpha": float(clinical_alpha),
            "block_alpha": float(block_alpha), "inner_uno_c_36m": max(scores)}


def fit_model(name: str, components: int = 0) -> tuple[str, dict]:
    """Model fitted on all LUNG1 patients. `components` > 0 reduces the image vector with PCA (rq4.components)."""
    data = cohort(COHORT)
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    inner = inner_assignments(data, FULL_FIT_FOLD, 0, 100)
    if name in ENCODERS + TUMOUR_NETWORKS:
        x = load_features(name, data)
        alpha, scores = select_penalty(x, data, inner, components)
        return name, {"kind": "alone", "encoder": name, "fitted": fit_cox(x, time, event, alpha, components),
                      "alpha": float(alpha), "inner_uno_c_36m": float(max(scores))}
    if name in ("stage_volume", "radiomics"):
        x, info = reference_features(data, name, RADIOMICS)
        alpha, score = select_alpha(x, data, inner)
        with np.errstate(all="ignore"):
            medians = np.nanmedian(x, axis=0)
        filled, _ = impute(x, x[:1])
        return name, {"kind": "reference", "feature_set": name, "columns": info["columns"],
                      "medians": np.where(np.isfinite(medians), medians, 0.0),
                      "fitted": fit_cox(filled, time, event, alpha, 0),
                      "alpha": float(alpha), "inner_uno_c_36m": float(score)}
    return name, {**fit_combined(model_blocks(name, data), data, inner, components), "name": name}


def external_models() -> list[str]:
    return ["stage_volume", "C1", "radiomics", "C2", *TUMOUR_NETWORKS, *ENCODERS,
            *(f"{kind}-{e}" for kind in ("C3", "C4", "SV") for e in ENCODERS)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (OUTPUT / "FROZEN").exists():
        raise SystemExit(f"Models already frozen in {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, model in pool.map(fit_model, external_models()):
            path = OUTPUT / f"{name}.pkl"
            path.write_bytes(pickle.dumps(model))
            entries[name] = {"file": path.name, "sha256": sha256(path), **{
                k: model[k] for k in ("kind", "alpha", "clinical_alpha", "block_alpha", "inner_uno_c_36m") if k in model}}
            print(name, {k: v for k, v in entries[name].items() if "alpha" in k}, flush=True)
    manifest = {"training_cohort_sha256": sha256(COHORT), "image_penalties": list(ALPHAS),
                "other_penalties": list(BASE_ALPHAS), "models": entries}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    digest = hashlib.sha256((OUTPUT / "manifest.json").read_bytes()).hexdigest()
    (OUTPUT / "FROZEN").write_text(f"manifest sha256 {digest}\n")
    print(f"Frozen {len(entries)} models")


if __name__ == "__main__":
    main()
