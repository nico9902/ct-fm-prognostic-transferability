"""Clinical+Volume and the combined models, on the five locked outer folds.

    python -m rq1.combined_models

Blocks (every transform is fitted on training patients only)
  clinical   age and its missing indicator, sex, T, N, overall stage, histology and log GTV volume.
             T5 is merged into T4 and N4 into N3; M is excluded because almost all patients are M0.
  radiomics  107 PyRadiomics features, median imputation and standardization.
  image      global vector of the frozen encoder, standardization; full vector.

Models: C1, C2, C3-<encoder>, C4-<encoder> and SV-<encoder> (see core/models.py), and SV-radiomics. The Cox
model has one L2 penalty for the clinical block and one for the other blocks, chosen together by the mean
inner-fold Uno C at 36 months. The second penalty can also be 10 when the model has a full image vector.
"""

from __future__ import annotations

import argparse
import itertools
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core.models import ENCODERS
from core.ridge_cox import RidgeCox
from core.stats import test_ids, write_json
from core.survival import (
    ALPHAS, BASE_ALPHAS, COHORT, FOLDS, GRID, ROOT, SEED, cohort, fold_metrics, load_features, locked_folds, sha256, uno_c,
)
from rq1.frozen_linear import inner_assignments
from rq1.references import RADIOMICS, features as reference_features

OUTPUT = ROOT / "outputs/rq1/combined_models"


def clinical_block(data: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    age = pd.to_numeric(data.age, errors="coerce").to_numpy(float)
    t = pd.to_numeric(data.t_stage, errors="coerce").clip(upper=4)
    n = pd.to_numeric(data.n_stage, errors="coerce").clip(upper=3)
    stage = data.overall_stage.astype(str).str.lower()
    histology = data.histology.astype(str).str.lower()
    if not stage.isin(("i", "ii", "iiia", "iiib", "nan")).all():
        raise ValueError("Unexpected stage label")
    if not histology.isin(("squamous cell carcinoma", "large cell", "adenocarcinoma", "nos", "nan")).all():
        raise ValueError("Unexpected histology label")
    if t.isna().any() or n.isna().any():
        raise ValueError("Missing T or N")
    columns = {
        "age": age,  # NaN imputed with the training median
        "age_missing": np.isnan(age).astype(float),
        "male": (data.sex.astype(str).str.lower() == "male").to_numpy(float),
        **{f"T{k}": (t == k).to_numpy(float) for k in (2, 3, 4)},
        **{f"N{k}": (n == k).to_numpy(float) for k in (1, 2, 3)},
        **{f"stage_{k}": (stage == k).to_numpy(float) for k in ("ii", "iiia", "iiib", "nan")},
        **{f"hist_{k.split()[0]}": (histology == k).to_numpy(float)
           for k in ("large cell", "adenocarcinoma", "nos", "nan")},
    }
    columns["log1p_gtv_volume"] = np.log1p(pd.to_numeric(data.gtv_volume_cm3, errors="raise").to_numpy(float))
    return np.column_stack(list(columns.values())), list(columns)


class Block:
    """Median imputation, standardization and optional PCA, fitted on training rows."""

    def __init__(self, x: np.ndarray, components: int | None):
        with np.errstate(all="ignore"):
            self.median = np.nan_to_num(np.nanmedian(x, axis=0))
        x = self._impute(x)
        self.keep = np.std(x, axis=0) > 0
        self.scaler = StandardScaler().fit(x[:, self.keep])
        self.pca = None
        if components:
            self.pca = PCA(n_components=components, svd_solver="randomized",
                           random_state=SEED).fit(self.scaler.transform(x[:, self.keep]))

    def _impute(self, x):
        return np.where(np.isfinite(x), x, self.median)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = self.scaler.transform(self._impute(x)[:, self.keep])
        return self.pca.transform(z) if self.pca is not None else z


def fit_blocks(blocks: dict[str, np.ndarray], components: int = 0) -> dict[str, Block]:
    """Transforms of every block; `components` > 0 reduces the image block with PCA."""
    return {name: Block(x, components if name == "image" else None) for name, x in blocks.items()}


def design_matrix(transforms: dict[str, Block], blocks: dict[str, np.ndarray]) -> pd.DataFrame:
    parts, columns = [], []
    for name, block in transforms.items():
        values = block(blocks[name])
        parts.append(values)
        prefix = f"{name}_pc" if block.pca is not None else name
        columns += [f"{prefix}_{i:03d}" for i in range(values.shape[1])]
    return pd.DataFrame(np.hstack(parts), columns=columns)


def design(blocks: dict[str, np.ndarray], rows: np.ndarray, components: int = 0):
    transforms = fit_blocks({name: x[rows] for name, x in blocks.items()}, components)
    return lambda subset: design_matrix(transforms, {name: x[subset] for name, x in blocks.items()})


def penalty_grid(blocks: dict[str, np.ndarray], components: int = 0) -> list[tuple[float, float]]:
    """Penalties of the clinical block and of the other blocks."""
    others = (0.0,) if len(blocks) == 1 else ALPHAS if "image" in blocks and not components else BASE_ALPHAS
    return list(itertools.product(BASE_ALPHAS, others))


def fit(x: pd.DataFrame, time, event, clinical_alpha: float, block_alpha: float):
    """Cox model with one penalty per block. Models with a full image vector use core.ridge_cox, the others lifelines.

    The penalty of lifelines is relative to the likelihood per patient, that of core.ridge_cox to the likelihood per
    death: it is rescaled, so that both minimize the same objective.
    """
    penalty = np.array([clinical_alpha if c.startswith("clinical_") else block_alpha for c in x.columns])
    if any(c.startswith("image_") and not c.startswith("image_pc_") for c in x.columns):
        model = RidgeCox(penalty * len(event) / np.sum(event)).fit(x.to_numpy(), time, event)
        model.params_ = pd.Series(model.coef_, index=x.columns)
        return model
    return CoxPHFitter(penalizer=penalty, l1_ratio=0.0).fit(
        x.assign(time=time, event=event), duration_col="time", event_col="event", show_progress=False)


def fit_fold(task: tuple) -> dict:
    name, blocks, components, data, test_ids, fold, last_death = task
    test = data.patient_id.isin(test_ids).to_numpy()
    dev_rows = np.flatnonzero(~test)
    train = data.iloc[dev_rows].reset_index(drop=True)
    time, event = train.os_time_days.to_numpy(float), train.os_event.to_numpy(int)
    inner = inner_assignments(train, fold, 0, 100)
    grid = penalty_grid(blocks, components)
    scores = []
    for clinical_alpha, block_alpha in grid:
        inner_scores = []
        for inner_fold in range(3):
            valid = train.patient_id.isin(inner.loc[inner.inner_fold == inner_fold, "patient_id"]).to_numpy()
            transform = design(blocks, dev_rows[~valid], components)
            model = fit(transform(dev_rows[~valid]), time[~valid], event[~valid], clinical_alpha, block_alpha)
            risk = model.predict_log_partial_hazard(transform(dev_rows[valid])).to_numpy().reshape(-1)
            score = uno_c(time[~valid], event[~valid], time[valid], event[valid], risk)
            if not np.isfinite(score):
                raise ValueError("Undefined inner Uno C")
            inner_scores.append(score)
        scores.append(float(np.mean(inner_scores)))
    clinical_alpha, block_alpha = grid[int(np.argmax(scores))]
    transform = design(blocks, dev_rows, components)
    model = fit(transform(dev_rows), time, event, clinical_alpha, block_alpha)
    x_test = transform(np.flatnonzero(test))
    risk = model.predict_log_partial_hazard(x_test).to_numpy().reshape(-1)
    survival = model.predict_survival_function(x_test, times=GRID).to_numpy().T
    development_risk = model.predict_log_partial_hazard(transform(dev_rows)).to_numpy().reshape(-1)
    held = data.loc[test]
    t_time, t_event = held.os_time_days.to_numpy(float), held.os_event.to_numpy(int)
    metrics = fold_metrics(time, event, t_time, t_event, risk, survival)
    metrics["harrell_c_full"] = float(concordance_index(t_time, -risk, t_event))
    metrics["uno_c_full"] = uno_c(time, event, t_time, t_event, risk, tau=last_death)
    coef = model.params_
    return {"model": name, "fold": fold, "clinical_alpha": float(clinical_alpha),
            "block_alpha": float(block_alpha), "inner_uno_c_36m": max(scores),
            "risk_tertiles": np.quantile(development_risk, [1 / 3, 2 / 3]).tolist(),
            "n_train": len(dev_rows), "n_test": int(test.sum()),
            "coefficient_l2_by_block": {b: float(np.linalg.norm([v for k, v in coef.items()
                                                                 if k.startswith(f"{b}_")])) for b in blocks},
            "metrics": {k: float(v) for k, v in metrics.items()},
            "predictions": [{"patient_id": str(p), "os_time_days": float(a), "os_event": int(b), "risk": float(r),
                             "risk_36m": float(-np.log(np.clip(c[-1], 1e-12, 1.0)))}
                            for p, a, b, r, c in zip(held.patient_id, t_time, t_event, risk, survival)]}


def model_blocks(name: str, data: pd.DataFrame, features: Path = RADIOMICS.parent) -> dict[str, np.ndarray]:
    """Feature blocks of a combined model. `features` holds the vectors of the cohort in `data`."""
    kind, _, added = name.partition("-")
    radiomics = features / RADIOMICS.name
    blocks = {"clinical": reference_features(data, "stage_volume", radiomics)[0] if kind == "SV" else clinical_block(data)[0]}
    if kind in ("C2", "C4") or added == "radiomics":
        blocks["radiomics"] = reference_features(data, "radiomics", radiomics)[0]
    if added in ENCODERS:
        blocks["image"] = load_features(added, data, features)
    return blocks


def combined_models() -> list[str]:
    return ["C1", "C2", *(f"{kind}-{e}" for e in ENCODERS for kind in ("C3", "C4", "SV")), "SV-radiomics"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    models = {name: model_blocks(name, data) for name in combined_models()}
    write_json(OUTPUT / "protocol.json", {
        "cohort_sha256": sha256(COHORT), "folds_sha256": sha256(FOLDS), "radiomics_sha256": sha256(RADIOMICS),
        "clinical_columns": clinical_block(data)[1], "clinical_penalties": list(BASE_ALPHAS),
        "image_penalties": list(ALPHAS),
        "models": list(models)})
    last_death = float(data.loc[data.os_event == 1, "os_time_days"].max())
    path = lambda name, fold: OUTPUT / "fits" / name / f"fold_{fold}.json"  # noqa: E731
    tasks = [(name, blocks, 0, data, test_ids(folds, fold), fold, last_death)
             for name, blocks in models.items() for fold in range(5) if not path(name, fold).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(fit_fold, tasks):
            write_json(path(result["model"], result["fold"]), result)
            print(f"{result['model']} fold={result['fold']} Uno C={result['metrics']['uno_c_36m']:.3f}", flush=True)


if __name__ == "__main__":
    main()
