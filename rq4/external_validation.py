"""RQ4: apply the frozen LUNG1 models to NSCLC-Radiogenomics.

    python -m rq4.external_validation --stage predict     # outcomes are dropped before any prediction
    python -m rq4.external_validation --stage evaluate    # outcomes are read here for the first time

The predict stage checks the hashes of the frozen models and records the hash of the predictions, which the
evaluate stage checks. The evaluation reports Uno C at 36 months, calibration, the RQ1 comparisons (Holm
within family, equivalence, minimum detectable difference) and the Spearman correlation between internal
and external Uno C. Writes outputs/rq4/external/{predictions.csv,results.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats

from core.models import ENCODERS, REFERENCES
from core.paths import EXTERNAL, EXTERNAL_COHORT
from core.stats import contrast_rows
from core.survival import ROOT, load_features, predict as predict_alone, sha256, uno_c
from rq1.combined_models import design_matrix, model_blocks
from rq1.references import features as reference_features

FROZEN = ROOT / "outputs/rq4/frozen_models"
FEATURES = ROOT / "outputs/features" / EXTERNAL
OUTPUT = ROOT / "outputs/rq4/external"
HORIZON = 1095.75
SEED = 20261021
OUTCOMES = ["os_time_days", "os_event"]


def frozen_models() -> dict[str, dict]:
    """Load the frozen models after checking their hashes."""
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    if hashlib.sha256((FROZEN / "manifest.json").read_bytes()).hexdigest() != (FROZEN / "FROZEN").read_text().split()[-1]:
        raise ValueError("Frozen manifest changed")
    for name, entry in manifest["models"].items():
        if sha256(FROZEN / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Frozen model {name} changed")
    return {name: pickle.loads((FROZEN / entry["file"]).read_bytes()) for name, entry in manifest["models"].items()}


def apply(model: dict, data: pd.DataFrame, features: Path) -> tuple[np.ndarray, np.ndarray]:
    """Linear predictor and predicted 36-month survival. `features` holds the vectors of the cohort in `data`."""
    radiomics = features / "radiomics_features.csv"
    if model["kind"] == "alone":
        risk, survival = predict_alone(model["fitted"], load_features(model["encoder"], data, features), [HORIZON])
        return risk, survival[:, 0]
    if model["kind"] == "reference":
        x, info = reference_features(data, model["feature_set"], radiomics)
        if info["columns"] != model["columns"]:
            raise ValueError(f"{model['feature_set']}: feature columns differ from LUNG1")
        risk, survival = predict_alone(model["fitted"], np.where(np.isfinite(x), x, model["medians"]), [HORIZON])
        return risk, survival[:, 0]
    x = design_matrix(model["transforms"], model_blocks(model["name"], data, features))
    survival = model["cox"].predict_survival_function(x, times=[HORIZON]).to_numpy().reshape(-1)
    return model["cox"].predict_log_partial_hazard(x).to_numpy().reshape(-1), survival


def external_cohort(outcomes: bool) -> pd.DataFrame:
    """Patients with a usable tumour segmentation, on whom every model can be applied."""
    data = pd.read_csv(EXTERNAL_COHORT, dtype={"patient_id": str, "ct_series_uid": str})
    data = data.loc[data.region_status.eq("ready")].reset_index(drop=True)
    return data if outcomes else data.drop(columns=OUTCOMES)


def stage_predict() -> None:
    data = external_cohort(outcomes=False)
    frames = []
    for name, model in frozen_models().items():
        risk, survival = apply(model, data, FEATURES)
        if not np.isfinite(risk).all():
            raise ValueError(f"{name}: non-finite risk")
        frames.append(pd.DataFrame({"model": name, "patient_id": data.patient_id, "risk": risk, "survival_36m": survival}))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(OUTPUT / "predictions.csv", index=False)
    (OUTPUT / "PREDICTED.json").write_text(json.dumps({
        "predictions_sha256": sha256(OUTPUT / "predictions.csv"),
        "frozen_manifest_sha256": sha256(FROZEN / "manifest.json"),
        "cohort_sha256": sha256(EXTERNAL_COHORT)}, indent=2) + "\n")
    print(f"{len(frames)} models applied to {len(data)} patients")


def calibration(time, event, risk, survival_36m) -> dict:
    frame = pd.DataFrame({"t": time, "e": event, "lp": risk})
    slope = CoxPHFitter().fit(frame, "t", "e").params_["lp"]
    observed = 1.0 - float(KaplanMeierFitter().fit(time, event).predict(HORIZON))
    return {"calibration_slope": float(slope), "observed_risk_36m": observed,
            "expected_risk_36m": float(np.mean(1.0 - survival_36m))}


def score(task):
    name, risk, t, e, draws = task
    return name, uno_c(t, e, t, e, risk), np.array([uno_c(t, e, t[d], e[d], risk[d]) for d in draws])


def stage_evaluate(bootstrap: int, workers: int) -> None:
    record = json.loads((OUTPUT / "PREDICTED.json").read_text())
    if (sha256(OUTPUT / "predictions.csv") != record["predictions_sha256"]
            or sha256(FROZEN / "manifest.json") != record["frozen_manifest_sha256"]):
        raise ValueError("Predictions or frozen models changed after the predict stage")
    predictions = pd.read_csv(OUTPUT / "predictions.csv", dtype={"patient_id": str})
    names = predictions.model.unique().tolist()
    risk = predictions.pivot(index="patient_id", columns="model", values="risk")
    survival = predictions.pivot(index="patient_id", columns="model", values="survival_36m")
    data = external_cohort(outcomes=True).set_index("patient_id").loc[risk.index]
    t, e = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(t), len(t)) for _ in range(bootstrap)]
    with ProcessPoolExecutor(workers) as pool:
        scored = list(pool.map(score, [(n, risk[n].to_numpy(float), t, e, draws) for n in names]))
    point, boot = {n: p for n, p, _ in scored}, {n: b for n, _, b in scored}
    internal = pd.read_csv(ROOT / "outputs/rq1/comparisons/summary.csv").set_index("model").uno_c_36m
    models = {n: {"uno_c_36m": point[n], "ci95": np.percentile(boot[n], [2.5, 97.5]).tolist(),
                  "internal_uno_c_36m": float(internal[n]),
                  **calibration(t, e, risk[n].to_numpy(), survival[n].to_numpy())} for n in names}
    families = {**{f"alone_{m}": [(m, r) for r in REFERENCES] for m in ENCODERS},
                "added_to_C1": [(f"C3-{m}", "C1") for m in ENCODERS],
                "added_to_C2": [(f"C4-{m}", "C2") for m in ENCODERS],
                "added_to_stage_volume": [(f"SV-{m}", "stage_volume") for m in ENCODERS]}
    contrasts = [row for family, pairs in families.items() for row in contrast_rows(family, pairs, boot, point)]
    rho = stats.spearmanr([internal[n] for n in names], [point[n] for n in names])
    result = {"patients": len(t), "events_by_36m": int(((e == 1) & (t <= HORIZON)).sum()), "bootstrap": bootstrap,
              "models": models, "contrasts": contrasts,
              "ranking_transport": {"n_models": len(names), "spearman": float(rho.statistic), "p": float(rho.pvalue)}}
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(pd.DataFrame(models).T.drop(columns="ci95").astype(float).round(3).to_string())
    print(pd.DataFrame(contrasts)[["family", "contrast", "difference", "ci95_lower", "ci95_upper", "p_holm"]]
          .round(3).to_string(index=False))
    print(result["ranking_transport"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("predict", "evaluate"), required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    stage_predict() if args.stage == "predict" else stage_evaluate(args.bootstrap, args.workers)


if __name__ == "__main__":
    main()
