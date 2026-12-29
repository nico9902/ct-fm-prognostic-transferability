"""RQ3, decoding: clinical variables predicted from the global vector, with the tumour visible or hidden.

    python -m rq3.probing

Linear decoders on the full vector and the locked folds: ridge regression for age and GTV volume (Spearman correlation),
L2 logistic regression for the binary variables (AUC), with the penalty chosen by inner cross-validation.
Patients with a missing value are left out of that target. Writes to outputs/rq3/probing/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.models import ENCODERS
from core.survival import COHORT, FOLDS, ROOT, SEED, cohort, locked_folds
from rq3.masking_cox import load_vectors

OUTPUT = ROOT / "outputs/rq3/probing"
CONDITIONS = ("original", "gtv_masked")
BOOT_SEED = 20261019


def targets(data: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    t = pd.to_numeric(data.t_stage, errors="coerce")
    n = pd.to_numeric(data.n_stage, errors="coerce")
    stage = data.overall_stage.astype(str).str.lower()
    histology = data.histology.astype(str).str.lower()
    known_hist = ~histology.isin(("nan", "nos"))
    return {
        "age": ("continuous", pd.to_numeric(data.age, errors="coerce")),
        "log_gtv_volume": ("continuous", np.log1p(pd.to_numeric(data.gtv_volume_cm3, errors="raise"))),
        "male": ("binary", (data.sex.astype(str).str.lower() == "male").astype(float)),
        "T3_T4": ("binary", (t >= 3).astype(float).where(t.notna())),
        "N_positive": ("binary", (n >= 1).astype(float).where(n.notna())),
        "N2_N3": ("binary", (n >= 2).astype(float).where(n.notna())),
        "stage_III": ("binary", stage.str.startswith("iii").astype(float).where(stage != "nan")),
        "squamous": ("binary", (histology == "squamous cell carcinoma").astype(float).where(known_hist)),
        "adenocarcinoma": ("binary", (histology == "adenocarcinoma").astype(float).where(known_hist)),
    }


def probe(kind: str):
    steps = [StandardScaler()]
    if kind == "continuous":
        steps.append(RidgeCV(alphas=np.logspace(-3, 5, 17), cv=3))
    else:
        steps.append(LogisticRegressionCV(Cs=np.logspace(-5, 3, 17), cv=3, scoring="roc_auc",
                                          max_iter=5000, random_state=SEED))
    return make_pipeline(*steps)


def metric(kind: str, y: np.ndarray, pred: np.ndarray) -> float:
    if kind == "continuous":
        return float(stats.spearmanr(y, pred).statistic)
    return float(roc_auc_score(y, pred))


def run_one(task: tuple) -> dict:
    model, condition, target, kind, x, y, fold_of = task
    keep = np.isfinite(y)
    pred = np.full(len(y), np.nan)
    for fold in range(5):
        train = keep & (fold_of != fold)
        test = keep & (fold_of == fold)
        fitted = probe(kind).fit(x[train], y[train])
        pred[test] = fitted.predict(x[test]) if kind == "continuous" else fitted.predict_proba(x[test])[:, 1]
    return {"model": model, "condition": condition, "target": target,
            "kind": kind, "pred": pred}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    fold_of = data.patient_id.map(folds.loc[folds.repetition == 0].set_index("patient_id").fold).to_numpy(int)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    goals = targets(data)
    tasks = []
    for model in ENCODERS:
        for condition, x in zip(CONDITIONS, load_vectors(model, data, "global", CONDITIONS).values()):
            for target, (kind, y) in goals.items():
                tasks.append((model, condition, target, kind, x.astype(np.float64), y.to_numpy(float), fold_of))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_one, tasks))
    predictions = pd.DataFrame({"patient_id": data.patient_id})
    for r in results:
        predictions[f"{r['model']}|{r['condition']}|{r['target']}"] = r["pred"]
    predictions.to_csv(OUTPUT / "out_of_fold_predictions.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    samples = rng.integers(0, len(data), size=(args.bootstrap, len(data)))
    boot, rows = {}, []
    for r in results:
        y = goals[r["target"]][1].to_numpy(float)
        point = metric(r["kind"], y[np.isfinite(y)], r["pred"][np.isfinite(y)])
        draws = []
        for s in samples:
            ys, ps = y[s], r["pred"][s]
            ok = np.isfinite(ys)
            draws.append(metric(r["kind"], ys[ok], ps[ok]) if r["kind"] == "continuous" or len(np.unique(ys[ok])) == 2
                         else np.nan)
        key = (r["model"], r["condition"], r["target"])
        boot[key] = np.array(draws)
        row = {"model": r["model"], "condition": r["condition"],
               "target": r["target"], "metric": "spearman" if r["kind"] == "continuous" else "auc",
               "value": point, "ci95_lower": float(np.nanpercentile(draws, 2.5)),
               "ci95_upper": float(np.nanpercentile(draws, 97.5)), "n": int(np.isfinite(y).sum())}
        if r["kind"] == "continuous":
            ok = np.isfinite(y)
            row["r2"] = float(r2_score(y[ok], r["pred"][ok]))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    diffs = []
    for (model, condition, target), draws in boot.items():
        if condition != "original":
            continue
        masked = boot[(model, "gtv_masked", target)]
        pick = lambda c: summary.loc[(summary.model == model) & (summary.condition == c)
                                     & (summary.target == target), "value"].item()
        d = draws - masked
        diffs.append({"model": model, "target": target,
                      "original_minus_masked": pick("original") - pick("gtv_masked"),
                      "ci95_lower": float(np.nanpercentile(d, 2.5)), "ci95_upper": float(np.nanpercentile(d, 97.5))})
    pd.DataFrame(diffs).to_csv(OUTPUT / "paired_masking_differences.csv", index=False)
    table = summary.pivot_table(
        index=["target", "metric"], columns=["model", "condition"], values="value")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
