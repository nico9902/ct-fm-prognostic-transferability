"""RQ2: each encoder alone against the six references, with 10, 25, 50 and 100% of the training patients.

    python -m rq2.label_budget

Fits C1 and C2 on the nested subsets of rq1.frozen_linear; the other models are read from the saved fits of
rq1.frozen_linear and rq1.references. Below 100%, Uno C is averaged over ten draws. Holm adjustment over the
six references of each encoder at each budget. Writes outputs/rq2/label_budget/{summary,tests}.csv.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.models import ENCODERS, REFERENCES
from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples, test_ids, write_json
from core.survival import COHORT, FOLDS, ROOT, cohort, locked_folds, uno_c
from rq1.combined_models import clinical_block, design, fit, penalty_grid
from rq1.comparisons import ALONE, BOOT_SEED, REFERENCE_FITS, saved_fit
from rq1.frozen_linear import BUDGETS, N_DRAWS, inner_assignments, make_subsets
from rq1.references import RADIOMICS, features as reference_features

OUTPUT = ROOT / "outputs/rq2/label_budget"


def fit_subset(task: tuple) -> dict:
    """rq1.combined_models.fit_fold on a training subset; censoring weights from the full development set."""
    name, blocks, data, rows, test_rows, dev_rows, fold, draw, budget = task
    sub = data.iloc[rows].reset_index(drop=True)
    time, event = sub.os_time_days.to_numpy(float), sub.os_event.to_numpy(int)
    inner = inner_assignments(sub, fold, draw, budget)
    grid = penalty_grid(blocks)
    valid = [sub.patient_id.isin(inner.loc[inner.inner_fold == k, "patient_id"]).to_numpy() for k in range(3)]
    designs = [design(blocks, rows[~v]) for v in valid]
    scores = []
    for ca, ba in grid:
        inner_scores = []
        for v, transform in zip(valid, designs):
            model = fit(transform(rows[~v]), time[~v], event[~v], ca, ba)
            risk = model.predict_log_partial_hazard(transform(rows[v])).to_numpy().reshape(-1)
            inner_scores.append(uno_c(time[~v], event[~v], time[v], event[v], risk))
        if not np.isfinite(inner_scores).all():
            raise ValueError("Undefined inner Uno C")
        scores.append(float(np.mean(inner_scores)))
    ca, ba = grid[int(np.argmax(scores))]
    transform = design(blocks, rows)
    risk = fit(transform(rows), time, event, ca, ba).predict_log_partial_hazard(
        transform(test_rows)).to_numpy().reshape(-1)
    dev, held = data.iloc[dev_rows], data.iloc[test_rows]
    t_time, t_event = held.os_time_days.to_numpy(float), held.os_event.to_numpy(int)
    score = uno_c(dev.os_time_days.to_numpy(float), dev.os_event.to_numpy(int), t_time, t_event, risk)
    if not np.isfinite(score):
        raise ValueError("Undefined outer Uno C")
    return {"model": name, "fold": fold, "draw": draw, "budget_pct": budget, "n_train": len(rows),
            "clinical_alpha": float(ca), "block_alpha": float(ba), "inner_uno_c_36m": max(scores),
            "metrics": {"uno_c_36m": float(score)},
            "predictions": [{"patient_id": str(p), "os_time_days": float(a), "os_event": int(b), "risk": float(r)}
                            for p, a, b, r in zip(held.patient_id, t_time, t_event, risk)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    subsets, _ = make_subsets(data, folds)
    held = {f: data.patient_id.isin(test_ids(folds, f)).to_numpy() for f in range(5)}
    clinical = clinical_block(data)[0]
    radiomics = reference_features(data, "radiomics", RADIOMICS)[0]
    specs = {"C1": {"clinical": clinical}, "C2": {"clinical": clinical, "radiomics": radiomics}}

    def path(name, fold, draw, budget):
        root = (OUTPUT / "fits" if name in specs else REFERENCE_FITS if name in ("stage_volume", "radiomics") else ALONE)
        return root / name / f"fold_{fold}" / f"draw_{draw}_budget_{budget}.json"

    tasks = [(n, specs[n], data, subsets[(f, d, b)], np.flatnonzero(held[f]), np.flatnonzero(~held[f]), f, d, b)
             for n in specs for f in range(5) for b in BUDGETS if b != 100 for d in range(N_DRAWS)
             if not path(n, f, d, b).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(fit_subset, tasks):
            write_json(path(r["model"], r["fold"], r["draw"], r["budget_pct"]), r)
    counts, development = fold_resamples(data, folds, args.bootstrap, BOOT_SEED)
    summary, tests = [], []
    for budget in BUDGETS:
        boot, point = {}, {}
        for name in REFERENCES + ENCODERS:
            draws = [[saved_fit(name, f) if budget == 100 else json.loads(path(name, f, d, budget).read_text())
                      for f in range(5)] for d in range(1 if budget == 100 else N_DRAWS)]
            boot[name] = np.mean([bootstrap_mean_fold([fit["predictions"] for fit in fits], counts, development)
                                  for fits in draws], axis=0)
            point[name] = float(np.mean([fit["metrics"]["uno_c_36m"] for fits in draws for fit in fits]))
            lower, upper = np.percentile(boot[name], [2.5, 97.5])
            summary.append({"model": name, "budget_pct": budget, "uno_c_36m": point[name],
                            "ci95_lower": lower, "ci95_upper": upper})
        for encoder in ENCODERS:
            rows = contrast_rows(f"alone_{encoder}", [(encoder, r) for r in REFERENCES], boot, point)
            tests += [{"budget_pct": budget, "encoder": encoder, "reference": r, **row} for r, row in zip(REFERENCES, rows)]
    summary, tests = pd.DataFrame(summary), pd.DataFrame(tests)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    tests.to_csv(OUTPUT / "tests.csv", index=False)
    print(summary.pivot(index="model", columns="budget_pct", values="uno_c_36m").loc[list(REFERENCES + ENCODERS)].round(3))
    print(tests.pivot(index=["encoder", "reference"], columns="budget_pct", values="p_holm").round(3).to_string())


if __name__ == "__main__":
    main()
