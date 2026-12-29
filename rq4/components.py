"""Sensitivity of the external evaluation to dimensionality reduction: 16 and 32 principal components.

    python -m rq4.components

Refits the models of rq1.components on all LUNG1 patients, as in rq4.freeze_models but with the image vector
reduced by PCA and penalties 0.01, 0.1 and 1, and applies them to NSCLC-Radiogenomics. References, full-vector
models, bootstrap and Holm families are those of rq4.external_validation. Run after its evaluate stage.
Writes predictions.csv, summary.csv and tests.csv to outputs/rq4/components/.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.survival import ROOT
from rq1.components import FIXED, MODELS, SETTINGS, compare_settings
from rq4.external_validation import FEATURES, OUTPUT as EXTERNAL_OUTPUT, SEED, apply, external_cohort, score
from rq4.freeze_models import fit_model

OUTPUT = ROOT / "outputs/rq4/components"


def fit_and_apply(task: tuple[str, str]) -> pd.DataFrame:
    setting, name = task
    _, model = fit_model(name, SETTINGS[setting])
    data = external_cohort(outcomes=False)
    risk, survival = apply(model, data, FEATURES)
    return pd.DataFrame({"setting": setting, "model": name, "patient_id": data.patient_id, "risk": risk,
                         "survival_36m": survival})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    full = pd.read_csv(EXTERNAL_OUTPUT / "predictions.csv", dtype={"patient_id": str})
    full = full.loc[full.model.isin((*FIXED, *MODELS))].assign(setting="full")
    with ProcessPoolExecutor(args.workers) as pool:
        reduced = pd.concat(pool.map(fit_and_apply, [(s, name) for s in SETTINGS for name in MODELS]))
        OUTPUT.mkdir(parents=True, exist_ok=True)
        reduced.to_csv(OUTPUT / "predictions.csv", index=False)
        risk = pd.concat([full, reduced]).pivot(index="patient_id", columns=["setting", "model"], values="risk")
        data = external_cohort(outcomes=True).set_index("patient_id").loc[risk.index]
        t, e = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
        rng = np.random.default_rng(SEED)
        draws = [rng.integers(0, len(t), len(t)) for _ in range(args.bootstrap)]
        scored = {key: (p, b) for key, p, b in pool.map(score, [(k, risk[k].to_numpy(float), t, e, draws) for k in risk])}
    point, boot = ({setting: {name: scored[("full" if name in FIXED else setting, name)][i] for name in (*FIXED, *MODELS)}
                    for setting in ("full", *SETTINGS)} for i in (0, 1))
    summary, tests = compare_settings(point, boot)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    tests.to_csv(OUTPUT / "tests.csv", index=False)
    print(summary.pivot(index="model", columns="setting", values="uno_c_36m").loc[list(MODELS)].round(3).to_string())


if __name__ == "__main__":
    main()
