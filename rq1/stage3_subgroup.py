"""RQ1 in the stage IIIa-IIIb patients of LUNG1. No model is refitted.

    python -m rq1.stage3_subgroup

The saved out-of-fold predictions are restricted to held-out stage III patients; the censoring weights
still come from the whole development set of each fold. The full cohort is evaluated with the same code.
Writes outputs/rq1/stage3_subgroup/{summary,tests}.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core.stats import bootstrap_mean_fold, contrast_rows, test_ids
from core.survival import COHORT, FOLDS, ROOT, cohort, locked_folds, uno_c
from rq1.comparisons import families, model_names, saved_fit

OUTPUT = ROOT / "outputs/rq1/stage3_subgroup"
BOOT_SEED = 20261123
STAGE3 = ("IIIa", "IIIb")


def evaluate(label: str, subset: set[str], data: pd.DataFrame, folds: pd.DataFrame, n_boot: int):
    rng = np.random.default_rng(BOOT_SEED)
    order, counts, development = {}, {}, {}
    for fold in range(5):
        held = test_ids(folds, fold)
        order[fold] = sorted(held & subset)
        n = len(order[fold])
        counts[fold] = np.stack([np.bincount(row, minlength=n) for row in rng.integers(0, n, size=(n_boot, n))])
        dev = data.loc[~data.patient_id.isin(held)]
        development[fold] = (dev.os_time_days.to_numpy(float), dev.os_event.to_numpy(int))
    boot, point, rows = {}, {}, []
    for name in model_names():
        predictions = []
        for fold in range(5):
            by_id = {p["patient_id"]: p for p in saved_fit(name, fold)["predictions"]}
            predictions.append([by_id[pid] for pid in order[fold]])
        scores = [uno_c(*development[fold], *(np.array([p[key] for p in held])
                                              for key in ("os_time_days", "os_event", "risk")))
                  for fold, held in enumerate(predictions)]
        boot[name] = bootstrap_mean_fold(predictions, counts, development)
        point[name] = float(np.mean(scores))
        lower, upper = np.nanpercentile(boot[name], [2.5, 97.5])
        rows.append({"population": label, "model": name, "uno_c_36m": point[name],
                     "ci95_lower": lower, "ci95_upper": upper})
    tests = [{"population": label, **row} for family, pairs in families().items()
             for row in contrast_rows(family, pairs, boot, point)]
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    stage3 = data.loc[data.overall_stage.isin(STAGE3)]
    print(f"{len(stage3)} stage III patients, "
          f"{int(((stage3.os_event == 1) & (stage3.os_time_days <= 36 * 30.4375)).sum())} deaths by 36 months")
    results = [evaluate(label, set(part.patient_id), data, folds, args.bootstrap)
               for label, part in (("all", data), ("stage_III", stage3))]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary, tests = (pd.concat(frames) for frames in zip(*results))
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    tests.to_csv(OUTPUT / "tests.csv", index=False)
    print(summary.pivot(index="model", columns="population", values="uno_c_36m").round(3).to_string())


if __name__ == "__main__":
    main()
