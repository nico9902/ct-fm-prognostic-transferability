"""Sensitivity to dimensionality reduction: 16 and 32 principal components against the full vector (LUNG1).

    python -m rq1.components

Refits the encoders and the tumour-centred networks alone, and the encoders added to C1, C2 and Stage+Volume, with
the image vector reduced by PCA and penalties 0.01, 0.1 and 1. Folds, references, bootstrap and Holm families are
those of rq1.comparisons, whose fits give the full-vector results. Run after rq1.comparisons.
Writes summary.csv (Uno C and difference from the full vector) and tests.csv to outputs/rq1/components/.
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

from core.models import ENCODERS, TUMOUR_NETWORKS
from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples, test_ids, write_json
from core.survival import COHORT, FOLDS, ROOT, cohort, load_features, locked_folds
from rq1.combined_models import fit_fold, model_blocks
from rq1.comparisons import BOOT_SEED, families, saved_fit
from rq1.frozen_linear import fit_one

OUTPUT = ROOT / "outputs/rq1/components"
SETTINGS = {"pca16": 16, "pca32": 32}
ALONE = ENCODERS + TUMOUR_NETWORKS
MODELS = (*ALONE, *(f"{kind}-{e}" for kind in ("C3", "C4", "SV") for e in ENCODERS))
FIXED = ("stage_volume", "C1", "radiomics", "C2")  # models without an image vector


def fit_path(setting: str, name: str, fold: int):
    return OUTPUT / "fits" / setting / name / f"fold_{fold}.json"


def fit_reduced(task: tuple) -> None:
    setting, name, fold, data, held, last_death = task
    if name in ALONE:
        test = data.patient_id.isin(held).to_numpy()
        development = np.flatnonzero(~test)
        result = fit_one(data, load_features(name, data), development, np.flatnonzero(test), development, name, fold, 0,
                         100, last_death, SETTINGS[setting])
    else:
        result = fit_fold((name, model_blocks(name, data), SETTINGS[setting], data, held, fold, last_death))
    write_json(fit_path(setting, name, fold), result)


def compare_settings(point: dict, boot: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """point and boot: {setting: {model: value}}, with the full vector as setting "full"."""
    summary, tests = [], []
    chosen = {family: pairs for family, pairs in families().items() if family.startswith(("alone_", "added_to_"))}
    for setting in ("full", *SETTINGS):
        for name in MODELS:
            draws = boot[setting][name] - boot["full"][name]
            lower, upper = np.percentile(boot[setting][name], [2.5, 97.5])
            summary.append({"setting": setting, "model": name, "uno_c_36m": point[setting][name], "ci95_lower": lower,
                            "ci95_upper": upper, "difference": point[setting][name] - point["full"][name],
                            "difference_ci95_lower": np.percentile(draws, 2.5),
                            "difference_ci95_upper": np.percentile(draws, 97.5)})
        for family, pairs in chosen.items():
            tests += [{"setting": setting, **row} for row in contrast_rows(family, pairs, boot[setting], point[setting])]
    return pd.DataFrame(summary), pd.DataFrame(tests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    last_death = float(data.loc[data.os_event == 1, "os_time_days"].max())
    tasks = [(setting, name, fold, data, test_ids(folds, fold), last_death)
             for setting in SETTINGS for name in MODELS for fold in range(5) if not fit_path(setting, name, fold).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit_reduced, tasks))
    counts, development = fold_resamples(data, folds, args.bootstrap, BOOT_SEED)
    point, boot = {}, {}
    for setting in ("full", *SETTINGS):
        point[setting], boot[setting] = {}, {}
        for name in (*FIXED, *MODELS):
            fits = [saved_fit(name, f) if setting == "full" or name in FIXED
                    else json.loads(fit_path(setting, name, f).read_text()) for f in range(5)]
            point[setting][name] = float(np.mean([fit["metrics"]["uno_c_36m"] for fit in fits]))
            boot[setting][name] = bootstrap_mean_fold([fit["predictions"] for fit in fits], counts, development)
    summary, tests = compare_settings(point, boot)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    tests.to_csv(OUTPUT / "tests.csv", index=False)
    print(summary.pivot(index="model", columns="setting", values="uno_c_36m").loc[list(MODELS)].round(3).to_string())


if __name__ == "__main__":
    main()
