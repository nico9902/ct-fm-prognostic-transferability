"""RQ1: Uno C of every model and all paired comparisons on LUNG1.

    python -m rq1.comparisons

Run after rq1.frozen_linear, rq1.references and rq1.combined_models. Families for the Holm adjustment:
each encoder alone against the six references; the five encoders added to C1, to C2 and to Stage+Volume;
radiomics added to C1; radiomics added to Stage+Volume.
Writes outputs/rq1/comparisons/{summary,tests}.csv.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from core.models import ENCODERS, REFERENCES, TUMOUR_NETWORKS
from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples
from core.survival import COHORT, FOLDS, ROOT, cohort, locked_folds

ALONE = ROOT / "outputs/rq1/frozen_linear/fits"
REFERENCE_FITS = ROOT / "outputs/rq1/references/fits"
COMBINED = ROOT / "outputs/rq1/combined_models/fits"
OUTPUT = ROOT / "outputs/rq1/comparisons"
BOOT_SEED = 20261019


def saved_fit(name: str, fold: int) -> dict:
    """Fit of a model on the whole development set of an outer fold."""
    if name in ("stage_volume", "radiomics"):
        path = REFERENCE_FITS / name / f"fold_{fold}" / "draw_0_budget_100.json"
    elif name in ENCODERS + TUMOUR_NETWORKS:
        path = ALONE / name / f"fold_{fold}" / "draw_0_budget_100.json"
    else:
        path = COMBINED / name / f"fold_{fold}.json"
    return json.loads(path.read_text())


def model_names() -> list[str]:
    return [*REFERENCES, *ENCODERS, *(f"{kind}-{e}" for kind in ("C3", "C4", "SV") for e in ENCODERS),
            "SV-radiomics"]


def families() -> dict[str, list[tuple[str, str]]]:
    return {**{f"alone_{e}": [(e, r) for r in REFERENCES] for e in ENCODERS},
            "added_to_C1": [(f"C3-{e}", "C1") for e in ENCODERS],
            "added_to_C2": [(f"C4-{e}", "C2") for e in ENCODERS],
            "added_to_stage_volume": [(f"SV-{e}", "stage_volume") for e in ENCODERS],
            "radiomics_over_C1": [("C2", "C1")],
            "radiomics_over_stage_volume": [("SV-radiomics", "stage_volume")]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    counts, development = fold_resamples(data, folds, args.bootstrap, BOOT_SEED)
    boot, point, summary, order = {}, {}, [], None
    for name in model_names():
        fits = [saved_fit(name, fold) for fold in range(5)]
        ids = [[p["patient_id"] for p in fit["predictions"]] for fit in fits]
        order = order or ids
        if ids != order:
            raise ValueError(f"{name}: held-out patients differ")
        boot[name] = bootstrap_mean_fold([fit["predictions"] for fit in fits], counts, development)
        point[name] = float(np.mean([fit["metrics"]["uno_c_36m"] for fit in fits]))
        lower, upper = np.percentile(boot[name], [2.5, 97.5])
        summary.append({"model": name, "uno_c_36m": point[name], "ci95_lower": lower, "ci95_upper": upper})
    tests = [row for family, pairs in families().items() for row in contrast_rows(family, pairs, boot, point)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(OUTPUT / "tests.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(pd.DataFrame(tests)[["family", "contrast", "difference", "ci95_lower", "ci95_upper", "p_holm",
                               "equivalent_within_margin", "minimum_detectable_difference"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
