"""RQ3, native-token masking: Cox models refitted on the vectors of rq3.masked_embeddings.

    python -m rq3.masking_cox

Three analyses, each written to outputs/rq3/masking_cox/<analysis>/:

    primary   primary GTV hidden, all patients
    control   primary GTV or matched control hidden, patients with a control
    all_gtv   primary GTV or every GTV hidden, all patients, readouts outside every GTV

Features are named <readout>__<condition>.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core.models import ENCODERS
from core.survival import COHORT, FOLDS, ROOT, cohort, locked_folds
from rq3.control_masks import OUTPUT as CONTROLS
from rq3.masked_embeddings import OUTPUT as VECTORS
from rq3.probes import compare, fit_features

OUTPUT = ROOT / "outputs/rq3/masking_cox"
# analysis: retained-token readout, conditions, contrasts between conditions, bootstrap resamples and seed
ANALYSES = {
    "primary": ("keep_gtv", ("original", "gtv_masked"), (("original", "gtv_masked"),), 300, 20261013),
    "control": ("keep_both", ("original", "gtv_masked", "control_masked"),
                (("original", "gtv_masked"), ("original", "control_masked"), ("control_masked", "gtv_masked")),
                300, 20261013),
    "all_gtv": ("keep_all_gtv", ("original", "gtv_masked", "all_gtv_masked"),
                (("all_gtv_masked", "gtv_masked"), ("gtv_masked", "original"), ("all_gtv_masked", "original")),
                1000, 20261012),
}


def patients(analysis: str, data: pd.DataFrame) -> pd.DataFrame:
    if analysis != "control":
        return data
    controls = pd.read_csv(CONTROLS, dtype={"patient_id": str})
    usable = controls.loc[controls.dx_voxels.notna(), "patient_id"]
    return data.loc[data.patient_id.isin(usable)].reset_index(drop=True)


def load_vectors(model: str, data: pd.DataFrame, readout: str, conditions) -> dict[str, np.ndarray]:
    """Matrices named <readout>__<condition>, in cohort order."""
    rows = {condition: [] for condition in conditions}
    for pid in data.patient_id:
        with np.load(VECTORS / model / f"{pid}.npz") as arrays:
            for condition in conditions:
                rows[condition].append(arrays[f"{condition}__{readout}"])
    return {f"{readout}__{condition}": np.stack(values).astype(np.float32) for condition, values in rows.items()}


def representation_change(matrices: dict, readouts, conditions) -> pd.DataFrame:
    """Relative change of each vector when a region is hidden."""
    rows = []
    for model in ENCODERS:
        for readout in readouts:
            base = matrices[(model, f"{readout}__original")]
            for condition in conditions[1:]:
                change = np.linalg.norm(matrices[(model, f"{readout}__{condition}")] - base, axis=1)
                change /= np.maximum(np.linalg.norm(base, axis=1), 1e-12)
                rows.append({"model": model, "feature": f"{readout}__{condition}",
                             "median_relative_change": float(np.median(change))})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyses", nargs="+", choices=ANALYSES, default=list(ANALYSES))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    full = cohort(COHORT)
    folds = locked_folds(full, FOLDS)
    for analysis in args.analyses:
        keep, conditions, contrasts, n_boot, seed = ANALYSES[analysis]
        data, output = patients(analysis, full), OUTPUT / analysis
        matrices = {(model, name): x for model in ENCODERS for readout in (keep, "global")
                    for name, x in load_vectors(model, data, readout, conditions).items()}
        if not (output / "out_of_fold_predictions.csv").exists():
            fit_features(data, folds, matrices, output, args.workers)
        representation_change(matrices, (keep, "global"), conditions).to_csv(output / "change.csv", index=False)
        pairs = [(f"{r}__{a}", f"{r}__{b}") for r in (keep, "global") for a, b in contrasts]
        summary, differences = compare(data, folds, output, pairs, n_boot, seed)
        summary.to_csv(output / "summary.csv", index=False)
        differences.to_csv(output / "differences.csv", index=False)
        print(f"{analysis}: {len(data)} patients")
        print(summary.pivot(index="model", columns="feature", values="uno_c_36m").round(3).to_string())


if __name__ == "__main__":
    main()
