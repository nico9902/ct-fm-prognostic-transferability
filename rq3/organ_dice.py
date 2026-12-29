"""Dice of the automatic organ masks against the manual LUNG1 contours, where available.

    python -m rq3.organ_dice

Only the axial slices with a manual contour are compared. Writes outputs/rq3/organ_dice.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import SimpleITK as sitk

from core.cohort import cohort
from core.paths import COHORT, ROOT
from rq3.geometry import STRUCTURES

OUTPUT = ROOT / "outputs/rq3/organ_dice.csv"
PAIRS = {"lungs": ("lungs_auto", "lungs"), "heart": ("heart_auto", "heart_manual"),
         "esophagus": ("esophagus_auto", "esophagus")}


def one_patient(patient_id: str) -> list[dict]:
    rows = []
    for organ, names in PAIRS.items():
        automatic, manual = (STRUCTURES / patient_id / f"{patient_id}_{name}_mask.nii.gz" for name in names)
        if not manual.exists():
            continue
        x, y = (sitk.GetArrayFromImage(sitk.ReadImage(str(path))) > 0 for path in (automatic, manual))
        contoured = y.any(axis=(1, 2))
        x, y = x[contoured], y[contoured]
        rows.append({"patient_id": patient_id, "organ": organ, "dice": 2 * (x & y).sum() / max(x.sum() + y.sum(), 1)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame([row for rows in pool.map(one_patient, cohort(COHORT).patient_id) for row in rows])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False)
    print(table.groupby("organ").dice.agg(["size", "median", "min"]).round(3))


if __name__ == "__main__":
    main()
