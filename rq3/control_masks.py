"""Tumour-free control region for each patient: the GTV shifted in the axial plane.

    python -m rq3.control_masks

Among the shifts that stay in the image, avoid the GTV, and cover at least 95% body and 30% lung, the one with
the closest median HU is chosen, with a small penalty on distance. Survival is not used.
Writes outputs/rq3/control_masks.csv; patients without a valid control have empty shifts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import SimpleITK as sitk

from core.cohort import cohort
from core.paths import COHORT, ROOT, crops
from features.encoders import read_ct
from rq3.geometry import read_mask, to_grid

OUTPUT = ROOT / "outputs/rq3/control_masks.csv"
SHIFTS_MM = (35, 55, 75, 100, 125, 150, 180, 210)


def one_patient(row: dict) -> dict:
    patient_id = row["patient_id"]
    ct = read_ct(SimpleNamespace(**row))
    gtv = sitk.GetArrayFromImage(to_grid(read_mask(patient_id), ct)) > 0
    lung_mask = read_mask(patient_id, crops() / patient_id / f"{patient_id}_lung_mask.nii.gz")
    lung = sitk.GetArrayFromImage(to_grid(lung_mask, ct)) > 0
    if not gtv.any():
        raise ValueError(f"{patient_id}: GTV absent from source CT grid")
    volume = sitk.GetArrayViewFromImage(ct)
    points = np.argwhere(gtv)
    z, y, x = points.T
    gtv_median = float(np.median(volume[z, y, x]))
    spacing = ct.GetSpacing()
    candidates = []
    seen = set()
    for distance in SHIFTS_MM:
        for dx_mm, dy_mm in ((distance, 0), (-distance, 0), (0, distance), (0, -distance),
                            (distance, distance), (distance, -distance),
                            (-distance, distance), (-distance, -distance)):
            dx = int(round(dx_mm / spacing[0]))
            dy = int(round(dy_mm / spacing[1]))
            if (dx, dy) in seen or (dx == 0 and dy == 0):
                continue
            seen.add((dx, dy))
            shifted_x, shifted_y = x + dx, y + dy
            if (shifted_x.min() < 0 or shifted_x.max() >= gtv.shape[2] or
                    shifted_y.min() < 0 or shifted_y.max() >= gtv.shape[1]):
                continue
            if gtv[z, shifted_y, shifted_x].any():
                continue
            values = volume[z, shifted_y, shifted_x]
            body_fraction = float(np.mean(values > -950))
            lung_fraction = float(np.mean(lung[z, shifted_y, shifted_x]))
            if body_fraction < 0.95 or lung_fraction < 0.30:
                continue
            candidate_median = float(np.median(values))
            # Match local tissue intensity while preferring a nearby, nonoverlapping
            # site at the same axial levels. Image intensities alone set this rule.
            score = abs(candidate_median - gtv_median) + 0.05 * np.hypot(dx_mm, dy_mm)
            candidates.append((score, dx, dy, candidate_median, body_fraction, lung_fraction))
    if not candidates:  # the patient has no control and is left out of the control analysis
        return {"patient_id": patient_id, "gtv_median_hu": gtv_median, "n_candidates": 0}
    _, dx, dy, median, body_fraction, lung_fraction = min(
        candidates, key=lambda item: (item[0], item[1], item[2]))
    return {"patient_id": patient_id, "gtv_median_hu": gtv_median, "n_candidates": len(candidates),
            "dx_voxels": int(dx), "dy_voxels": int(dy), "control_median_hu": median,
            "control_body_fraction": body_fraction, "control_lung_fraction": lung_fraction}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    rows = cohort(COHORT).head(args.max_patients).to_dict("records")
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(one_patient, rows), 1):
            results.append(result)
            if i % 20 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} patients", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results).convert_dtypes()
    table.to_csv(OUTPUT, index=False)
    print(f"{int(table.dx_voxels.notna().sum())} patients with a control")


if __name__ == "__main__":
    main()
