"""Fraction of each saved token occupied by each region, for the regional pooling analysis.

    python -m rq3.region_weights

Regions: primary GTV, shell from 0 to 20 mm around it, all GTVs, lungs, heart and oesophagus.
Run after features.tokens, rq3.structure_masks and rq3.segment_organs.
Writes outputs/rq3/region_weights/<region>/<model>/<patient>.npy.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from core.cohort import cohort
from core.models import ENCODERS
from core.paths import COHORT, ROOT
from features.encoders import save_array
from features.tokens import MAX_GRID
from rq3.geometry import (
    STRUCTURES, continuous_index, ct_reference, footprint, input_reference, mask_points, native_grid, read_mask, shell_points,
)

OUTPUT = ROOT / "outputs/rq3/region_weights"
STRUCTURE_REGIONS = {"gtv_all": "gtv_all", "lungs": "lungs_auto", "heart": "heart_auto", "esophagus": "esophagus_auto"}


def saved_grid_weights(model: str, mask: sitk.Image, points: np.ndarray, reference: sitk.Image) -> np.ndarray:
    grid = native_grid(model, reference)
    saved = tuple(min(v, MAX_GRID) for v in grid)
    if model != "dinov3":
        return footprint(mask, points, reference, saved, model).reshape(-1)
    # The number of slices is not a multiple of the saved grid: average the native weights like the tokens.
    native = torch.from_numpy(footprint(mask, points, reference, grid, model).astype(np.float64))[None, None]
    return torch.nn.functional.adaptive_avg_pool3d(native, saved)[0, 0].numpy().astype(np.float32).reshape(-1)


def one_patient(patient_id: str) -> list[dict]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    gtv, ct = read_mask(patient_id), ct_reference(patient_id)
    shell = shell_points(gtv)
    regions = {"tumor": (gtv, mask_points(gtv)), "peri20": (gtv, shell[continuous_index(gtv, shell, ct)[1]])}
    for region, name in STRUCTURE_REGIONS.items():
        mask = read_mask(patient_id, STRUCTURES / patient_id / f"{patient_id}_{name}_mask.nii.gz")
        regions[region] = (mask, mask_points(mask))
    coverage = []
    for model in ENCODERS:
        reference = input_reference(model, ct)
        for region, (mask, points) in regions.items():
            if not len(points):
                raise ValueError(f"{patient_id}: empty {region}")
            weights = saved_grid_weights(model, mask, points, reference)
            folder = OUTPUT / region / model
            folder.mkdir(parents=True, exist_ok=True)
            save_array(folder / f"{patient_id}.npy", weights)
            coverage.append({"patient_id": patient_id, "model": model, "region": region,
                             "fraction_in_input_field": float(continuous_index(mask, points, reference)[1].mean()),
                             "n_tokens": int((weights > 0).sum()), "max_token_fraction": float(weights.max())})
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    args = parser.parse_args()
    ids = cohort(COHORT).patient_id.head(args.max_patients).tolist()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(one_patient, ids), 1):
            rows += result
            if i % 20 == 0 or i == len(ids):
                print(f"{i}/{len(ids)} patients", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
