"""Tokens hidden inside each encoder: primary GTV, matched control and all GTVs, on the native token grid.

    python -m rq3.hidden_tokens

A token is hidden when it touches the region. The control has exactly as many tokens as the primary GTV and never
overlaps it. Run after rq3.control_masks and rq3.structure_masks.
Writes outputs/rq3/hidden_tokens/<model>/<patient>.npz with the arrays gtv, all_gtv and, when available, control.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import SimpleITK as sitk

from core.cohort import cohort
from core.models import ENCODERS
from core.paths import COHORT, ROOT
from rq3.control_masks import OUTPUT as CONTROLS
from rq3.geometry import (
    STRUCTURES, ct_reference, footprint, input_reference, mask_points, matched_control, native_grid, read_mask, to_grid,
    token_centers_mm,
)

OUTPUT = ROOT / "outputs/rq3/hidden_tokens"


def one_patient(patient_id: str, shift: tuple[int, int] | None) -> list[dict]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    ct, primary = ct_reference(patient_id), read_mask(patient_id)
    gtv = to_grid(primary, ct)
    points = mask_points(gtv)
    everything = read_mask(patient_id, STRUCTURES / patient_id / f"{patient_id}_gtv_all_mask.nii.gz")
    everything.CopyInformation(primary)
    all_gtv = to_grid(sitk.Or(primary, everything), ct)
    all_points = mask_points(all_gtv)
    records = []
    for model in ENCODERS:
        reference = input_reference(model, ct)
        grid = native_grid(model, reference)
        hidden = {"gtv": footprint(gtv, points, reference, grid, model) > 0}
        if not hidden["gtv"].any():
            raise ValueError(f"{patient_id}/{model}: no GTV token")
        hidden["all_gtv"] = hidden["gtv"] | (footprint(all_gtv, all_points, reference, grid, model) > 0)
        if shift is not None:
            weights = footprint(gtv, points + np.asarray((*shift, 0), dtype=np.float32), reference, grid, model)
            if weights.sum() <= 0:
                raise ValueError(f"{patient_id}/{model}: control outside the input field")
            hidden["control"] = matched_control(weights, hidden["gtv"],
                                                token_centers_mm(reference, grid, model)).reshape(grid)
        folder = OUTPUT / model
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{patient_id}.npz", **hidden)
        records.append({"patient_id": patient_id, "model": model, "n_tokens": int(np.prod(grid)),
                        **{f"n_{name}": int(tokens.sum()) for name, tokens in hidden.items()}})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    args = parser.parse_args()
    ids = cohort(COHORT).patient_id.head(args.max_patients).tolist()
    controls = pd.read_csv(CONTROLS, dtype={"patient_id": str}).set_index("patient_id")
    shifts = [None if pd.isna(controls.dx_voxels[p]) else (int(controls.dx_voxels[p]), int(controls.dy_voxels[p]))
              for p in ids]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(one_patient, ids, shifts), 1):
            rows += result
            if i % 20 == 0 or i == len(ids):
                print(f"{i}/{len(ids)} patients", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "token_counts.csv", index=False)


if __name__ == "__main__":
    main()
