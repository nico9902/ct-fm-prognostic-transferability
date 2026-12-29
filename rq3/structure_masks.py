"""Contoured structures of LUNG1 on the 1 mm thorax crop.

    python -m rq3.structure_masks

Writes data/processed/lung1/structures/<patient>/<patient>_<name>_mask.nii.gz:

    gtv_all       union of the RTSTRUCT structures whose name starts with "GTV" (primary and nodal)
    lungs, esophagus, heart_manual   manual contours in the SEG file, where available; used only to check the
                                     automatic segmentation (rq3.organ_dice)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from PIL import Image, ImageDraw
from pydicom.pixels import iter_pixels

from core.cohort import cohort
from core.paths import COHORT
from rq3.geometry import STRUCTURES, crop_reference, ct_reference, read_mask

SEG_LABELS = {"lungs": "lung", "esophagus": "esophagus", "heart_manual": "heart"}


def to_index(points_lps: np.ndarray, ref: sitk.Image) -> np.ndarray:
    origin = np.asarray(ref.GetOrigin())
    spacing = np.asarray(ref.GetSpacing())
    direction = np.asarray(ref.GetDirection()).reshape(3, 3)
    return ((points_lps - origin) @ np.linalg.inv(direction).T) / spacing


def rtstruct_mask(path: str, ref: sitk.Image, select) -> tuple[np.ndarray, list[str]]:
    ds = pydicom.dcmread(path)
    names = {int(r.ROINumber): str(r.ROIName).strip() for r in ds.StructureSetROISequence}
    size_xyz = ref.GetSize()
    array = np.zeros(size_xyz[::-1], dtype=np.uint8)
    used = []
    for roi in ds.ROIContourSequence:
        name = names.get(int(roi.ReferencedROINumber), "")
        if not select(name) or not hasattr(roi, "ContourSequence"):
            continue
        used.append(name)
        for contour in roi.ContourSequence:
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
            index = to_index(points, ref)
            k = int(round(float(np.median(index[:, 2]))))
            if not 0 <= k < size_xyz[2] or len(points) < 3:
                continue
            canvas = Image.new("L", (size_xyz[0], size_xyz[1]), 0)
            ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in index[:, :2]],
                                           outline=1, fill=1)
            array[k] |= np.asarray(canvas, dtype=np.uint8)
    return array, used


def seg_mask(path: str, ref: sitk.Image, label: str) -> np.ndarray | None:
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    numbers = [int(s.SegmentNumber) for s in ds.SegmentSequence
               if str(s.SegmentLabel).strip().lower() == label]
    if not numbers:
        return None
    fg = ds.SharedFunctionalGroupsSequence[0]
    orient = np.asarray(fg.PlaneOrientationSequence[0].ImageOrientationPatient, dtype=float)
    row_axis, col_axis = orient[:3], orient[3:]
    spacing = [float(x) for x in fg.PixelMeasuresSequence[0].PixelSpacing]
    frames = [i for i, f in enumerate(ds.PerFrameFunctionalGroupsSequence)
              if int(f.SegmentIdentificationSequence[0].ReferencedSegmentNumber) in numbers]
    size_xyz = ref.GetSize()
    out = np.zeros(size_xyz[::-1], dtype=np.uint8)
    for i, pixels in zip(frames, iter_pixels(path, indices=frames)):
        position = np.asarray(ds.PerFrameFunctionalGroupsSequence[i]
                              .PlanePositionSequence[0].ImagePositionPatient, dtype=float)
        pixels = np.asarray(pixels, dtype=np.uint8)
        rows, cols = np.nonzero(pixels)
        if not len(rows):
            continue
        points = (position + np.outer(cols * spacing[1], row_axis)
                  + np.outer(rows * spacing[0], col_axis))
        index = np.rint(to_index(points, ref)).astype(int)
        keep = np.all((index >= 0) & (index < np.asarray(size_xyz)), axis=1)
        x, y, z = index[keep].T
        out[z, y, x] = 1
    return out


def on_crop(array: np.ndarray, native: sitk.Image, crop: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(native)
    return sitk.Resample(image, crop, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def one_patient(row: dict) -> dict:
    pid = row["patient_id"]
    folder = STRUCTURES / pid
    folder.mkdir(parents=True, exist_ok=True)
    native = ct_reference(pid)
    crop = crop_reference(pid)
    record = {"patient_id": pid}
    gtv_all, used = rtstruct_mask(row["rtstruct_file"], native,
                                  lambda n: n.lower().startswith("gtv"))
    cached = sitk.GetArrayFromImage(read_mask(pid)) > 0
    image = on_crop(gtv_all, native, crop)
    sitk.WriteImage(image, str(folder / f"{pid}_gtv_all_mask.nii.gz"), useCompression=True)
    covered = sitk.GetArrayViewFromImage(image) > 0
    record["gtv_all_covers_primary_gtv"] = float((covered & cached).sum() / cached.sum())
    record["gtv_rois"] = "|".join(used)
    record["n_gtv_rois"] = len(used)
    for name, label in SEG_LABELS.items():
        array = seg_mask(row["seg_file"], native, label) if isinstance(row["seg_file"], str) else None
        record[f"{name}_available"] = array is not None and bool(array.any())
        if record[f"{name}_available"]:
            image = on_crop(array, native, crop)
            sitk.WriteImage(image, str(folder / f"{pid}_{name}_mask.nii.gz"), useCompression=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    args = parser.parse_args()
    rows = cohort(COHORT).head(args.max_patients).to_dict("records")
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(one_patient, rows), 1):
            records.append(record)
            if i % 20 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} patients", flush=True)
    pd.DataFrame(records).to_csv(STRUCTURES / "structures.csv", index=False)


if __name__ == "__main__":
    main()
