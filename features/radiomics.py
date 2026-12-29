"""The 107 PyRadiomics features of the primary GTV, on the 1 mm isotropic HU crop.

    python -m features.radiomics
    python -m features.radiomics --cohort radiogenomics

Original image type, bin width 25 HU, no normalisation. Writes outputs/features/<cohort>/radiomics_features.csv.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

from core.paths import COHORTS, DEVELOPMENT, ROOT, crops
from core.cohort import cohort

EXTRACTOR = None


def cropped_images(volume: Path, mask: Path) -> tuple[sitk.Image, sitk.Image]:
    image = sitk.ReadImage(str(volume))
    tumor = sitk.ReadImage(str(mask))
    if image.GetSize() != tumor.GetSize():
        raise ValueError("CT and GTV mask have different grids")
    geometry = sitk.LabelShapeStatisticsImageFilter()
    geometry.Execute(tumor)
    if not geometry.HasLabel(1):
        raise ValueError("GTV mask has no label 1")
    box = geometry.GetBoundingBox(1)
    start = [max(0, int(box[i]) - 5) for i in range(3)]
    stop = [min(image.GetSize()[i], int(box[i] + box[i + 3]) + 5) for i in range(3)]
    size = [b - a for a, b in zip(start, stop)]
    return sitk.RegionOfInterest(image, size, start), sitk.RegionOfInterest(tumor, size, start)


def init_worker() -> None:
    global EXTRACTOR
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    EXTRACTOR = featureextractor.RadiomicsFeatureExtractor(binWidth=25, normalize=False,
                                                             correctMask=False, minimumROIDimensions=2)
    EXTRACTOR.disableAllImageTypes()
    EXTRACTOR.enableImageTypeByName("Original")
    EXTRACTOR.enableAllFeatures()


def extract_one(folder: Path) -> dict:
    patient_id = folder.name
    image, tumor = cropped_images(folder / f"{patient_id}_volume.nii.gz", folder / f"{patient_id}_gtv_mask.nii.gz")
    values = {key: float(value) for key, value in EXTRACTOR.execute(image, tumor, label=1).items()
              if key.startswith("original_")}
    if not values:
        raise ValueError(f"{patient_id}: no features returned")
    return {"patient_id": patient_id, **{k: v if np.isfinite(v) else np.nan for k, v in values.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=tuple(COHORTS), default=DEVELOPMENT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/features")
    args = parser.parse_args()
    data = cohort(COHORTS[args.cohort]).head(args.max_patients)
    records = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        for i, record in enumerate(pool.map(extract_one, [crops(args.cohort) / pid for pid in data.patient_id]), 1):
            records.append(record)
            if i % 50 == 0 or i == len(data):
                print(f"{i}/{len(data)} patients", flush=True)
    output = args.output_root / args.cohort / "radiomics_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"{output}: {len(records[0]) - 1} features")


if __name__ == "__main__":
    main()
