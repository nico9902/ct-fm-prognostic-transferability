"""Automatic lung, heart and oesophagus masks with TotalSegmentator, on the 1 mm thorax crop.

    python -m rq3.segment_organs          # in the environment of requirements/totalsegmentator.txt

Uses the standard "total" model. Writes data/processed/lung1/structures/<patient>/
<patient>_{lungs,heart,esophagus}_auto_mask.nii.gz.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import SimpleITK as sitk

from core.cohort import cohort
from core.paths import COHORT
from features.encoders import read_ct
from rq3.geometry import STRUCTURES, crop_reference

LOBES = ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
         "lung_middle_lobe_right", "lung_lower_lobe_right")
GROUPS = {"heart_auto": ("heart",), "esophagus_auto": ("esophagus",), "lungs_auto": LOBES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--shard", default="0/1", help="i/n: process every n-th patient from i (several GPUs)")
    args = parser.parse_args()
    from totalsegmentator.python_api import totalsegmentator

    index, shards = (int(x) for x in args.shard.split("/"))
    rows = list(cohort(COHORT).head(args.max_patients).itertuples())[index::shards]
    classes = [c for group in GROUPS.values() for c in group]
    for i, row in enumerate(rows, 1):
        pid = row.patient_id
        folder = STRUCTURES / pid
        if all((folder / f"{pid}_{name}_mask.nii.gz").exists() for name in GROUPS):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"ts_{pid}_"))
        try:
            ct = sitk.Cast(read_ct(row), sitk.sitkInt16)
            sitk.WriteImage(ct, str(work / "ct.nii.gz"))
            totalsegmentator(str(work / "ct.nii.gz"), str(work / "seg"), roi_subset=classes,
                             device="gpu", quiet=True)
            crop = crop_reference(pid)
            for name, members in GROUPS.items():
                union = None
                for member in members:
                    part = sitk.ReadImage(str(work / "seg" / f"{member}.nii.gz"), sitk.sitkUInt8)
                    union = part if union is None else sitk.Or(union, part)
                union.CopyInformation(ct)
                on_crop = sitk.Resample(union, crop, sitk.Transform(), sitk.sitkNearestNeighbor,
                                        0, sitk.sitkUInt8)
                sitk.WriteImage(on_crop, str(folder / f"{pid}_{name}_mask.nii.gz"), useCompression=True)
            print(f"{i}/{len(rows)} {pid}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
