"""Tumour-centred networks: Pai et al. 2024 and Hosny et al. 2018.

    python -m features.tumour_networks
    python -m features.tumour_networks --cohort radiogenomics

The patch is centred on the centroid of the primary GTV mask, on the 1 mm isotropic HU crop.

* pai:   the authors' preprocessing ((HU + 1024) / 3072, 1 mm, LPS, 50^3 crop, zero padding) and
         MONAI ResNet50 trunk, 4096-d vector.
* hosny: 150^3 grid at 1 mm centred on the tumour, central 50^3 crop, HU [-1024, 3071] to [0, 1];
         PyTorch port of the network, 256-d vector.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from core.paths import COHORTS, DEVELOPMENT, ROOT, crops
from core.cohort import cohort
from features.encoders import save_array, save_manifest
from features.hosny import load as load_hosny, normalize as hosny_normalize

PAI_REPO = ROOT / "external/pai_fmcib/repo"
PAI_WEIGHTS = ROOT / "external/pai_fmcib/weights/model_weights.torch"


def centroid(mask_path: Path) -> np.ndarray:
    stats_filter = sitk.LabelShapeStatisticsImageFilter()
    stats_filter.Execute(sitk.ReadImage(str(mask_path)) > 0)
    return np.array(stats_filter.GetCentroid(1))


def hosny_patch(image: sitk.Image, seed: np.ndarray) -> np.ndarray:
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing((1.0, 1.0, 1.0))
    resampler.SetSize((150, 150, 150))
    resampler.SetOutputDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    resampler.SetOutputOrigin(tuple(seed - 74.5))
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1024)
    array = sitk.GetArrayFromImage(resampler.Execute(image)).astype(np.float32)
    return hosny_normalize(array[50:100, 50:100, 50:100])


def pai_transforms():
    import monai.transforms as T
    spec = importlib.util.spec_from_file_location(
        "fmcib_seed_crop", PAI_REPO / "fmcib/preprocessing/seed_based_crop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return T.Compose([  # fmcib.preprocessing.get_transforms(precropped=False), spatial_size 50^3
        T.LoadImaged(keys=["image_path"], image_only=True, reader="ITKReader"),
        T.EnsureChannelFirstd(keys=["image_path"]),
        T.NormalizeIntensityd(keys=["image_path"], subtrahend=-1024, divisor=3072),
        T.Spacingd(keys=["image_path"], pixdim=1, padding_mode="zeros", mode="linear",
                   align_corners=True, diagonal=True),
        T.Orientationd(keys=["image_path"], axcodes="LPS"),
        module.SeedBasedPatchCropd(keys=["image_path"], roi_size=(50, 50, 50),
                                   coord_orientation="LPS", global_coordinates=True),
        T.SelectItemsd(keys=["image_path"]),
        T.Transposed(keys=["image_path"], indices=(0, 3, 2, 1)),
        T.SpatialPadd(keys=["image_path"], spatial_size=(50, 50, 50)),
    ])


def pai_model(device: torch.device):
    from monai.networks.nets import resnet50
    trunk = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2,
                     feed_forward=False, bias_downsample=True)
    state = torch.load(PAI_WEIGHTS, map_location="cpu", weights_only=True)["trunk_state_dict"]
    missing = trunk.load_state_dict(state, strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        raise ValueError(f"Pai weights do not match the trunk: {missing}")
    return trunk.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=tuple(COHORTS), default=DEVELOPMENT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/features")
    args = parser.parse_args()
    device = torch.device(args.device)
    data = cohort(COHORTS[args.cohort]).head(args.max_patients)
    hosny, pai, transform = load_hosny().to(device), pai_model(device), pai_transforms()
    records = {"pai": [], "hosny": []}
    for index, row in enumerate(data.itertuples(), 1):
        folder = crops(args.cohort) / row.patient_id
        volume = folder / f"{row.patient_id}_volume.nii.gz"
        seed = centroid(folder / f"{row.patient_id}_gtv_mask.nii.gz")
        sample = transform({"image_path": str(volume), "coordX": seed[0], "coordY": seed[1], "coordZ": seed[2]})
        patch = torch.as_tensor(sample["image_path"]).float()
        if tuple(patch.shape) != (1, 50, 50, 50):
            raise ValueError(f"{row.patient_id}: Pai patch shape {tuple(patch.shape)}")
        with torch.no_grad():
            tumour = torch.from_numpy(hosny_patch(sitk.ReadImage(str(volume)), seed))[None].to(device)
            vectors = {"pai": pai(patch[None].to(device))[0], "hosny": hosny(tumour, return_features=True)[1][0]}
        for name, vector in vectors.items():
            output = args.output_root / args.cohort / name / "original_ct"
            output.mkdir(parents=True, exist_ok=True)
            array = vector.cpu().numpy().astype(np.float32)
            if not np.isfinite(array).all():
                raise ValueError(f"{row.patient_id}: nonfinite {name} vector")
            save_array(output / f"{row.patient_id}.npy", array)
            records[name].append({"patient_id": row.patient_id, "ct_series_uid": row.ct_series_uid,
                                  "embedding_path": f"{row.patient_id}.npy"})
            save_manifest(records[name], output / "embedding_manifest.csv")
        if index % 50 == 0 or index == len(data):
            print(f"{index}/{len(data)} patients", flush=True)


if __name__ == "__main__":
    main()
