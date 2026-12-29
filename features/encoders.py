"""The pretrained CT encoders: loading, input preprocessing, global vector and final tokens.

    python -m features.encoders --model colipri                          # LUNG1
    python -m features.encoders --model colipri --cohort radiogenomics   # external cohort

Writes one global vector per patient to outputs/features/<cohort>/<model>/original_ct/.
To add an encoder, write its loader and its input transform here and add it to core.models.ENCODERS.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from core.models import ENCODERS
from core.paths import CLAMP_MIN_HU, COHORTS, DEVELOPMENT, ROOT
from core.cohort import cohort

CHECKPOINTS = {
    "tangerine": ROOT / "external/tangerine/tangerine.pth",
    "radjepa": ROOT / "external/Rad-Jepa-3D-hf/encoder/encoder.pt",
    "colipri": ROOT / "external/colipri/model.safetensors",
    "ctclip": ROOT / "external/ctclip/CT-CLIP_v2.pt",
    "dinov3": ROOT / "external/dinov3-vitb16-pretrain-lvd1689m/model.safetensors",
}
DIMENSIONS = {"tangerine": 2048, "radjepa": 384, "colipri": 768, "ctclip": 512, "dinov3": 768}
# DINOv3 is a 2-D encoder applied to axial slices; the values follow its Hugging Face processor.
DINOV3_SIZE = 224
DINOV3_SLICE_MM = 3.0
DINOV3_MEAN = (0.485, 0.456, 0.406)
DINOV3_STD = (0.229, 0.224, 0.225)
DINOV3_CHUNK = 64


def tangerine_input(image: sitk.Image) -> torch.Tensor:
    resample = sitk.ResampleImageFilter()
    resample.SetSize((256, 256, 256))
    resample.SetOutputSpacing([n * spacing / 256 for n, spacing in zip(image.GetSize(), image.GetSpacing())])
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(sitk.sitkBSpline)
    volume = sitk.GetArrayFromImage(resample.Execute(image)).astype(np.float32)
    volume = (np.clip(volume, -1200, 800) + 1200) / 2000
    return torch.from_numpy(volume[None, None])


def radjepa_input(image: sitk.Image) -> torch.Tensor:
    from scipy.ndimage import zoom
    # Rad-JEPA input convention: canonical RAS, [D=S, H=A, W=R],
    # [-1000,400] HU, then linear resizing to 32 x 256 x 256.
    canonical = sitk.DICOMOrient(image, "RAS")
    volume = sitk.GetArrayFromImage(canonical).astype(np.float32)
    volume = (np.clip(volume, -1000, 400) + 1000) / 1400
    scale = [target / current for target, current in zip((32, 256, 256), volume.shape)]
    volume = zoom(volume, zoom=scale, order=1).astype(np.float32, copy=False)
    if volume.shape != (32, 256, 256):
        raise ValueError(f"Rad-JEPA resize produced {volume.shape}")
    return torch.from_numpy(volume[None, None])


def ctclip_input(image: sitk.Image, device: torch.device) -> torch.Tensor:
    # CT-CLIP data_inference_nii.py: 0.75 x 0.75 x 1.5 mm, HU [-1000,1000],
    # center crop/pad to 480 x 480 x 240 (x,y,z), then output (C,D,H,W).
    image = sitk.DICOMOrient(image, "LPS")
    spacing_xyz = (0.75, 0.75, 1.5)
    size_xyz = tuple(max(1, int(n * old / new)) for n, old, new in
                     zip(image.GetSize(), image.GetSpacing(), spacing_xyz))
    volume = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    batch = torch.from_numpy(volume[None, None]).to(device)
    batch = torch.nn.functional.interpolate(batch, size=size_xyz[::-1], mode="trilinear",
                                             align_corners=False)
    batch = batch.clamp_(-1000, 1000).div_(1000)
    # The author's tensor is (D,H,W) after center crop/pad of (X,Y,Z).
    shape = (240, 480, 480)
    cuts = []
    padding = []
    for length, target in zip(batch.shape[-3:], shape):
        start = max((length - target) // 2, 0)
        cuts.append(slice(start, min(start + target, length)))
        remaining = target - min(length, target)
        padding.append((remaining // 2, remaining - remaining // 2))
    batch = batch[:, :, cuts[0], cuts[1], cuts[2]]
    batch = torch.nn.functional.pad(batch, tuple(value for pair in padding[::-1] for value in pair),
                                    value=-1)
    if tuple(batch.shape) != (1, 1, *shape):
        raise ValueError(f"CT-CLIP resize produced {tuple(batch.shape)}")
    return batch


def dinov3_input(image: sitk.Image) -> torch.Tensor:
    # LPS array order gives the radiological axial view (anterior up, patient
    # right on image left). Slices are linearly resampled to 3 mm, HU [-1000,400]
    # is mapped to [0,1], then each slice is resized like the HF processor
    # (bilinear, antialiased) to 224 x 224. Output is (1, 1, slices, 224, 224).
    canonical = sitk.DICOMOrient(image, "LPS")
    volume = sitk.GetArrayFromImage(canonical).astype(np.float32)
    volume = (np.clip(volume, -1000, 400) + 1000) / 1400
    batch = torch.from_numpy(volume)[None, None]
    slices = max(1, int(round(volume.shape[0] * canonical.GetSpacing()[2] / DINOV3_SLICE_MM)))
    batch = torch.nn.functional.interpolate(batch, size=(slices, *volume.shape[1:]),
                                            mode="trilinear", align_corners=False)[0, 0]
    batch = torch.nn.functional.interpolate(batch[:, None], size=(DINOV3_SIZE, DINOV3_SIZE),
                                            mode="bilinear", align_corners=False, antialias=True)
    return batch[:, 0].clamp_(0, 1)[None, None]


def dinov3_forward(model, batch: torch.Tensor) -> torch.Tensor:
    """Final normed token sequences (slices, 1 + registers + patches, 768) of a (1,1,Z,H,W) volume."""
    slices = batch[0, 0][:, None].expand(-1, 3, -1, -1)
    mean = torch.tensor(DINOV3_MEAN, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(DINOV3_STD, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    slices = (slices - mean) / std
    return torch.cat([model(pixel_values=slices[start:start + DINOV3_CHUNK]).last_hidden_state
                      for start in range(0, len(slices), DINOV3_CHUNK)])


def load_tangerine(checkpoint: Path):
    sys.path.insert(0, str(ROOT / "external/tangerine"))
    import models_vit
    model = models_vit.vit_large_patch16_yo(img_size=256, num_classes=0, global_pool=True, drop_path_rate=0)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get("model", saved.get("model_state", saved))
    expected = model.state_dict()
    loaded = model.load_state_dict({k: v for k, v in state.items() if k in expected and v.shape == expected[k].shape},
                                   strict=False)
    # The final normalisation is not part of the release; every other weight must be there.
    missing = set(loaded.missing_keys) - {"fc_norm.weight", "fc_norm.bias"}
    if missing:
        raise RuntimeError(f"Missing pretrained encoder weights: {sorted(missing)}")
    return model


def load_radjepa(checkpoint: Path):
    """Rad-JEPA-3D context encoder; needs mamba-ssm and causal-conv1d."""
    sys.path.insert(0, str(ROOT / "external/RadJepa"))
    from vjepa_config import VJEPAConfig
    from vjepa_model import MambaEncoder

    hf_cfg = json.loads((checkpoint.parents[1] / "config.json").read_text())

    cfg = VJEPAConfig()
    cfg.dim = int(hf_cfg.get("hidden_size", cfg.dim))
    cfg.n_layers = int(hf_cfg.get("num_hidden_layers", cfg.n_layers))
    cfg.patch_size = tuple(hf_cfg.get("patch_size", cfg.patch_size))
    cfg.volume_size = tuple(hf_cfg.get("input_shape", [1, *cfg.volume_size])[1:])
    cfg.use_hybrid = True
    cfg.router_mode = hf_cfg.get("router_mode", "layer")
    cfg.use_morton_scan = hf_cfg.get("scan_order", "raster") == "morton"
    cfg.use_rope = hf_cfg.get("position_encoding", "rope_3d") == "rope_3d"

    encoder = MambaEncoder(cfg)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get("target_encoder") or saved.get("context_encoder") or saved
    encoder.load_state_dict(state, strict=True)
    return encoder


def load_ctclip(checkpoint: Path):
    """CT-CLIP image tower and visual projection, from the authors' repository."""
    package = ROOT / "external/ctclip/repo/transformer_maskgit/transformer_maskgit"
    if not package.is_dir():
        raise FileNotFoundError(f"Clone the CT-CLIP repository first (see README): {package}")
    # Register the package without running its __init__, which imports unrelated training dependencies.
    stub = types.ModuleType("transformer_maskgit")
    stub.__path__ = [str(package)]
    sys.modules.setdefault("transformer_maskgit", stub)
    from transformer_maskgit.ctvit import CTViT
    encoder = CTViT(dim=512, codebook_size=8192, image_size=480, patch_size=20, temporal_patch_size=10,
                    spatial_depth=4, temporal_depth=4, dim_head=32, heads=8)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    encoder.load_state_dict({key.removeprefix("visual_transformer."): value for key, value in state.items()
                             if key.startswith("visual_transformer.")}, strict=True)
    projection = torch.nn.Linear(294912, 512, bias=False)
    projection.load_state_dict({"weight": state["to_visual_latent.weight"]}, strict=True)
    return torch.nn.ModuleDict({"encoder": encoder, "projection": projection})


def colipri_processor():
    sys.path.insert(0, str(ROOT / "external/colipri/deps"))
    from colipri import get_processor
    return get_processor(image_only=True)


def load_colipri(checkpoint: Path):
    sys.path.insert(0, str(ROOT / "external/colipri/deps"))  # timm 1.0.22; TANGERINE needs timm 0.9.16
    from colipri import get_model
    from safetensors.torch import load_file
    model = get_model(pretrained=False, image_only=True)
    state = load_file(str(checkpoint))
    model.load_state_dict({key: state[key] for key in model.state_dict()}, strict=True)
    return model


def load_dinov3(checkpoint: Path):
    from transformers import DINOv3ViTModel
    return DINOv3ViTModel.from_pretrained(checkpoint.parent, attn_implementation="sdpa")


LOADERS = {"tangerine": load_tangerine, "radjepa": load_radjepa, "ctclip": load_ctclip,
           "colipri": load_colipri, "dinov3": load_dinov3}


def load_encoder(name: str, device: torch.device, checkpoint: Path | None = None):
    """Frozen pretrained encoder in evaluation mode."""
    checkpoint = checkpoint or CHECKPOINTS[name]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return LOADERS[name](checkpoint).requires_grad_(False).eval().to(device)


def read_ct(row, cohort_name: str = DEVELOPMENT) -> sitk.Image:
    """Original CT series of a cohort row, in HU."""
    paths = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(row.ct_series_dir))
    if len(paths) != int(row.ct_found_slices):
        raise ValueError(f"{row.patient_id}: DICOM slice count differs from the cohort table")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(paths)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    image = reader.Execute()
    if image.GetDimension() != 3:
        raise ValueError(f"{row.patient_id}: expected a 3-D CT")
    clamp = CLAMP_MIN_HU.get(cohort_name)
    return image if clamp is None else sitk.Maximum(image, clamp)


def encoder_input(name: str, image: sitk.Image, device: torch.device, processor=None) -> torch.Tensor:
    """Input tensor (1, 1, ...) with the preprocessing prescribed for the encoder."""
    if name == "colipri":
        import torchio as tio
        processor = processor or colipri_processor()
        return processor.to_images_batch(processor.process_images(tio.ScalarImage.from_sitk(image))).to(device)
    if name == "ctclip":
        return ctclip_input(image, device)
    return {"tangerine": tangerine_input, "radjepa": radjepa_input, "dinov3": dinov3_input}[name](image).to(device)


@torch.no_grad()
def global_vector(name: str, model, batch: torch.Tensor) -> np.ndarray:
    """Global representation defined by the authors of the encoder."""
    if name == "tangerine":
        embedding = model.fc_norm(model.forward_features(batch))
    elif name == "radjepa":
        embedding = model(batch, indices=None).mean(dim=1)
    elif name == "ctclip":
        tokens = model["encoder"](batch, return_encoded_tokens=True)
        embedding = torch.nn.functional.normalize(model["projection"](tokens.mean(dim=1).reshape(len(batch), -1)), dim=-1)
    elif name == "dinov3":
        embedding = dinov3_forward(model, batch)[:, 0].float().mean(dim=0)
    else:
        embedding = model.encode_image(batch, pool=True, project=True, normalize=False)
    vector = embedding.float().cpu().numpy().reshape(-1)
    if vector.shape != (DIMENSIONS[name],) or not np.isfinite(vector).all():
        raise ValueError(f"{name}: invalid embedding {vector.shape}")
    return vector


@torch.no_grad()
def final_tokens(name: str, model, batch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Final spatial tokens (tokens, channels) and their native grid, without class and register tokens."""
    if name == "tangerine":
        x = model.patch_embed(batch)
        x = model.pos_drop(torch.cat((model.cls_token.expand(len(x), -1, -1), x), dim=1) + model.pos_embed)
        for block in model.blocks:
            x = block(x)
        tokens, grid = x[0, 1:], (16, 16, 16)
    elif name == "radjepa":
        if getattr(model, "use_morton", False):
            raise ValueError("Expected raster token order")
        tokens, grid = model(batch, indices=None)[0], (4, 16, 16)
    elif name == "ctclip":
        native = model["encoder"](batch, return_encoded_tokens=True)
        tokens, grid = native[0].reshape(-1, native.shape[-1]), tuple(native.shape[1:4])
    elif name == "dinov3":
        sequence = dinov3_forward(model, batch)[:, 1 + model.config.num_register_tokens:].float()
        side = int(round(sequence.shape[1] ** 0.5))
        tokens, grid = sequence.reshape(-1, sequence.shape[-1]), (sequence.shape[0], side, side)
    else:
        native = model.encode_image(batch, pool=False, project=True, normalize=False)
        tokens, grid = native.flatten(2)[0].transpose(0, 1), tuple(native.shape[-3:])
    if int(np.prod(grid)) != len(tokens):
        raise ValueError(f"{name}: {len(tokens)} tokens do not fill the grid {grid}")
    return tokens, tuple(int(v) for v in grid)


def save_array(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, array)
    temporary.replace(path)


def save_manifest(records: list[dict], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--cohort", choices=tuple(COHORTS), default=DEVELOPMENT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-patients", type=int, help="first patients only (test runs)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/features")
    args = parser.parse_args()
    data = cohort(COHORTS[args.cohort]).head(args.max_patients)
    output = args.output_root / args.cohort / args.model / "original_ct"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_encoder(args.model, device, args.checkpoint)
    processor = colipri_processor() if args.model == "colipri" else None
    records = []
    for index, row in enumerate(data.itertuples(), 1):
        path = output / f"{row.patient_id}.npy"
        if not path.exists():
            batch = encoder_input(args.model, read_ct(row, args.cohort), device, processor)
            save_array(path, global_vector(args.model, model, batch))
        records.append({"patient_id": row.patient_id, "ct_series_uid": row.ct_series_uid, "embedding_path": path.name})
        save_manifest(records, output / "embedding_manifest.csv")
        print(f"{args.model}/{args.cohort}: {index}/{len(data)} {row.patient_id}", flush=True)


if __name__ == "__main__":
    main()
