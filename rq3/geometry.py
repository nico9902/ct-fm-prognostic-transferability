"""Where the voxels of a mask fall on the token grid of each encoder.

Token axes are X, Y, Z for COLIPRI and Z, Y, X for the other encoders. To add an encoder, describe the voxel
grid of its input in input_reference and its token grid in NATIVE_GRIDS.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import SimpleITK as sitk

from core.paths import DEVELOPMENT, ROOT, crops

STRUCTURES = ROOT / "data/processed" / DEVELOPMENT / "structures"  # written by rq3.structure_masks and rq3.segment_organs
DINOV3_SIZE, DINOV3_PATCH, DINOV3_SLICE_MM = 224, 16, 3.0
NATIVE_GRIDS = {"colipri": (24, 24, 24), "tangerine": (16, 16, 16), "radjepa": (4, 16, 16), "ctclip": (24, 24, 24)}


def read_mask(patient_id: str, path=None) -> sitk.Image:
    """Mask on the 1 mm thorax crop; the primary GTV by default."""
    return sitk.ReadImage(str(path or crops() / patient_id / f"{patient_id}_gtv_mask.nii.gz"), sitk.sitkUInt8) > 0


def ct_reference(patient_id: str) -> sitk.Image:
    """Empty image on the voxel grid of the original CT."""
    return source_reference(json.loads((crops() / patient_id / f"{patient_id}_metadata.json").read_text()))


def crop_reference(patient_id: str) -> sitk.Image:
    """Empty image on the voxel grid of the 1 mm thorax crop."""
    meta = json.loads((crops() / patient_id / f"{patient_id}_metadata.json").read_text())
    return empty_reference(meta["crop_size_xyz"], meta["crop_spacing_xyz_mm"], meta["crop_origin_lps_mm"],
                           np.asarray(meta["crop_direction_lps"]))


def to_grid(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    return sitk.Resample(mask, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def mask_points(mask: sitk.Image) -> np.ndarray:
    """Voxel indices (x, y, z) inside the mask."""
    return np.argwhere(sitk.GetArrayViewFromImage(mask) > 0)[:, ::-1].astype(np.float32)


@lru_cache(maxsize=1)
def colipri_transform():
    from features.encoders import colipri_processor
    return colipri_processor()._image_transform


def source_reference(metadata: dict) -> sitk.Image:
    direction = np.asarray(metadata["crop_direction_lps"], dtype=float).reshape(3, 3)
    start_xyz = np.asarray([metadata["bbox_zyx"][2][0], metadata["bbox_zyx"][1][0],
                            metadata["bbox_zyx"][0][0]], dtype=float)
    origin = np.asarray(metadata["crop_origin_lps_mm"], dtype=float) - direction @ start_xyz
    reference = sitk.Image([int(x) for x in metadata["source_size_xyz"]], sitk.sitkUInt8)
    reference.SetOrigin(tuple(origin))
    reference.SetDirection(tuple(direction.ravel()))
    reference.SetSpacing(tuple(float(x) for x in metadata["source_spacing_xyz_mm"]))
    return reference


def empty_reference(size: tuple[int, int, int], spacing: np.ndarray,
                    origin: np.ndarray, direction: np.ndarray) -> sitk.Image:
    ref = sitk.Image([int(x) for x in size], sitk.sitkUInt8)
    ref.SetSpacing(tuple(float(x) for x in spacing))
    ref.SetOrigin(tuple(float(x) for x in origin))
    ref.SetDirection(tuple(float(x) for x in direction.ravel()))
    return ref


def input_reference(model: str, native: sitk.Image) -> sitk.Image:
    """Voxel grid of the encoder input for a CT on the grid of `native` (features.encoders.encoder_input)."""
    size = np.asarray(native.GetSize(), dtype=int)
    spacing = np.asarray(native.GetSpacing(), dtype=float)
    origin = np.asarray(native.GetOrigin(), dtype=float)
    direction = np.asarray(native.GetDirection(), dtype=float).reshape(3, 3)
    if model == "tangerine":
        target_size = np.full(3, 256, dtype=int)
        return empty_reference(tuple(target_size), size * spacing / target_size,
                               origin, direction)
    if model == "radjepa":
        oriented = sitk.DICOMOrient(native, "RAS")
        size = np.asarray(oriented.GetSize(), dtype=int)
        target_size = np.asarray((256, 256, 32), dtype=int)
        # scipy.ndimage.zoom uses grid_mode=False: first and last voxel centers align.
        target_spacing = np.asarray(oriented.GetSpacing()) * (size - 1) / (target_size - 1)
        return empty_reference(tuple(target_size), target_spacing,
                               np.asarray(oriented.GetOrigin()),
                               np.asarray(oriented.GetDirection()).reshape(3, 3))
    if model == "ctclip":
        oriented = sitk.DICOMOrient(native, "LPS")
        size = np.asarray(oriented.GetSize(), dtype=int)
        spacing = np.asarray(oriented.GetSpacing(), dtype=float)
        direction = np.asarray(oriented.GetDirection(), dtype=float).reshape(3, 3)
        intermediate_size = np.maximum(1, (size * spacing /
                                           np.asarray((0.75, 0.75, 1.5))).astype(int))
        ratio = size / intermediate_size
        intermediate_spacing = spacing * ratio
        # PyTorch interpolate(..., align_corners=False) maps output voxel centers
        # to input index (j + 0.5) * ratio - 0.5.
        intermediate_origin = np.asarray(oriented.GetOrigin()) + direction @ (
            spacing * (0.5 * ratio - 0.5))
        final_size = np.asarray((480, 480, 240), dtype=int)
        crop_start = np.maximum((intermediate_size - final_size) // 2, 0)
        pad_before = np.maximum((final_size - intermediate_size) // 2, 0)
        final_origin = intermediate_origin + direction @ (
            (crop_start - pad_before) * intermediate_spacing)
        return empty_reference(tuple(final_size), intermediate_spacing,
                               final_origin, direction)
    if model == "colipri":
        import torchio as tio
        transformed = colipri_transform()(tio.LabelMap.from_sitk(native))
        return transformed.as_sitk()
    if model == "dinov3":
        oriented = sitk.DICOMOrient(native, "LPS")
        size = np.asarray(oriented.GetSize(), dtype=int)
        spacing = np.asarray(oriented.GetSpacing(), dtype=float)
        direction = np.asarray(oriented.GetDirection(), dtype=float).reshape(3, 3)
        slices = max(1, int(round(size[2] * spacing[2] / DINOV3_SLICE_MM)))
        target_size = np.asarray((DINOV3_SIZE, DINOV3_SIZE, slices), dtype=int)
        ratio = size / target_size
        # interpolate(..., align_corners=False): output center j maps to input (j + 0.5) * ratio - 0.5.
        origin = np.asarray(oriented.GetOrigin()) + direction @ (spacing * (0.5 * ratio - 0.5))
        return empty_reference(tuple(target_size), spacing * ratio, origin, direction)
    raise ValueError(model)


def native_grid(model: str, reference: sitk.Image) -> tuple[int, int, int]:
    """Token grid of the encoder; the number of DINOv3 slices depends on the CT."""
    if model == "dinov3":
        return (int(reference.GetSize()[2]), DINOV3_SIZE // DINOV3_PATCH, DINOV3_SIZE // DINOV3_PATCH)
    return NATIVE_GRIDS[model]


def physical_points(image: sitk.Image, points_xyz: np.ndarray) -> np.ndarray:
    origin = np.asarray(image.GetOrigin(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    return origin + (points_xyz * spacing) @ direction.T


def continuous_index(mask: sitk.Image, points_xyz: np.ndarray, reference: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Position of the points on the reference grid, and whether they are inside it."""
    direction = np.asarray(reference.GetDirection(), dtype=float).reshape(3, 3)
    index = ((physical_points(mask, points_xyz) - np.asarray(reference.GetOrigin())) @ np.linalg.inv(direction).T
             ) / np.asarray(reference.GetSpacing())
    return index, np.all((index >= -0.5) & (index < np.asarray(reference.GetSize()) - 0.5), axis=1)


def footprint(mask: sitk.Image, points_xyz: np.ndarray, reference: sitk.Image, grid: tuple[int, int, int],
              model: str) -> np.ndarray:
    """Fraction of every token occupied by the mask voxels, on a grid that divides the encoder input.

    Voxel centres are counted, so a token inside a large region can slightly exceed 1; it is capped at 1.
    """
    index, inside = continuous_index(mask, points_xyz, reference)
    shape = np.asarray(reference.GetSize(), dtype=int)
    if model != "colipri":
        shape, index = shape[::-1], index[:, ::-1]
    grid_array = np.asarray(grid, dtype=int)
    if np.any(shape % grid_array):
        raise ValueError(f"Input shape {shape} is not divisible by grid {grid}")
    block = shape // grid_array
    tokens = np.clip(np.floor((index[inside] + 0.5) / block).astype(int), 0, grid_array - 1)
    counts = np.bincount(np.ravel_multi_index(tokens.T, grid), minlength=int(np.prod(grid)))
    volume_ratio = np.prod(mask.GetSpacing()) / (np.prod(block) * np.prod(reference.GetSpacing()))
    return np.minimum(counts * volume_ratio, 1).astype(np.float32).reshape(grid)


def token_centers_mm(reference: sitk.Image, grid: tuple[int, int, int], model: str) -> np.ndarray:
    """Physical centers of native token blocks, flattened in token order."""
    shape = np.asarray(reference.GetSize(), dtype=int)
    if model != "colipri":
        shape = shape[::-1]
    block = shape // np.asarray(grid)
    index = np.stack(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij"), -1).reshape(-1, 3)
    voxel = index * block + (block - 1) / 2
    if model != "colipri":
        voxel = voxel[:, ::-1]
    return physical_points(reference, voxel.astype(float))


def matched_control(control_fp: np.ndarray, gtv_tokens: np.ndarray,
                    centers: np.ndarray) -> np.ndarray:
    """Exactly as many control tokens as GTV tokens, never overlapping the GTV.

    Control-touching tokens are taken by decreasing control footprint; any
    remaining slots go to the nearest non-GTV tokens to the control centroid.
    """
    n_target = int(gtv_tokens.sum())
    weights = control_fp.reshape(-1)
    centroid = (weights[:, None] * centers).sum(0) / weights.sum()
    distance = np.linalg.norm(centers - centroid, axis=1)
    order = np.lexsort((distance, -weights))
    order = order[~gtv_tokens.reshape(-1)[order]]
    chosen = np.zeros(len(weights), dtype=bool)
    chosen[order[:n_target]] = True
    if chosen.sum() != n_target:
        raise ValueError("Not enough non-GTV tokens for a count-matched control")
    return chosen


def shell_points(mask: sitk.Image, radius_mm: int = 20) -> np.ndarray:
    """Voxel indices (x, y, z) outside the mask and within radius_mm of it."""
    from scipy.ndimage import distance_transform_edt  # not in the DINOv3 environment
    binary = sitk.GetArrayFromImage(mask) > 0
    positive = np.argwhere(binary)
    if not len(positive):
        raise ValueError("Empty GTV")
    lower = positive.min(axis=0) - radius_mm
    upper = positive.max(axis=0) + radius_mm + 1
    shape = upper - lower
    local = np.zeros(tuple(shape), dtype=bool)
    coordinates = positive - lower
    local[tuple(coordinates.T)] = True
    distance = distance_transform_edt(~local, sampling=mask.GetSpacing()[::-1])
    ring = np.argwhere((distance > 0) & (distance <= radius_mm))
    return (ring + lower)[:, ::-1].astype(np.float32)
