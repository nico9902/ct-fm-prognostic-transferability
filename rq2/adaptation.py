"""LoRA and partial fine-tuning of the last encoder block, with a linear Cox head."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from core.paths import DEVELOPMENT, REPO, ROOT
from features.encoders import DIMENSIONS

METHODS = ("lora", "partial")
CONFIG = REPO / "configs/adaptation.json"


def load_settings(path: Path = CONFIG) -> dict:
    """Training settings per method; edit configs/adaptation.json or pass another file with --config."""
    return json.loads(Path(path).read_text())


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=5 ** 0.5)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.b(self.a(x))

    @property
    def weight(self):
        # Some encoder kernels read Linear.weight directly rather than calling it.
        return self.base.weight + self.scale * (self.b.weight @ self.a.weight)

    @property
    def bias(self):
        return self.base.bias


def last_blocks(name: str, model: nn.Module) -> list[nn.Module]:
    if name == "tangerine":
        return [model.blocks[-1]]
    if name == "radjepa":
        return [model.blocks[-1]]
    if name == "colipri":
        return [model.image_encoder.backbone.eva.blocks[-1]]
    if name == "dinov3":
        return [model.layer[-1]]
    # CT-CLIP's quantizer separates its spatial/temporal blocks from the
    # exported visual embedding. Adapt its final visual projection instead.
    return []


def attach_lora(module: nn.Module, rank: int, alpha: int) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
            replaced += 1
        else:
            replaced += attach_lora(child, rank, alpha)
    return replaced


class AdaptedRisk(nn.Module):
    def __init__(self, name: str, encoder: nn.Module, method: str, settings: dict):
        super().__init__()
        self.name = name
        self.encoder = encoder
        self.encoder.requires_grad_(False).eval()
        targets = last_blocks(name, encoder)
        if name == "ctclip":
            if method == "lora":
                self.encoder["projection"] = LoRALinear(
                    self.encoder["projection"], settings["rank"], settings["alpha"])
                self.adapted_linear_count = 1
            else:
                self.encoder["projection"].requires_grad_(True)
                self.adapted_linear_count = 0
        elif method == "lora":
            count = sum(attach_lora(target, settings["rank"], settings["alpha"])
                        for target in targets)
            if count == 0:
                raise ValueError(f"{name}: no linear modules found in selected last block(s)")
            self.adapted_linear_count = count
        else:
            for target in targets:
                target.requires_grad_(True)
            self.adapted_linear_count = 0
        self.norm = nn.LayerNorm(DIMENSIONS[name])
        self.head = nn.Linear(DIMENSIONS[name], 1)
        self.eval()  # deterministic two-pass gradient; trainable parameters still get gradients

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self.name == "tangerine":
            embedding = self.encoder.fc_norm(self.encoder.forward_features(batch))
        elif self.name == "radjepa":
            embedding = self.encoder(batch, indices=None).mean(dim=1)
        elif self.name == "colipri":
            embedding = self.encoder.encode_image(batch, pool=True, project=True, normalize=False)
        elif self.name == "dinov3":
            from features.encoders import dinov3_forward
            embedding = dinov3_forward(self.encoder, batch)[:, 0].float().mean(dim=0, keepdim=True)
        else:
            tokens = self.encoder["encoder"](batch, return_encoded_tokens=True)
            pooled = tokens.mean(dim=1).reshape(len(batch), -1)
            embedding = torch.nn.functional.normalize(self.encoder["projection"](pooled), dim=-1)
        return self.head(self.norm(embedding)).flatten()


def load_inputs(name: str, data: pd.DataFrame, cohort_name: str = DEVELOPMENT) -> list[Path]:
    """Cached encoder inputs (features.encoder_inputs), in cohort order."""
    folder = ROOT / f"outputs/encoder_inputs/{cohort_name}/{name}/original_ct"
    path = folder / "input_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Preprocess image inputs first: {path}")
    manifest = pd.read_csv(path, dtype={"patient_id": str, "ct_series_uid": str})
    if manifest.patient_id.duplicated().any() or not set(data.patient_id) <= set(manifest.patient_id):
        raise ValueError("Image inputs must cover the whole cohort")
    manifest = manifest.set_index("patient_id").loc[data.patient_id]
    if not np.array_equal(manifest.ct_series_uid.to_numpy(), data.ct_series_uid.to_numpy()):
        raise ValueError("Image input CT series UIDs differ from the locked cohort")
    paths = [folder / filename for filename in manifest.input_path]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Image input cache contains missing files")
    return paths
