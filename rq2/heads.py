"""Trainable survival heads, the Efron Cox loss and the Breslow baseline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from core.paths import DEVELOPMENT
from core.survival import GRID, ROOT


class CoxMLP(torch.nn.Module):
    def __init__(self, dimension: int, hidden: int, dropout: float):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dimension, hidden),
                                       torch.nn.ReLU(), torch.nn.Dropout(dropout),
                                       torch.nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten()


def spatial_positions(grid: tuple[int, int, int], dim: int = 128) -> torch.Tensor:
    axes = [torch.linspace(-1, 1, steps=n) for n in grid]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    frequencies = 2 ** torch.arange(20, dtype=torch.float32) / 16
    phase = coordinates[:, :, None] * frequencies[None, None, :] * torch.pi
    encoding = torch.cat((torch.sin(phase), torch.cos(phase)), dim=2).flatten(1)
    return torch.nn.functional.pad(encoding, (0, dim - encoding.shape[1])).unsqueeze(0)


class SurvivalQueryAdapter(torch.nn.Module):
    def __init__(self, input_dim: int, dropout: float,
                 grid: tuple[int, int, int] | None = None):
        super().__init__()
        dim = 128
        self.projection = torch.nn.Linear(input_dim, dim)
        self.norm = torch.nn.LayerNorm(dim)
        self.register_buffer("position", spatial_positions(grid, dim) if grid else None)
        self.queries = torch.nn.Parameter(torch.randn(4, dim) * 0.02)
        self.attention = torch.nn.MultiheadAttention(dim, 4, dropout=dropout, batch_first=True)
        self.block = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, dim),
                                         torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.head = torch.nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.projection(tokens))
        if self.position is not None:
            x = x + self.position
        query = self.queries.unsqueeze(0).expand(len(tokens), -1, -1)
        attended, _ = self.attention(query, x, x, need_weights=False)
        features = (attended + self.block(attended)).mean(dim=1)
        return self.head(features).flatten()


class EfronLoss:
    """Precompute tie groups once so every training epoch is vectorized."""

    def __init__(self, time: np.ndarray, event: np.ndarray):
        order = np.argsort(-time, kind="mergesort")
        sorted_time = time[order]
        sorted_event = event[order]
        ends = np.flatnonzero(np.r_[sorted_time[:-1] != sorted_time[1:], True])
        starts = np.r_[0, ends[:-1] + 1]
        group = np.repeat(np.arange(len(ends)), ends - starts + 1)
        deaths = np.bincount(group, weights=sorted_event, minlength=len(ends)).astype(int)
        active = np.flatnonzero(deaths)
        self.order = torch.as_tensor(order, dtype=torch.long)
        self.group = torch.as_tensor(group, dtype=torch.long)
        self.event = torch.as_tensor(sorted_event.astype(bool))
        self.step_ends = torch.as_tensor(np.repeat(ends[active], deaths[active]), dtype=torch.long)
        self.step_group = torch.as_tensor(np.repeat(active, deaths[active]), dtype=torch.long)
        self.fractions = torch.as_tensor(
            np.concatenate([np.arange(count) / count for count in deaths[active]]),
            dtype=torch.float32)
        self.group_count = len(ends)
        self.death_count = int(sorted_event.sum())

    def __call__(self, risk: torch.Tensor) -> torch.Tensor:
        order = self.order.to(risk.device)
        group = self.group.to(risk.device)
        event = self.event.to(risk.device)
        step_ends = self.step_ends.to(risk.device)
        step_group = self.step_group.to(risk.device)
        fractions = self.fractions.to(risk.device)
        risk = risk[order]
        shift = risk.detach().max()
        weights = torch.exp(risk - shift)
        cumulative = torch.cumsum(weights, 0)
        event_weights = torch.zeros(self.group_count, dtype=risk.dtype, device=risk.device)
        event_weights.scatter_add_(0, group[event], weights[event])
        denominators = cumulative[step_ends] - fractions * event_weights[step_group]
        return (torch.log(denominators).sum() + self.death_count * shift
                - risk[event].sum()) / self.death_count


def breslow_survival(train_time: np.ndarray, train_event: np.ndarray,
                     train_risk: np.ndarray, test_risk: np.ndarray) -> np.ndarray:
    """Training-only Breslow baseline after Efron coefficient optimization."""
    shift = float(train_risk.max())
    event_times = np.unique(train_time[train_event == 1])
    increments = np.array([((train_time == t) & (train_event == 1)).sum()
                           / np.exp(np.clip(train_risk[train_time >= t] - shift, -700, 700)).sum()
                           for t in event_times])
    cumulative = np.cumsum(increments)
    positions = np.searchsorted(event_times, GRID, side="right") - 1
    baseline = np.where(positions < 0, 0.0, cumulative[np.maximum(positions, 0)])
    return np.exp(-np.exp(np.clip(test_risk - shift, -700, 700))[:, None] * baseline)


def load_tokens(model: str, data: pd.DataFrame) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Saved tokens (patients, tokens, channels) in cohort order, and their grid."""
    folder = ROOT / "outputs/tokens" / DEVELOPMENT / model / "original_ct"
    path = folder / "token_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Extract all final tokens first: {path}")
    manifest = pd.read_csv(path, dtype={"patient_id": str, "ct_series_uid": str})
    if manifest.patient_id.duplicated().any() or set(manifest.patient_id) != set(data.patient_id):
        raise ValueError("Token cache must contain the exact locked cohort")
    manifest = manifest.set_index("patient_id").loc[data.patient_id]
    if not np.array_equal(manifest.ct_series_uid.to_numpy(), data.ct_series_uid.to_numpy()):
        raise ValueError("Token series UIDs differ from the locked cohort")
    arrays = []
    shape = None
    for _, row in manifest.iterrows():
        array = np.load(folder / row.token_path, allow_pickle=False)
        if array.ndim != 2 or not np.isfinite(array).all() or array.shape[0] > 512:
            raise ValueError("Tokens must be finite 2-D arrays with at most 512 tokens")
        if shape is None:
            shape = array.shape
        if array.shape != shape:
            raise ValueError("Token shape changes within encoder cohort")
        arrays.append(array)
    grids = {str(value) for value in manifest.saved_grid}
    if len(grids) != 1:
        raise ValueError("Saved token grids must match within an encoder")
    grid = tuple(json.loads(next(iter(grids))))
    if int(np.prod(grid)) != int(shape[0]):
        raise ValueError("Saved token grid does not match token arrays")
    return np.stack(arrays), grid


def normalize_tokens(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Equalizes channel scales using only patients in the current training split.
    mean = train.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    std = train.astype(np.float32).std(axis=(0, 1), keepdims=True)
    std = np.maximum(std, 1e-6)
    return ((train.astype(np.float32) - mean) / std,
            (other.astype(np.float32) - mean) / std)
