"""Paired patient bootstrap of Uno's C, Holm adjustment, equivalence and minimum detectable difference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from core.survival import HORIZONS, OUTER_FOLDS, censor_survival

MARGIN = 0.03  # equivalence margin in Uno's C


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def test_ids(folds: pd.DataFrame, fold: int) -> set[str]:
    """Held-out patients of an outer fold (first repetition of the locked assignment)."""
    return set(folds.loc[(folds.repetition == 0) & (folds.fold == fold), "patient_id"])


def fold_resamples(data: pd.DataFrame, folds: pd.DataFrame, n_boot: int, seed: int) -> tuple[dict, dict]:
    """Per fold: patient counts of each bootstrap resample, and (time, event) of the development set."""
    rng = np.random.default_rng(seed)
    counts, development = {}, {}
    for fold in range(OUTER_FOLDS):
        held = data.patient_id.isin(test_ids(folds, fold)).to_numpy()
        n = int(held.sum())
        counts[fold] = np.stack([np.bincount(row, minlength=n) for row in rng.integers(0, n, size=(n_boot, n))])
        dev = data.loc[~held]
        development[fold] = (dev.os_time_days.to_numpy(float), dev.os_event.to_numpy(int))
    return counts, development


def weighted_pair_matrices(predictions: list[dict], train_time, train_event):
    """Numerator and denominator of Uno's C at 36 months, one entry per ordered patient pair."""
    t = np.array([item["os_time_days"] for item in predictions], dtype=float)
    e = np.array([item["os_event"] for item in predictions], dtype=int)
    risk = np.array([item["risk"] for item in predictions], dtype=float)
    cases = (e == 1) & (t <= HORIZONS[-1])
    comparable = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    g = censor_survival(train_time, train_event)(t)
    if np.any(comparable & cases[:, None] & (g[:, None] <= 0.05)):
        raise ValueError("Insufficient censoring support")
    denominator = comparable * cases[:, None] / np.maximum(g[:, None], 1e-12) ** 2
    difference = risk[:, None] - risk[None, :]
    concordant = (difference > 1e-8).astype(float)
    concordant += 0.5 * (np.abs(difference) <= 1e-8)
    return denominator * concordant, denominator


def bootstrap_scores(numerator, denominator, counts):
    top = np.einsum("bi,ij,bj->b", counts, numerator, counts, optimize=True)
    bottom = np.einsum("bi,ij,bj->b", counts, denominator, counts, optimize=True)
    return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)


def bootstrap_mean_fold(predictions_by_fold: list[list[dict]], counts: dict, development: dict) -> np.ndarray:
    """Bootstrap distribution of the mean-fold Uno C."""
    return np.mean([bootstrap_scores(*weighted_pair_matrices(p, *development[f]), counts[f])
                    for f, p in enumerate(predictions_by_fold)], axis=0)


def holm(p_values) -> list[float]:
    """Holm step-down adjusted p values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1.0)
    out = np.empty_like(p)
    out[order] = adjusted
    return out.tolist()


def contrast_rows(family: str, pairs, boot, point) -> list[dict]:
    """Paired differences: 95% interval, Wald test with bootstrap SE (Holm within the family), TOST and MDD."""
    rows = []
    for first, second in pairs:
        draws = boot[first] - boot[second]
        difference = point[first] - point[second]
        se = float(np.std(draws, ddof=1))
        p_lower = float(stats.norm.sf((difference + MARGIN) / se))
        p_upper = float(stats.norm.cdf((difference - MARGIN) / se))
        lo90, hi90 = np.percentile(draws, [5, 95])
        rows.append({"family": family, "contrast": f"{first} - {second}", "difference": difference,
                     "se": se, "ci95_lower": float(np.percentile(draws, 2.5)),
                     "ci95_upper": float(np.percentile(draws, 97.5)),
                     "p": float(2 * stats.norm.sf(abs(difference / se))),
                     "ci90_lower": float(lo90), "ci90_upper": float(hi90),
                     "p_tost": max(p_lower, p_upper),
                     "equivalent_within_margin": bool(-MARGIN < lo90 and hi90 < MARGIN),
                     "minimum_detectable_difference": float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se)})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
    return rows
