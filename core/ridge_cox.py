"""L2 Cox regression for full feature vectors, with Efron ties and the Breslow baseline.

The objective is the negative Efron partial log-likelihood per death plus penalizer / 2 * ||beta||^2. The penalty
is a scalar or one value per feature. With an L2 penalty the solution lies in the row space of the training matrix,
so Newton's method runs in at most n coordinates, without loss of information, and the coefficients are mapped back
to the original features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve, svd

MAX_STEPS = 100


class RidgeCox:
    def __init__(self, penalizer):
        if np.any(np.asarray(penalizer) <= 0):
            raise ValueError("Ridge Cox requires a positive penalizer")
        self.penalizer = penalizer

    def fit(self, features, durations, events):
        x = np.asarray(features, dtype=np.float64)
        time = np.asarray(durations, dtype=np.float64)
        event = np.asarray(events, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(time) or len(x) != len(event):
            raise ValueError("Features, durations and events have inconsistent shapes")
        if not np.isfinite(x).all() or not np.isfinite(time).all() or (time <= 0).any():
            raise ValueError("Cox input must be finite with positive durations")
        if not np.isin(event, (0, 1)).all() or not event.any():
            raise ValueError("Cox model requires binary events and at least one death")
        order = np.argsort(-time, kind="mergesort")
        x, time, event = x[order], time[order], event[order]
        root = np.sqrt(np.broadcast_to(np.asarray(self.penalizer, dtype=float), x.shape[1]))
        _, s, vt = svd(x / root, full_matrices=False, check_finite=False)
        keep = s > s[0] * 1e-12
        vt = vt[keep]
        z = (x / root) @ vt.T  # penalty is 1 for every rotated coordinate
        ends = np.flatnonzero(np.r_[time[:-1] != time[1:], True])
        starts = np.r_[0, ends[:-1] + 1]
        deaths = np.add.reduceat(event, starts)
        group = np.repeat(np.arange(len(ends)), ends - starts + 1)
        step_group = np.repeat(np.arange(len(ends)), deaths)
        fractions = np.concatenate([np.arange(c) / c for c in deaths if c])
        n_deaths = int(event.sum())
        observed = z[event == 1].sum(axis=0)

        def loss_only(gamma):
            eta = z @ gamma
            shift = float(eta.max())
            w = np.exp(eta - shift)
            den = np.cumsum(w)[ends[step_group]] - fractions * np.add.reduceat(w * event, starts)[step_group]
            if not (den > 0).all():  # weights underflow: step too long, reject it
                return np.inf, w, den
            loss = (np.log(den).sum() + n_deaths * shift - eta[event == 1].sum()) / n_deaths + 0.5 * gamma @ gamma
            return loss, w, den

        def derivatives(gamma, w, den):
            inverse = np.bincount(step_group, 1 / den, len(ends))
            tied = np.bincount(step_group, fractions / den, len(ends))
            at_risk = np.cumsum(inverse[::-1])[::-1][group] - event * tied[group]
            wz = w[:, None] * z
            means = (np.cumsum(wz, axis=0)[ends[step_group]]
                     - fractions[:, None] * np.add.reduceat(wz * event[:, None], starts, axis=0)[step_group]) / den[:, None]
            gradient = (z.T @ (w * at_risk) - observed) / n_deaths + gamma
            hessian = (z.T @ (at_risk[:, None] * wz) - means.T @ means) / n_deaths
            hessian[np.diag_indices_from(hessian)] += 1.0
            return gradient, hessian

        # Damped Newton: the objective is strongly convex, so this converges to the unique optimum.
        gamma = np.zeros(z.shape[1])
        loss, w, den = loss_only(gamma)
        for iteration in range(MAX_STEPS):
            gradient, hessian = derivatives(gamma, w, den)
            step = solve(hessian, gradient, assume_a="pos", check_finite=False)
            decrement = float(gradient @ step)
            if decrement < 1e-12:
                break
            size = 1.0
            while True:
                candidate = loss_only(gamma - size * step)
                if candidate[0] <= loss - 1e-4 * size * decrement + 1e-14 * abs(loss):
                    break
                size *= 0.5
                if size < 1e-8:
                    raise RuntimeError(f"Ridge Cox did not converge: Newton decrement {decrement:.1e}")
            gamma, (loss, w, den) = gamma - size * step, candidate
        else:
            raise RuntimeError(f"Ridge Cox did not converge in {MAX_STEPS} Newton steps")
        self.n_iter_, self.gradient_ = iteration, float(np.abs(gradient).max())
        self.coef_ = (vt.T @ gamma) / root
        eta = x @ self.coef_
        self.shift_ = float(eta.max())
        risk_sums = np.cumsum(np.exp(eta - self.shift_))[ends]
        positive = deaths > 0
        self.event_times_ = time[ends[positive]][::-1]
        self.cumulative_baseline_hazard_ = np.cumsum((deaths[positive] / risk_sums[positive])[::-1])
        return self

    def predict_log_partial_hazard(self, features):
        return pd.Series(np.asarray(features, dtype=np.float64) @ self.coef_)

    def predict_survival_function(self, features, times):
        query = np.asarray(times, dtype=np.float64)
        indices = np.searchsorted(self.event_times_, query, side="right") - 1
        baseline = np.where(indices < 0, 0.0, self.cumulative_baseline_hazard_[np.maximum(indices, 0)])
        eta = np.asarray(features, dtype=np.float64) @ self.coef_
        relative = np.exp(np.clip(eta - self.shift_, -700, 700))
        return pd.DataFrame(np.exp(-relative[:, None] * baseline[None, :]).T, index=query)
