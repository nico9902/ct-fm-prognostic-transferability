"""Survival metrics, locked folds and Cox models on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter

from core.ridge_cox import RidgeCox
from core.stats import bootstrap_mean_fold, fold_resamples, holm
from core.survival import GRID, REPETITIONS, brier, censor_survival, cumulative_auc, fit_cox, locked_folds, predict, uno_c


def synthetic_cohort(n=60):
    return pd.DataFrame({
        "patient_id": [f"P{i:03d}" for i in range(n)],
        "ct_series_uid": [f"UID{i}" for i in range(n)],
        "overall_stage": ["I" if i % 2 else "IIIb" for i in range(n)],
        "os_event": [0 if i % 5 == 0 else 1 for i in range(n)],
        "os_time_days": [1400. if i % 5 == 0 else float(100 + 11 * i) for i in range(n)],
    })


def test_ipcw_metrics_without_censoring():
    train_time = np.array([1., 2., 3., 4.])
    train_event = np.ones(4, dtype=int)
    test_time = np.array([1., 2., 3.])
    test_event = np.ones(3, dtype=int)
    assert uno_c(train_time, train_event, test_time, test_event,
                    np.array([3., 2., 1.]), tau=4) == 1.0
    assert uno_c(train_time, train_event, test_time, test_event,
                    np.array([1., 2., 3.]), tau=4) == 0.0
    assert cumulative_auc(train_time, train_event, test_time, test_event,
                             np.array([3., 2., 1.]), horizon=2.5) == 1.0
    assert brier(train_time, train_event, test_time, test_event,
                    np.array([0., 0., 1.]), horizon=2.5) == 0.0


def test_uno_c_event_and_censoring_tie():
    train_time, train_event = np.array([1., 2., 3., 4.]), np.ones(4, dtype=int)
    # With an event/censor tie, the event is comparable to the censored case.
    tied_time = np.array([1., 1., 2.])
    tied_event = np.array([1, 0, 1])
    assert uno_c(train_time, train_event, tied_time, tied_event,
                    np.array([3., 1., 2.]), tau=3) == 1.0
    reverse_km = censor_survival(tied_time, tied_event)
    assert reverse_km(1.) == 0.5


def test_locked_folds_and_train_only_cox(tmp_path):
    data, rng = synthetic_cohort(), np.random.default_rng(17)
    n = len(data)
    folds_path = tmp_path / "folds.csv"
    folds = locked_folds(data, folds_path)
    assert len(folds) == n * REPETITIONS
    assert not folds.duplicated(["repetition", "patient_id"]).any()
    assert locked_folds(data, folds_path).equals(folds)
    feature = rng.normal(size=(n, 24))
    fitted = fit_cox(feature[:45], data.os_time_days.to_numpy()[:45],
                        data.os_event.to_numpy()[:45], 0.1, 8)
    risk, survival = predict(fitted, feature[45:], GRID)
    assert risk.shape == (15,) and survival.shape == (15, len(GRID))
    assert np.isfinite(risk).all() and np.isfinite(survival).all()
    assert np.all((survival >= 0) & (survival <= 1))


def test_locked_folds_reject_another_cohort(tmp_path):
    locked_folds(synthetic_cohort(60), tmp_path / "folds.csv")
    with pytest.raises(ValueError):
        locked_folds(synthetic_cohort(65), tmp_path / "folds.csv")


def test_ridge_cox_high_dimension_with_tied_events():
    rng = np.random.default_rng(9)
    features = rng.normal(size=(80, 120))
    baseline_risk = features[:, 0] - 0.7 * features[:, 1]
    durations = np.maximum(1, np.round(rng.exponential(10, 80) / np.exp(baseline_risk / 2)))
    events = rng.binomial(1, 0.8, 80)
    model = RidgeCox(0.1).fit(features, durations, events)
    risks = model.predict_log_partial_hazard(features).to_numpy()
    survival = model.predict_survival_function(features, [1, 5, 10]).to_numpy()
    assert model.coef_.shape == (120,)
    assert np.isfinite(risks).all()
    assert survival.shape == (3, 80)
    assert np.all((survival >= 0) & (survival <= 1))
    assert np.all(np.diff(survival, axis=0) <= 0)
    assert np.linalg.norm(model.coef_) > 0


def test_ridge_cox_matches_lifelines():
    """Same objective as lifelines, whose penalty is relative to the likelihood per patient instead of per death."""
    rng = np.random.default_rng(3)
    features = rng.normal(size=(150, 6))
    features = (features - features.mean(0)) / features.std(0, ddof=1)  # lifelines standardizes internally
    durations = np.maximum(1, np.round(rng.exponential(20, 150) * np.exp(-0.6 * features[:, 0])))
    events = rng.binomial(1, 0.7, 150)
    penalty = np.array([0.01, 0.01, 0.1, 0.1, 1.0, 1.0])
    reference = CoxPHFitter(penalizer=penalty, l1_ratio=0.0).fit(
        pd.DataFrame(features).assign(time=durations, event=events), "time", "event")
    model = RidgeCox(penalty * len(events) / events.sum()).fit(features, durations, events)
    np.testing.assert_allclose(model.coef_, reference.params_.to_numpy(), atol=1e-4)


def test_ridge_cox_solution_is_stationary():
    rng = np.random.default_rng(5)
    model = RidgeCox(0.01).fit(rng.normal(size=(60, 500)), rng.exponential(10, 60) + 0.1, rng.binomial(1, 0.8, 60))
    assert model.gradient_ < 1e-5


def test_weighted_bootstrap_matches_direct_resampling(tmp_path):
    data = synthetic_cohort()
    folds = locked_folds(data, tmp_path / "folds.csv")
    risk = np.random.default_rng(3).normal(size=len(data))
    counts, development = fold_resamples(data, folds, 4, seed=5)
    first = folds[folds.repetition == 0].set_index("patient_id").fold.loc[data.patient_id].to_numpy()
    held = [np.flatnonzero(first == fold) for fold in range(5)]
    predictions = [[{"os_time_days": data.os_time_days[i], "os_event": data.os_event[i], "risk": risk[i]} for i in rows]
                   for rows in held]
    boot = bootstrap_mean_fold(predictions, counts, development)
    for draw in range(4):
        scores = []
        for fold, rows in enumerate(held):
            sample = np.repeat(rows, counts[fold][draw])
            scores.append(uno_c(*development[fold], data.os_time_days.to_numpy()[sample],
                                data.os_event.to_numpy()[sample], risk[sample]))
        assert boot[draw] == pytest.approx(np.mean(scores), abs=1e-10)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
