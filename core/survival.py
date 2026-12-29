"""Cohort loading, locked folds, survival metrics and the L2 Cox model used by every analysis."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from core.cohort import cohort, sha256  # noqa: F401 (re-exported)
from core.paths import COHORT, DEVELOPMENT, FOLDS, ROOT  # noqa: F401 (re-exported)
from core.ridge_cox import RidgeCox

HORIZONS = (365.25, 730.5, 1095.75)
GRID = np.linspace(91.3125, 1095.75, 12)
# L2 penalties: full image representations, and every other block (clinical, radiomics, principal components).
ALPHAS = (0.01, 0.1, 1.0, 10.0)
BASE_ALPHAS = (0.01, 0.1, 1.0)
REPETITIONS = 5
OUTER_FOLDS = 5
INNER_FOLDS = 3
SEED = 20261001


def strata(data: pd.DataFrame) -> np.ndarray:
    # Combine sparse stage classes so all event/stage strata support five folds.
    early = data.overall_stage.astype(str).str.upper().isin(("I", "II"))
    return (data.os_event.astype(str) + "_" + np.where(early, "early", "late")).to_numpy()


def expected_folds(data: pd.DataFrame) -> pd.DataFrame:
    labels = strata(data)
    if min(np.unique(labels, return_counts=True)[1]) < OUTER_FOLDS:
        raise ValueError("Event/stage strata are too small for five outer folds")
    records = []
    for repetition in range(REPETITIONS):
        splitter = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED + repetition)
        for fold, (_, test) in enumerate(splitter.split(data, labels)):
            for index in test:
                records.append((repetition, fold, data.patient_id.iloc[index]))
    return pd.DataFrame(records, columns=["repetition", "fold", "patient_id"]).sort_values(
        ["repetition", "patient_id"]).reset_index(drop=True)


def locked_folds(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    expected = expected_folds(data)
    if path.exists():
        saved = pd.read_csv(path, dtype={"patient_id": str}).sort_values(
            ["repetition", "patient_id"]).reset_index(drop=True)
        if not saved.equals(expected):
            raise ValueError(f"Locked folds differ from this cohort or protocol: {path}")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    expected.to_csv(path, index=False)
    return expected


def inner_assignments(data: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    records = []
    for repetition in range(REPETITIONS):
        for fold in range(OUTER_FOLDS):
            test_ids = set(folds.loc[(folds.repetition == repetition) & (folds.fold == fold), "patient_id"])
            train = data.loc[~data.patient_id.isin(test_ids)].reset_index(drop=True)
            labels = strata(train)
            splitter = StratifiedKFold(INNER_FOLDS, shuffle=True,
                                      random_state=SEED + 100 + repetition * OUTER_FOLDS + fold)
            for inner_fold, (_, validation) in enumerate(splitter.split(train, labels)):
                for index in validation:
                    records.append((repetition, fold, inner_fold, train.patient_id.iloc[index]))
    return pd.DataFrame(records, columns=["repetition", "fold", "inner_fold", "patient_id"])


def load_embeddings(spec: str, data: pd.DataFrame) -> tuple[str, np.ndarray, str, str]:
    if "=" not in spec:
        raise ValueError("Expected MODEL=MANIFEST.csv")
    name, filename = spec.split("=", 1)
    path = Path(filename).resolve()
    if not name or not path.is_file():
        raise ValueError(f"Missing embedding manifest: {spec}")
    manifest = pd.read_csv(path, dtype=str)
    required = {"patient_id", "ct_series_uid", "embedding_path"}
    if not required.issubset(manifest):
        raise ValueError(f"{path} is missing {sorted(required - set(manifest))}")
    if manifest.patient_id.duplicated().any() or not set(data.patient_id) <= set(manifest.patient_id):
        raise ValueError(f"{name}: embeddings must be unique and cover the whole cohort")
    manifest = manifest.set_index("patient_id").loc[data.patient_id]
    if not np.array_equal(manifest.ct_series_uid.to_numpy(), data.ct_series_uid.to_numpy()):
        raise ValueError(f"{name}: CT series UIDs differ from the cohort")
    arrays = []
    dimension = None
    for pid, entry in manifest.iterrows():
        feature_path = Path(entry.embedding_path)
        if not feature_path.is_absolute():
            feature_path = path.parent / feature_path
        if not feature_path.is_file() and (path.parent / feature_path.name).is_file():
            feature_path = path.parent / feature_path.name  # the feature folder was moved after extraction
        if not feature_path.is_file():
            raise FileNotFoundError(f"{name}/{pid}: {feature_path}")
        vector = np.load(feature_path, allow_pickle=False)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"{name}/{pid}: expected a finite 1-D embedding")
        if dimension is None:
            dimension = vector.size
        if vector.size != dimension:
            raise ValueError(f"{name}/{pid}: embedding dimension changed")
        arrays.append(vector.astype(np.float64, copy=False))
    matrix = np.stack(arrays)
    return name, matrix, sha256(path), hashlib.sha256(matrix.tobytes()).hexdigest()


def load_features(model: str, data: pd.DataFrame, folder: Path | None = None) -> np.ndarray:
    """Global vectors of one encoder, in cohort order."""
    folder = folder or ROOT / "outputs/features" / DEVELOPMENT
    return load_embeddings(f"{model}={folder / model / 'original_ct/embedding_manifest.csv'}", data)[1]


def censor_survival(times: np.ndarray, events: np.ndarray):
    """Training-only reverse Kaplan-Meier G(t), events preceding censor ties."""
    unique = np.unique(times)
    at_risk = np.array([(times >= t).sum() - ((times == t) & (events == 1)).sum()
                        for t in unique], dtype=float)
    censored = np.array([((times == t) & (events == 0)).sum() for t in unique], dtype=float)
    survival = np.cumprod(1.0 - np.divide(censored, at_risk,
                                          out=np.zeros_like(censored), where=at_risk > 0))

    def evaluate(query):
        q = np.asarray(query, dtype=float)
        index = np.searchsorted(unique, q, side="right") - 1
        return np.where(index >= 0, survival[np.maximum(index, 0)], 1.0)

    return evaluate


def uno_c(train_time, train_event, test_time, test_event, risk, tau=HORIZONS[-1]):
    g = censor_survival(train_time, train_event)
    cases = (test_event == 1) & (test_time <= tau)
    comparable = ((test_time[:, None] < test_time[None, :]) |
                  ((test_time[:, None] == test_time[None, :]) & (test_event[None, :] == 0)))
    earlier = comparable & cases[:, None]
    weights = 1.0 / np.maximum(g(test_time), 1e-12) ** 2
    if np.any(earlier & (g(test_time)[:, None] <= 0.05)):
        return np.nan
    denominator = np.sum(earlier * weights[:, None])
    if denominator == 0:
        return np.nan
    difference = risk[:, None] - risk[None, :]
    comparison = (difference > 1e-8).astype(float)
    comparison += 0.5 * (np.abs(difference) <= 1e-8)
    return float(np.sum(earlier * comparison * weights[:, None]) / denominator)


def cumulative_auc(train_time, train_event, test_time, test_event, risk, horizon):
    g = censor_survival(train_time, train_event)
    cases = (test_event == 1) & (test_time <= horizon)
    controls = test_time > horizon
    if not cases.any() or not controls.any() or np.min(g(test_time[cases])) <= 0.05:
        return np.nan
    weights = 1.0 / g(test_time[cases])
    difference = risk[cases, None] - risk[None, controls]
    comparison = (difference > 1e-8).astype(float)
    comparison += 0.5 * (np.abs(difference) <= 1e-8)
    return float(np.average(comparison.mean(axis=1), weights=weights))


def brier(train_time, train_event, test_time, test_event, survival, horizon):
    g = censor_survival(train_time, train_event)
    died = (test_event == 1) & (test_time <= horizon)
    alive = test_time > horizon
    if g(horizon) <= 0.05 or (died.any() and np.min(g(test_time[died])) <= 0.05):
        return np.nan
    term = np.zeros(len(test_time), dtype=float)
    term[died] = survival[died] ** 2 / g(test_time[died])
    term[alive] = (1 - survival[alive]) ** 2 / g(horizon)
    return float(term.mean())


def prepare(features, components):
    """Standardization and, if components > 0, PCA."""
    scaler = StandardScaler().fit(features)
    transformed = scaler.transform(features)
    if components == 0:
        pca = None
        columns = [f"feature_{i:04d}" for i in range(features.shape[1])]
        x = pd.DataFrame(transformed, columns=columns)
    else:
        pca = PCA(n_components=min(components, len(features) - 2, features.shape[1]),
                  svd_solver="randomized", random_state=SEED).fit(transformed)
        columns = [f"pc_{i:02d}" for i in range(pca.n_components_)]
        x = pd.DataFrame(pca.transform(transformed), columns=columns)
    return scaler, pca, columns, x


def fit_prepared(x, times, events, penalizer):
    if x.columns[0].startswith("feature_"):
        return RidgeCox(penalizer).fit(x.to_numpy(), times, events)
    x = x.copy()
    x["time"] = times
    x["event"] = events
    model = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
    model.fit(x, duration_col="time", event_col="event", show_progress=False)
    return model


def fit_cox(features, times, events, penalizer, components=0):
    """Cox model on the full standardized vector or, if components > 0, on its principal components."""
    scaler, pca, columns, x = prepare(features, components)
    model = fit_prepared(x, times, events, penalizer)
    return scaler, pca, model, columns


def predict(fitted, features, horizons):
    scaler, pca, model, columns = fitted
    transformed = scaler.transform(features)
    x = pd.DataFrame(pca.transform(transformed) if pca is not None else transformed,
                     columns=columns)
    risk = model.predict_log_partial_hazard(x).to_numpy().reshape(-1)
    survival = model.predict_survival_function(x, times=np.asarray(horizons)).to_numpy().T
    if not np.isfinite(risk).all() or not np.isfinite(survival).all():
        raise ValueError("Cox model returned non-finite predictions")
    return risk, survival


def select_penalty(features, data, inner: pd.DataFrame, components=0):
    """Penalty with the highest mean inner-fold Uno C, for an image representation."""
    alphas = BASE_ALPHAS if components else ALPHAS
    prepared = []
    for inner_fold in range(INNER_FOLDS):
        validation = data.patient_id.isin(inner.loc[inner.inner_fold == inner_fold, "patient_id"]).to_numpy()
        train = ~validation
        t_train = data.os_time_days.to_numpy()[train]
        e_train = data.os_event.to_numpy()[train]
        scaler, pca, columns, x_train = prepare(features[train], components)
        transformed = scaler.transform(features[validation])
        x_validation = pd.DataFrame(pca.transform(transformed) if pca is not None else transformed,
                                    columns=columns)
        prepared.append((x_train, x_validation, t_train, e_train,
                         data.os_time_days.to_numpy()[validation], data.os_event.to_numpy()[validation]))
    scores = []
    for alpha in alphas:
        fold_scores = []
        for x_train, x_validation, t_train, e_train, t_validation, e_validation in prepared:
            model = fit_prepared(x_train, t_train, e_train, alpha)
            risk = model.predict_log_partial_hazard(x_validation).to_numpy().reshape(-1)
            score = uno_c(t_train, e_train, t_validation, e_validation, risk)
            if not np.isfinite(score):
                raise ValueError("Inner validation has insufficient IPCW support")
            fold_scores.append(score)
        scores.append(float(np.mean(fold_scores)))
    return alphas[int(np.argmax(scores))], scores


def fold_metrics(train_time, train_event, test_time, test_event, risk, survival):
    result = {"uno_c_36m": uno_c(train_time, train_event, test_time, test_event, risk)}
    for horizon in HORIZONS:
        column = int(np.argmin(abs(GRID - horizon)))
        result[f"auc_{int(round(horizon / 365.25))}y"] = cumulative_auc(
            train_time, train_event, test_time, test_event, risk, horizon)
        result[f"brier_{int(round(horizon / 365.25))}y"] = brier(
            train_time, train_event, test_time, test_event, survival[:, column], horizon)
    scores = [brier(train_time, train_event, test_time, test_event, survival[:, i], horizon)
              for i, horizon in enumerate(GRID)]
    result["ibs_3m_36m"] = float(np.trapezoid(scores, GRID) / (GRID[-1] - GRID[0])) if np.isfinite(scores).all() else np.nan
    km = KaplanMeierFitter().fit(test_time, event_observed=test_event)
    column_2y = int(np.argmin(abs(GRID - HORIZONS[1])))
    result["calibration_in_large_2y"] = float(survival[:, column_2y].mean() - km.predict(HORIZONS[1]))
    if np.std(risk) > 1e-10:
        calibration_data = pd.DataFrame({"risk": risk, "time": test_time, "event": test_event})
        try:
            calibration = CoxPHFitter().fit(calibration_data, duration_col="time", event_col="event")
            result["calibration_slope"] = float(calibration.params_["risk"])
        except ConvergenceError:
            result["calibration_slope"] = np.nan
    else:
        result["calibration_slope"] = np.nan
    return result
