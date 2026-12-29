"""RQ4: calibration of the predicted 36-month mortality in LUNG1 and in NSCLC-Radiogenomics.

    python -m rq4.calibration

Internal: out-of-fold predictions of the RQ1 models. Brier score at 36 months and integrated Brier score (3 to 36
months), mean over folds; mean predicted against Kaplan-Meier mortality; mean-fold calibration slope.

External: predictions of the frozen models (rq4.external_validation), with the LUNG1 baseline hazard, with the
baseline hazard re-estimated, or with baseline and slope re-estimated. Recalibration is fitted and evaluated by
20 repetitions of stratified five-fold cross-validation, so no patient's prediction uses its own outcome.

A Kaplan-Meier model without covariates is the reference in both cohorts.
Writes internal.csv and external.csv to outputs/rq4/calibration/, and outputs/figures/calibration_curves.pdf.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.model_selection import StratifiedKFold

from core.stats import test_ids
from core.survival import COHORT, FOLDS, GRID, ROOT, brier, cohort, locked_folds
from rq1.comparisons import saved_fit
from rq4.external_validation import HORIZON, OUTPUT as EXTERNAL_OUTPUT, external_cohort
from rq4.freeze_models import external_models

OUTPUT = ROOT / "outputs/rq4/calibration"
FIGURE = ROOT / "outputs/figures/calibration_curves.pdf"
REPEATS = 20
SEED = 20261124
CURVES = {"stage_volume": ("Stage+Volume", "#6250d6", "s"), "C1": ("Clinical+Volume", "#008300", "D"),
          "radiomics": ("GTV radiomics", "#8a8984", "v"), "colipri": ("COLIPRI", "#2a78d6", "o"),
          "tangerine": ("TANGERINE", "#eb6834", "^")}


def km_mortality(time: np.ndarray, event: np.ndarray) -> float:
    return float(1 - KaplanMeierFitter().fit(time, event).predict(HORIZON))


def internal(data: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    null = []
    for fold in range(5):
        test = data.patient_id.isin(test_ids(folds, fold)).to_numpy()
        km = KaplanMeierFitter().fit(time[~test], event[~test])
        scores = [brier(time[~test], event[~test], time[test], event[test],
                        np.full(test.sum(), float(km.predict(t))), t) for t in GRID]
        null.append((scores[-1], np.trapezoid(scores, GRID) / (GRID[-1] - GRID[0])))
    brier_36m, ibs = np.mean(null, axis=0)
    rows, frames = [{"model": "km_null", "brier_36m": brier_36m, "ibs_3m_36m": ibs}], []
    for model in external_models():
        fits = [saved_fit(model, fold) for fold in range(5)]
        metrics = pd.DataFrame([f["metrics"] for f in fits]).mean()
        frame = pd.concat([pd.DataFrame(f["predictions"]) for f in fits]).assign(model=model)
        frame["survival_36m"] = np.exp(-frame.risk_36m)
        rows.append({"model": model, "brier_36m": metrics.brier_3y, "ibs_3m_36m": metrics.ibs_3m_36m,
                     "calibration_slope": metrics.calibration_slope,
                     "predicted_mortality_36m": float(1 - frame.survival_36m.mean()),
                     "observed_mortality_36m": km_mortality(time, event)})
        frames.append(frame)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def breslow_h0(lp: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Breslow cumulative baseline hazard at 36 months for a fixed linear predictor."""
    w = np.exp(lp - lp.max())
    h = 0.0
    for t in np.unique(time[(event == 1) & (time <= HORIZON)]):
        h += ((time == t) & (event == 1)).sum() / w[time >= t].sum()
    return h * np.exp(-lp.max())


def recalibrate(lp, time, event, train, test, slope: bool) -> np.ndarray:
    beta = 1.0
    if slope:
        frame = pd.DataFrame({"lp": lp[train], "time": time[train], "event": event[train]})
        beta = float(CoxPHFitter().fit(frame, "time", "event").params_["lp"])
    h0 = breslow_h0(beta * lp[train], time[train], event[train])
    return np.exp(-h0 * np.exp(beta * lp[test]))


def external() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = external_cohort(outcomes=True).set_index("patient_id")
    pred = pd.read_csv(EXTERNAL_OUTPUT / "predictions.csv", dtype={"patient_id": str})
    ids = pred.loc[pred.model == "C1", "patient_id"].to_numpy()
    time = data.loc[ids, "os_time_days"].to_numpy(float)
    event = data.loc[ids, "os_event"].to_numpy(int)
    observed = km_mortality(time, event)
    strata = ((event == 1) & (time <= HORIZON)).astype(int)
    splits = [list(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(ids, strata)) for r in range(REPEATS)]

    def brier36(s):
        return brier(time, event, time, event, s, HORIZON)

    null = []
    for folds in splits:
        s = np.empty(len(ids))
        for train, test in folds:
            s[test] = 1 - km_mortality(time[train], event[train])
        null.append(brier36(s))
    rows, curves = [{"model": "km_null", "brier_36m_recal_baseline": float(np.mean(null)),
                     "observed_mortality_36m": observed}], []
    for model in external_models():
        m = pred.loc[pred.model == model].set_index("patient_id").loc[ids]
        lp, s_orig = m.risk.to_numpy(float), m.survival_36m.to_numpy(float)
        row = {"model": model, "observed_mortality_36m": observed,
               "predicted_mortality_36m_original": float(1 - s_orig.mean()), "brier_36m_original": brier36(s_orig)}
        for name, slope in (("baseline", False), ("slope", True)):
            stack = np.empty((REPEATS, len(ids)))
            for r, folds in enumerate(splits):
                for train, test in folds:
                    stack[r, test] = recalibrate(lp, time, event, train, test, slope)
            row[f"predicted_mortality_36m_recal_{name}"] = float(1 - stack.mean())
            row[f"brier_36m_recal_{name}"] = float(np.mean([brier36(s) for s in stack]))
            if model in CURVES:
                curves.append(pd.DataFrame({"model": model, "condition": name, "patient_id": ids,
                                            "os_time_days": time, "os_event": event,
                                            "survival_36m": stack.mean(axis=0)}))
        if model in CURVES:
            curves.append(pd.DataFrame({"model": model, "condition": "original", "patient_id": ids,
                                        "os_time_days": time, "os_event": event, "survival_36m": s_orig}))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def grouped(frame: pd.DataFrame, groups: int) -> pd.DataFrame:
    """Mean predicted and Kaplan-Meier observed 36-month mortality by quantile group of predicted mortality."""
    mortality = 1 - frame.survival_36m.to_numpy()
    bins = pd.qcut(pd.Series(mortality).rank(method="first"), groups, labels=False).to_numpy()
    out = []
    for g in range(groups):
        sub = frame.loc[bins == g]
        km = KaplanMeierFitter().fit(sub.os_time_days, sub.os_event)
        ci = km.confidence_interval_survival_function_
        idx = ci.index[ci.index <= HORIZON].max()
        out.append({"predicted": float(mortality[bins == g].mean()), "observed": float(1 - km.predict(HORIZON)),
                    "lower": float(1 - ci.loc[idx].iloc[1]), "upper": float(1 - ci.loc[idx].iloc[0])})
    return pd.DataFrame(out)


def figure(oof: pd.DataFrame, curves: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8a8984", "pdf.fonttype": 42})
    panels = [("(a) LUNG1, out-of-fold", oof, 5),
              ("(b) External, LUNG1 baseline", curves.loc[curves.condition == "original"], 4),
              ("(c) External, new baseline", curves.loc[curves.condition == "baseline"], 4),
              ("(d) External, new baseline + slope", curves.loc[curves.condition == "slope"], 4)]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35), sharex=True, sharey=True)
    for ax, (title, frame, groups) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=0.8, ls="--", zorder=0)
        for offset, (model, (label, color, marker)) in zip(np.linspace(-0.008, 0.008, len(CURVES)), CURVES.items()):
            g = grouped(frame.loc[frame.model == model], groups)
            ax.errorbar(g.predicted + offset, g.observed, yerr=[g.observed - g.lower, g.upper - g.observed],
                        color=color, marker=marker, ms=3.5, lw=1.0, elinewidth=0.5, capsize=0, label=label)
        ax.set_title(title, fontsize=7.5, loc="left", va="bottom")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed 36-month mortality")
    fig.supxlabel("Predicted 36-month mortality", fontsize=8, y=0.1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGURE, bbox_inches="tight")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    data = cohort(COHORT)
    internal_table, held_out = internal(data, locked_folds(data, FOLDS))
    external_table, curves = external()
    for folder in (OUTPUT, FIGURE.parent):
        folder.mkdir(parents=True, exist_ok=True)
    internal_table.to_csv(OUTPUT / "internal.csv", index=False)
    external_table.to_csv(OUTPUT / "external.csv", index=False)
    figure(held_out, curves)
    print(internal_table.round(3).to_string(index=False))
    print(external_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
