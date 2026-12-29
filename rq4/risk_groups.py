"""RQ4: low, intermediate and high risk groups, with thresholds fixed on LUNG1.

    python -m rq4.risk_groups

The thresholds are the tertiles of the risk in the training patients of each model: the development set of the
fold for the LUNG1 out-of-fold groups, all LUNG1 patients for the external groups. They are applied unchanged.
Writes groups.csv and tests.csv to outputs/rq4/risk_groups/, and outputs/figures/results_risk_groups.pdf.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from core.paths import DEVELOPMENT
from core.survival import COHORT, ROOT, cohort
from rq1.comparisons import saved_fit
from rq4.external_validation import HORIZON, OUTPUT as EXTERNAL_OUTPUT, apply, external_cohort, frozen_models

OUTPUT = ROOT / "outputs/rq4/risk_groups"
FIGURE = ROOT / "outputs/figures/results_risk_groups.pdf"
MODELS = {"Clinical+Volume": "C1", "COLIPRI": "colipri", "TANGERINE": "tangerine"}
GROUPS = ("Low", "Intermediate", "High")
COLORS = {"Low": "#2a9d8f", "Intermediate": "#8d99ae", "High": "#c0392b"}


def tertile(risk: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return np.array(GROUPS, dtype=object)[np.searchsorted(cuts, risk, side="right")]


def internal_groups(model: str) -> pd.DataFrame:
    frames = []
    for fold in range(5):
        fit = saved_fit(model, fold)
        frame = pd.DataFrame(fit["predictions"])
        frames.append(frame.assign(group=tertile(frame.risk.to_numpy(), np.asarray(fit["risk_tertiles"]))))
    return pd.concat(frames, ignore_index=True)


def external_groups(model: str, frozen: dict, lung1: pd.DataFrame) -> pd.DataFrame:
    risk, _ = apply(frozen, lung1, ROOT / "outputs/features" / DEVELOPMENT)
    predictions = pd.read_csv(EXTERNAL_OUTPUT / "predictions.csv", dtype={"patient_id": str})
    frame = predictions[predictions.model == model].merge(
        external_cohort(outcomes=True)[["patient_id", "os_time_days", "os_event"]], on="patient_id")
    return frame.assign(group=tertile(frame.risk.to_numpy(), np.quantile(risk, [1 / 3, 2 / 3])))


def summarize(frame: pd.DataFrame, cohort_label: str, model_label: str) -> tuple[list[dict], dict]:
    rows = []
    for group in GROUPS:
        sub = frame.loc[frame.group == group]
        km = KaplanMeierFitter().fit(sub.os_time_days, sub.os_event)
        s = float(km.survival_function_at_times(HORIZON).iloc[0])
        ci = km.confidence_interval_survival_function_
        idx = ci.index[ci.index <= HORIZON].max()
        rows.append({"cohort": cohort_label, "model": model_label, "group": group, "n": len(sub),
                     "deaths_36m": int(((sub.os_event == 1) & (sub.os_time_days <= HORIZON)).sum()),
                     "km_survival_36m": s, "ci_lower": float(ci.loc[idx].iloc[0]),
                     "ci_upper": float(ci.loc[idx].iloc[1])})
    two = frame.loc[frame.group.isin(["Low", "High"])].assign(high=lambda d: (d.group == "High").astype(int))
    cox = CoxPHFitter().fit(two[["os_time_days", "os_event", "high"]], "os_time_days", "os_event")
    lr = multivariate_logrank_test(frame.os_time_days, frame.group, frame.os_event)
    test = {"cohort": cohort_label, "model": model_label,
            "hr_high_vs_low": float(np.exp(cox.params_["high"])),
            "hr_ci_lower": float(np.exp(cox.confidence_intervals_.iloc[0, 0])),
            "hr_ci_upper": float(np.exp(cox.confidence_intervals_.iloc[0, 1])),
            "logrank_p": float(lr.p_value)}
    return rows, test


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    lung1, frozen = cohort(COHORT), frozen_models()
    groups, rows, tests = {}, [], []
    for label, model in MODELS.items():
        for cohort_label, frame in (("LUNG1 (out-of-fold)", internal_groups(model)),
                                    ("NSCLC-Radiogenomics", external_groups(model, frozen[model], lung1))):
            summary, test = summarize(frame, cohort_label, label)
            rows += summary
            tests.append(test)
            groups[(cohort_label, label)] = frame
    for folder in (OUTPUT, FIGURE.parent):
        folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "groups.csv", index=False)
    pd.DataFrame(tests).to_csv(OUTPUT / "tests.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    test_lookup = {(t["cohort"], t["model"]): t for t in tests}
    for i, cohort_label in enumerate(("LUNG1 (out-of-fold)", "NSCLC-Radiogenomics")):
        for j, label in enumerate(MODELS):
            ax, frame = axes[i, j], groups[(cohort_label, label)]
            for group in GROUPS:
                sub = frame.loc[frame.group == group]
                KaplanMeierFitter().fit(sub.os_time_days / 30.4375, sub.os_event,
                                        label=f"{group} (n={len(sub)})").plot_survival_function(
                    ax=ax, ci_show=False, color=COLORS[group], lw=1.2)
            t = test_lookup[(cohort_label, label)]
            p = t["logrank_p"]
            ax.text(0.97, 0.97, f"HR high/low {t['hr_high_vs_low']:.2f}\n"
                    f"log-rank $p$ {'<0.001' if p < 0.001 else f'= {p:.3f}'}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7)
            ax.axvline(36, color="0.6", lw=0.6, ls=":")
            ax.set_xlim(0, 60)
            ax.set_ylim(0, 1.02)
            if i == 0:
                ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=6.5, frameon=False)
            else:
                ax.legend(loc="lower left", fontsize=6.5, frameon=False)
            ax.set_xlabel("Months" if i == 1 else "")
            ax.set_ylabel(f"{cohort_label}\nOverall survival" if j == 0 else "")
            if i == 0:
                ax.set_title(label, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURE)


if __name__ == "__main__":
    main()
