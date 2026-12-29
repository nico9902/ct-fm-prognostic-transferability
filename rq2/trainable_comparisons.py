"""RQ2: every trainable model against the frozen linear Cox model of the same representation.

    python -m rq2.trainable_comparisons

Run after rq2.train_heads and rq2.train_adaptation. The frozen Cox model (full vector) is fitted here, with the penalty
chosen on the inner folds of the trainable models. Holm adjustment over all the comparisons.
Writes outputs/rq2/frozen/{fold_metrics,out_of_fold_predictions}.csv and outputs/rq2/trainable_comparisons.csv.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from core.models import ENCODERS, TUMOUR_NETWORKS
from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples, test_ids
from core.survival import (
    COHORT, FOLDS, GRID, ROOT, cohort, fit_cox, inner_assignments, load_features, locked_folds, predict, select_penalty,
    uno_c,
)

FROZEN = ROOT / "outputs/rq2/frozen"
BOOT_SEED = 20261026
METHODS = {"mlp": "heads/final/mlp", "sqa": "heads/final/sqa", "lora": "adaptation/lora", "partial": "adaptation/partial"}


def fit_frozen(task: tuple) -> tuple[dict, pd.DataFrame]:
    model, fold, data, held, inner = task
    x, test = load_features(model, data), data.patient_id.isin(held).to_numpy()
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    alpha, scores = select_penalty(x[~test], data.loc[~test].reset_index(drop=True), inner)
    risk, _ = predict(fit_cox(x[~test], time[~test], event[~test], alpha), x[test], GRID)
    metrics = {"model": model, "fold": fold, "alpha": alpha, "inner_uno_c_36m": max(scores),
               "uno_c_36m": uno_c(time[~test], event[~test], time[test], event[test], risk)}
    return metrics, pd.DataFrame({"model": model, "fold": fold, "patient_id": data.patient_id[test],
                                  "os_time_days": time[test], "os_event": event[test], "risk": risk})


def frozen_models(data: pd.DataFrame, folds: pd.DataFrame, workers: int) -> None:
    inner = inner_assignments(data, folds)
    tasks = [(model, fold, data, test_ids(folds, fold), inner[(inner.repetition == 0) & (inner.fold == fold)])
             for model in ENCODERS + TUMOUR_NETWORKS for fold in range(5)]
    with ProcessPoolExecutor(workers) as pool:
        metrics, frames = zip(*pool.map(fit_frozen, tasks))
    FROZEN.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(FROZEN / "fold_metrics.csv", index=False)
    pd.concat(frames).to_csv(FROZEN / "out_of_fold_predictions.csv", index=False)


def predictions(model: str, method: str) -> pd.DataFrame:
    if method == "frozen":
        frame = pd.read_csv(FROZEN / "out_of_fold_predictions.csv", dtype={"patient_id": str})
        return frame[frame.model == model]
    return pd.read_csv(ROOT / "outputs/rq2" / METHODS[method] / model / "out_of_fold_predictions.csv",
                       dtype={"patient_id": str})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    if not (FROZEN / "out_of_fold_predictions.csv").exists():
        frozen_models(data, folds, args.workers)
    counts, development = fold_resamples(data, folds, args.bootstrap, BOOT_SEED)
    boot, point, pairs = {}, {}, []
    for model in ENCODERS + TUMOUR_NETWORKS:
        methods = list(METHODS) if model in ENCODERS else ["mlp"]
        for method in ["frozen", *methods]:
            frame = predictions(model, method).sort_values("patient_id")
            if frame.patient_id.tolist() != data.patient_id.tolist():
                raise ValueError(f"{model}/{method}: predictions do not cover the cohort once")
            by_fold = [frame[frame.fold == f] for f in range(5)]
            name = f"{model}/{method}"
            boot[name] = bootstrap_mean_fold([f.to_dict("records") for f in by_fold], counts, development)
            point[name] = float(np.mean([uno_c(*development[i], f.os_time_days.to_numpy(float),
                                               f.os_event.to_numpy(int), f.risk.to_numpy(float))
                                         for i, f in enumerate(by_fold)]))
        pairs += [(f"{model}/{method}", f"{model}/frozen") for method in methods]
    table = pd.DataFrame(contrast_rows("trainable", pairs, boot, point))
    table.insert(0, "method", [first.split("/")[1] for first, _ in pairs])
    table.insert(0, "model", [first.split("/")[0] for first, _ in pairs])
    table["uno_c_36m"] = [point[first] for first, _ in pairs]
    table["reference_uno_c_36m"] = [point[second] for _, second in pairs]
    table.to_csv(ROOT / "outputs/rq2/trainable_comparisons.csv", index=False)
    print(table[["model", "method", "uno_c_36m", "difference", "ci95_lower", "ci95_upper", "p_holm"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
