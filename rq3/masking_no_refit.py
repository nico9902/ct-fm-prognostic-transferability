"""RQ3, native-token masking without refitting.

    python -m rq3.masking_no_refit

The Cox model fitted on the original vectors is applied unchanged to the vectors of the held-out patients with
the tumour (or the control) hidden. rq3.masking_cox asks whether the masked vectors still contain prognostic
information; this asks whether the original model relies on the tumour tokens. Run after rq3.masking_cox.
Writes summary.csv and differences.csv to outputs/rq3/masking_no_refit/.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core.models import ENCODERS
from core.stats import bootstrap_mean_fold, contrast_rows, fold_resamples, test_ids
from core.survival import COHORT, FOLDS, GRID, ROOT, cohort, fit_cox, locked_folds, predict, uno_c
from rq3.masking_cox import ANALYSES, OUTPUT as REFITTED, load_vectors, patients

OUTPUT = ROOT / "outputs/rq3/masking_no_refit"
BOOT_SEED = 20261019


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    full = cohort(COHORT)
    folds = locked_folds(full, FOLDS)
    summary, differences = [], []
    for analysis in ("primary", "control"):
        keep, conditions, *_ = ANALYSES[analysis]
        data = patients(analysis, full)
        time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
        counts, development = fold_resamples(data, folds, args.bootstrap, BOOT_SEED)
        saved = pd.read_csv(REFITTED / analysis / "fold_metrics.csv").set_index(["model", "feature", "fold"]).alpha
        for model in ENCODERS:
            for readout in (keep, "global"):
                vectors = load_vectors(model, data, readout, conditions)
                original = f"{readout}__original"
                predictions = {condition: [] for condition in conditions}
                scores = {condition: [] for condition in conditions}
                for fold in range(5):
                    test = data.patient_id.isin(test_ids(folds, fold)).to_numpy()
                    fitted = fit_cox(vectors[original][~test], time[~test], event[~test],
                                     saved[(model, original, fold)])
                    for condition in conditions:
                        risk, _ = predict(fitted, vectors[f"{readout}__{condition}"][test], GRID)
                        scores[condition].append(uno_c(*development[fold], time[test], event[test], risk))
                        predictions[condition].append([
                            {"patient_id": p, "os_time_days": t, "os_event": e, "risk": r}
                            for p, t, e, r in zip(data.patient_id[test], time[test], event[test], risk)])
                boot = {c: bootstrap_mean_fold(predictions[c], counts, development) for c in conditions}
                point = {c: float(np.mean(scores[c])) for c in conditions}
                risks = {c: pd.Series([p["risk"] for f in predictions[c] for p in f]) for c in conditions}
                key = {"analysis": analysis, "model": model, "readout": readout}
                summary += [{**key, "condition": c, "uno_c_36m": point[c], "ci95_lower": np.percentile(boot[c], 2.5),
                             "ci95_upper": np.percentile(boot[c], 97.5),
                             "spearman_with_original": risks[c].corr(risks["original"], method="spearman")}
                            for c in conditions]
                pairs = [("original", c) for c in conditions[1:]]
                if analysis == "control":
                    pairs.append(("control_masked", "gtv_masked"))
                differences += [{**key, **{k: row[k] for k in ("contrast", "difference", "ci95_lower", "ci95_upper")}}
                                for row in contrast_rows("", pairs, boot, point)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame(differences).to_csv(OUTPUT / "differences.csv", index=False)
    print(pd.DataFrame(differences).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
