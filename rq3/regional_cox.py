"""RQ3, regional pooling: Cox models on the saved tokens averaged over each region.

    python -m rq3.regional_cox

Each vector is the mean of the tokens weighted by the fraction of the token occupied by the region
(rq3.region_weights). Regions:

    all, tumor, peri20, tumor_peri20     whole field, primary GTV, 0-20 mm shell, GTV and shell
    non_gtv, gtv_all, non_gtv_all        tokens not touching the primary GTV; all GTVs; tokens not touching any GTV
    lungs_hx, heart_hx, esophagus_hx     organs, without any token touching a GTV

Writes to outputs/rq3/regional_cox/. The differences between each organ and the tokens outside the GTVs form one
Holm family.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core.models import ENCODERS
from core.survival import COHORT, FOLDS, ROOT, cohort, locked_folds
from rq2.heads import load_tokens
from rq3.probes import compare, fit_features
from rq3.region_weights import OUTPUT as WEIGHTS

OUTPUT = ROOT / "outputs/rq3/regional_cox"
ORGANS = ("lungs", "heart", "esophagus")
REGIONS = ("all", "tumor", "non_gtv", "peri20", "tumor_peri20", "gtv_all", "non_gtv_all", *(f"{o}_hx" for o in ORGANS))
TUMOUR_CONTRASTS = (("tumor", "all"), ("non_gtv", "all"), ("tumor", "non_gtv"), ("peri20", "tumor"),
                    ("tumor_peri20", "tumor"))
ORGAN_CONTRASTS = tuple((f"{o}_hx", "non_gtv_all") for o in ORGANS)
STRUCTURE_CONTRASTS = (("non_gtv_all", "non_gtv"), ("non_gtv_all", "all"), ("gtv_all", "all"), ("gtv_all", "tumor"),
                       *ORGAN_CONTRASTS)
SEED = 20261012


def region_vectors(model: str, data: pd.DataFrame) -> dict[str, np.ndarray]:
    tokens, _ = load_tokens(model, data)
    weights = {}
    for region in ("tumor", "peri20", "gtv_all", *ORGANS):
        weights[region] = np.stack([np.load(WEIGHTS / region / model / f"{pid}.npy") for pid in data.patient_id])
    every_gtv = np.maximum(weights["gtv_all"], weights["tumor"])
    pools = {"all": np.ones_like(every_gtv), "tumor": weights["tumor"], "non_gtv": weights["tumor"] == 0,
             "peri20": weights["peri20"], "tumor_peri20": np.minimum(weights["tumor"] + weights["peri20"], 1),
             "gtv_all": every_gtv, "non_gtv_all": every_gtv == 0,
             **{f"{organ}_hx": weights[organ] * (every_gtv == 0) for organ in ORGANS}}
    vectors = {}
    for region in REGIONS:
        w = pools[region].astype(np.float32)
        total = w.sum(axis=1)
        if (total <= 0).any():
            raise ValueError(f"{model}: empty {region} region")
        vectors[region] = np.stack([np.einsum("n,nd->d", a, b.astype(np.float32), optimize=True) / t
                                    for a, b, t in zip(w, tokens, total)]).astype(np.float32)
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--bootstrap-structures", type=int, default=10000, help="nodal and organ comparisons")
    args = parser.parse_args()
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    if not (OUTPUT / "out_of_fold_predictions.csv").exists():
        matrices = {(m, region): x for m in ENCODERS for region, x in region_vectors(m, data).items()}
        fit_features(data, folds, matrices, OUTPUT, args.workers)
    for name, contrasts, n_boot, family in (("tumour", TUMOUR_CONTRASTS, args.bootstrap, ()),
                                            ("structures", STRUCTURE_CONTRASTS, args.bootstrap_structures, ORGAN_CONTRASTS)):
        summary, differences = compare(data, folds, OUTPUT, contrasts, n_boot, SEED, family)
        summary.to_csv(OUTPUT / f"{name}_summary.csv", index=False)
        differences.to_csv(OUTPUT / f"{name}_differences.csv", index=False)
        print(summary.pivot(index="model", columns="feature", values="uno_c_36m").round(3).to_string())


if __name__ == "__main__":
    main()
