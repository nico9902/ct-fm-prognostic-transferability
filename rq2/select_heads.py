"""Choose the training epochs of each head from the inner folds.

    python -m rq2.select_heads

For every outer fold, the epoch with the highest mean validation Uno C over the three inner folds is kept
(the earliest one on ties). Epochs with an undefined score in any inner fold are not eligible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.models import ENCODERS, TUMOUR_NETWORKS
from core.stats import write_json
from rq2.train_heads import OUTPUT


def history(root: Path, method: str, model: str, fold: int, inner_fold: int) -> dict[int, float]:
    payload = json.loads((root / "inner" / method / model / f"fold_{fold}_inner_{inner_fold}.json").read_text())
    return {h["epoch"]: h["val_uno_c_36m"] for h in payload["validation_history"] if h["val_uno_c_36m"] is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    root = parser.parse_args().output_root
    selection = {"mlp": {}, "sqa": {}}
    for method, models in (("mlp", ENCODERS + TUMOUR_NETWORKS), ("sqa", ENCODERS)):
        for model in models:
            if not (root / "inner" / method / model).exists():
                print(f"{method}/{model}: no inner stage, skipped")
                continue
            selection[method][model] = {}
            for fold in range(5):
                inner = [history(root, method, model, fold, k) for k in range(3)]
                means = {e: sum(h[e] for h in inner) / 3 for e in sorted(inner[0]) if all(e in h for h in inner)}
                best = max(means, key=means.get)  # ascending epochs: the earliest wins ties
                selection[method][model][str(fold)] = {"epochs": best, "mean_validation_uno_c_36m": means[best]}
            print(method, model, {k: v["epochs"] for k, v in selection[method][model].items()})
    write_json(root / "selected_epochs.json", selection)


if __name__ == "__main__":
    main()
