"""RQ4: LoRA adaptation on all LUNG1 patients, applied to NSCLC-Radiogenomics.

    python -m rq4.lora_external --model colipri --stage train
    python -m rq4.lora_external --model colipri --stage predict     # outcomes are dropped before any prediction
    python -m rq4.lora_external --model colipri --stage evaluate

Same settings as rq2.train_adaptation (configs/adaptation.json). Needs features.encoder_inputs for both cohorts,
and rq4.external_validation for the comparison with the frozen encoder. The evaluation is not adjusted for
multiplicity. Writes to outputs/rq4/lora/<model>/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch

from core.models import ENCODERS
from core.stats import write_json
from core.paths import EXTERNAL
from core.survival import COHORT, GRID, ROOT, cohort, uno_c
from features.encoders import load_encoder
from rq2.adaptation import CONFIG, AdaptedRisk, load_inputs, load_settings
from rq2.heads import breslow_survival
from rq2.train_adaptation import PRECISIONS, SEED, adapt, check_gpu, predict_risk, trainable_state
from rq4.external_validation import calibration, external_cohort

OUTPUT = ROOT / "outputs/rq4/lora"
BOOT_SEED = 20261023


def train(model: str, output: Path, settings: dict, precision: str) -> None:
    if (output / "adapter.pt").exists():
        raise SystemExit(f"Already trained: {output}")
    data = cohort(COHORT)
    paths = load_inputs(model, data)
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    net = adapt(model, "lora", settings, paths, time, event, precision, SEED)
    risk = predict_risk(net, paths, precision)
    write_json(output / "settings.json", {**settings, "precision": precision})
    np.savez(output / "baseline.npz", time=time, event=event, risk=risk)
    torch.save(trainable_state(net), output / "adapter.pt")


def predict(model: str, output: Path, settings: dict, precision: str) -> None:
    data = external_cohort(outcomes=False)
    paths = load_inputs(model, data, EXTERNAL)
    pl.seed_everything(SEED, workers=True)
    net = AdaptedRisk(model, load_encoder(model, torch.device("cpu")), "lora", settings)
    state = torch.load(output / "adapter.pt", map_location="cpu", weights_only=True)
    parameters = {name: p for name, p in net.named_parameters() if p.requires_grad}
    if set(state) != set(parameters):
        raise ValueError("The saved adapter does not match these settings")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name])
    risk = predict_risk(net.to("cuda").eval(), paths, precision)
    baseline = np.load(output / "baseline.npz")
    survival = breslow_survival(baseline["time"], baseline["event"], baseline["risk"], risk)
    pd.DataFrame({"patient_id": data.patient_id, "risk": risk,
                  **{f"survival_{j:02d}": survival[:, j] for j in range(len(GRID))}}).to_csv(
        output / "predictions.csv", index=False)


def evaluate(model: str, output: Path, bootstrap: int) -> None:
    data = external_cohort(outcomes=True).merge(pd.read_csv(output / "predictions.csv", dtype={"patient_id": str}),
                                                on="patient_id", validate="one_to_one")
    frozen = pd.read_csv(ROOT / "outputs/rq4/external/predictions.csv", dtype={"patient_id": str})
    frozen = frozen[frozen.model == model].set_index("patient_id").risk.loc[data.patient_id].to_numpy(float)
    if len(data) != len(external_cohort(outcomes=False)):
        raise ValueError("Missing predictions")
    t, e, risk = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int), data.risk.to_numpy(float)
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(bootstrap):
        s = rng.integers(0, len(t), len(t))
        draws.append([uno_c(t[s], e[s], t[s], e[s], x[s]) for x in (risk, frozen)])
    draws = np.array(draws)
    draws = draws[np.isfinite(draws).all(axis=1)]
    point, reference = (uno_c(t, e, t, e, x) for x in (risk, frozen))
    result = {"model": model, "patients": len(t), "uno_c_36m": point,
              "ci95": np.percentile(draws[:, 0], [2.5, 97.5]).tolist(), "frozen_uno_c_36m": reference,
              "difference": point - reference,
              "difference_ci95": np.percentile(draws[:, 0] - draws[:, 1], [2.5, 97.5]).tolist(),
              "risk_sd": float(np.std(risk)),
              **calibration(t, e, risk, data[f"survival_{len(GRID) - 1:02d}"].to_numpy(float))}
    write_json(output / "results.json", result)
    print({k: v for k, v in result.items() if not isinstance(v, list)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--stage", choices=("train", "predict", "evaluate"), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--precision", choices=PRECISIONS, default="bf16-mixed")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output_root / args.model
    if args.stage == "evaluate":
        evaluate(args.model, output, args.bootstrap)
        return
    check_gpu(args.precision)
    output.mkdir(parents=True, exist_ok=True)
    (train if args.stage == "train" else predict)(args.model, output, load_settings(args.config)["lora"], args.precision)


if __name__ == "__main__":
    main()
