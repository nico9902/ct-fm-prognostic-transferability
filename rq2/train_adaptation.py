"""RQ2: LoRA or partial fine-tuning of an encoder on the five outer folds.

    python -m rq2.train_adaptation --method lora --model colipri

Trains on the whole development set for a fixed number of epochs and evaluates the last one on the test fold.
The defaults in configs/adaptation.json are the settings of the paper; use --config for your own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from core.models import ENCODERS
from core.stats import test_ids, write_json
from core.survival import COHORT, FOLDS, ROOT, cohort, fold_metrics, locked_folds
from features.encoders import load_encoder
from rq2.adaptation import CONFIG, METHODS, AdaptedRisk, load_inputs, load_settings
from rq2.heads import EfronLoss, breslow_survival
from rq2.results import aggregate, fold_record, save_fold

OUTPUT = ROOT / "outputs/rq2/adaptation"
PRECISIONS = ("bf16-mixed", "16-mixed", "32-true")
SEED = 20261005


def precision_options(precision: str) -> dict:
    if precision == "16-mixed":
        from lightning.pytorch.plugins.precision import MixedPrecision
        return {"plugins": [MixedPrecision("16-mixed", "cuda",
                    scaler=torch.amp.GradScaler("cuda", init_scale=128.0))]}
    return {"precision": precision}


def risk_one(net: AdaptedRisk, path: Path, device: torch.device) -> torch.Tensor:
    """One cached CT; autocast selects BF16/FP16 according to the trainer."""
    volume = np.load(path, allow_pickle=False, mmap_mode="r")
    image = torch.from_numpy(np.asarray(volume, dtype=np.float16).copy())
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
    image = image.to(device=device, dtype=dtype)[None, None]
    return net(image)[0].float()


def risk_all(net: AdaptedRisk, paths: list[Path], device: torch.device) -> np.ndarray:
    with torch.no_grad():
        return np.asarray([float(risk_one(net, path, device)) for path in paths], dtype=np.float32)


def cox_loss(time_: np.ndarray, event: np.ndarray, risk: np.ndarray | torch.Tensor,
             device: torch.device) -> torch.Tensor:
    score = torch.as_tensor(risk, device=device, dtype=torch.float32)
    with torch.autocast(device_type="cuda", enabled=False):
        return EfronLoss(time_, event)(score)


class CoxTraining(pl.LightningModule):
    """One update per epoch with the exact full-risk-set Cox gradient.

    A first pass computes the risk of every patient without gradients; the derivative of the Cox loss with
    respect to each risk then weights a second pass, one patient at a time, so one CT graph is held in memory.
    """

    def __init__(self, net: AdaptedRisk, settings: dict, paths: list[Path], time: np.ndarray, event: np.ndarray):
        super().__init__()
        self.net, self.settings = net, settings
        self.train_paths, self.train_time, self.train_event = paths, time, event
        self.automatic_optimization = False

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)

    def configure_optimizers(self):
        return torch.optim.AdamW((p for p in self.parameters() if p.requires_grad),
                                 lr=self.settings["learning_rate"], weight_decay=self.settings["weight_decay"])

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    def training_step(self, _batch, _batch_idx):
        # Eval mode makes both risk passes deterministic while retaining gradients.
        self.net.eval()
        detached = risk_all(self.net, self.train_paths, self.device)
        risk = torch.tensor(detached, device=self.device, dtype=torch.float32,
                            requires_grad=True)
        loss = cox_loss(self.train_time, self.train_event, risk, self.device)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training Cox loss")
        derivative = torch.autograd.grad(loss, risk)[0].detach()
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        for i, path in enumerate(self.train_paths):
            self.manual_backward(risk_one(self.net, path, self.device) * derivative[i])
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        previous_scale = scaler.get_scale() if scaler is not None else None
        optimizer.step()
        if scaler is not None and scaler.get_scale() < previous_scale:
            raise FloatingPointError("FP16 gradient overflow skipped an update; use FP32 in a new output root")
        print(f"epoch={self.current_epoch + 1}/{self.trainer.max_epochs} "
              f"train_loss={float(loss.detach()):.6f}", flush=True)
        return loss.detach()


def check_gpu(precision: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16; use --precision 16-mixed")


def adapt(model: str, method: str, settings: dict, paths: list[Path], time: np.ndarray, event: np.ndarray,
          precision: str, seed: int) -> AdaptedRisk:
    """Train an adapted encoder on the given patients and return it on the GPU."""
    pl.seed_everything(seed, workers=True)
    net = AdaptedRisk(model, load_encoder(model, torch.device("cpu")), method, settings)
    trainer = pl.Trainer(accelerator="gpu", devices=1, **precision_options(precision), max_epochs=settings["epochs"],
                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False)
    trainer.fit(CoxTraining(net, settings, paths, time, event))
    return net.to("cuda").eval()


def predict_risk(net: AdaptedRisk, paths: list[Path], precision: str) -> np.ndarray:
    dtype = torch.bfloat16 if precision == "bf16-mixed" else torch.float16
    with torch.autocast("cuda", dtype=dtype, enabled=precision != "32-true"):
        risk = risk_all(net, paths, torch.device("cuda"))
    if not np.isfinite(risk).all():
        raise ValueError("Nonfinite risks")
    return risk


def trainable_state(net: AdaptedRisk) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu() for name, p in net.named_parameters() if p.requires_grad}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--precision", choices=PRECISIONS, default="bf16-mixed")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    check_gpu(args.precision)
    settings = load_settings(args.config)[args.method]
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    paths = load_inputs(args.model, data)
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    output = args.output_root / args.method / args.model
    write_json(output / "settings.json", {**settings, "precision": args.precision})
    for fold in args.folds:
        if (output / "folds" / f"fold_{fold}.json").exists():
            continue
        test = data.patient_id.isin(test_ids(folds, fold)).to_numpy()
        train_paths, test_paths = ([paths[i] for i in np.flatnonzero(mask)] for mask in (~test, test))
        net = adapt(args.model, args.method, settings, train_paths, time[~test], event[~test], args.precision, SEED + fold)
        train_risk, risk = (predict_risk(net, p, args.precision) for p in (train_paths, test_paths))
        survival = breslow_survival(time[~test], event[~test], train_risk, risk)
        metrics = fold_metrics(time[~test], event[~test], time[test], event[test], risk, survival)
        (output / "checkpoints").mkdir(exist_ok=True)
        torch.save(trainable_state(net), output / "checkpoints" / f"fold_{fold}.pt")
        save_fold(output, fold_record({"model": args.model, "method": args.method, "fold": fold}, data.loc[test],
                                      risk, survival, metrics))
        print(f"{args.method}/{args.model} fold={fold} Uno C={metrics['uno_c_36m']:.3f}", flush=True)
        del net
        torch.cuda.empty_cache()
    aggregate(output)


if __name__ == "__main__":
    main()
