"""RQ2: multilayer perceptron on the global vector and survival query adapter on the tokens.

    python -m rq2.train_heads --stage inner --method mlp --model colipri     # three inner folds per outer fold
    python -m rq2.select_heads                                               # epochs with the best inner Uno C
    python -m rq2.train_heads --stage final --method mlp --model colipri     # refit on the development set and test

The inner stage never touches the outer test patients. The Cox loss uses the full risk set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from core.models import ENCODERS, TUMOUR_NETWORKS
from core.stats import test_ids, write_json
from core.survival import (
    COHORT, FOLDS, ROOT, cohort, fold_metrics, inner_assignments, load_features, locked_folds,
)
from rq2.heads import CoxMLP, EfronLoss, SurvivalQueryAdapter, breslow_survival, load_tokens, normalize_tokens
from rq2.results import aggregate, fold_record, save_fold

OUTPUT = ROOT / "outputs/rq2/heads"
METHODS = ("mlp", "sqa")
EPOCHS = {"mlp": 100, "sqa": 40}
HIDDEN, DROPOUT, LEARNING_RATE, WEIGHT_DECAY = 32, 0.1, 3e-4, 1e-4
SEED = 20261005


def predict_neural(net: torch.nn.Module, x: np.ndarray, device: torch.device,
                   method: str) -> np.ndarray:
    net.eval()
    batch = 16 if method == "sqa" else len(x)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return np.concatenate([
            net(torch.as_tensor(x[start:start + batch], device=device,
                                dtype=torch.float32)).float().cpu().numpy()
            for start in range(0, len(x), batch)
        ]).astype(np.float32)


class HeadFold(pl.LightningModule):
    def __init__(self, net: torch.nn.Module, method: str,
                 x_train: np.ndarray, t_train: np.ndarray, e_train: np.ndarray,
                 x_val: np.ndarray, t_val: np.ndarray, e_val: np.ndarray,
                 x_test: np.ndarray, t_test: np.ndarray, e_test: np.ndarray):
        super().__init__()
        self.net, self.method = net, method
        self.x_train, self.t_train, self.e_train = x_train, t_train, e_train
        self.x_val, self.t_val, self.e_val = x_val, t_val, e_val
        self.x_test, self.t_test, self.e_test = x_test, t_test, e_test
        self.objective = EfronLoss(t_train, e_train)
        self.test_risk: np.ndarray | None = None
        self.test_survival: np.ndarray | None = None
        self.test_metrics: dict[str, float] = {}
        self.validation_history: list[dict[str, float]] = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.net.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.zeros(1, 1)), batch_size=1)

    def val_dataloader(self):
        return self.train_dataloader()

    def test_dataloader(self):
        return self.train_dataloader()

    def training_step(self, _batch, _batch_idx):
        x = torch.as_tensor(self.x_train, device=self.device, dtype=torch.float32)
        batch = 16 if self.method == "sqa" else len(x)
        risk = torch.cat([self.net(x[start:start + batch]).float()
                          for start in range(0, len(x), batch)])
        with torch.autocast("cuda", enabled=False):
            loss = self.objective(risk.float())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training Cox loss")
        return loss

    def validation_step(self, _batch, _batch_idx):
        train_risk = predict_neural(self.net, self.x_train, self.device, self.method)
        val_risk = predict_neural(self.net, self.x_val, self.device, self.method)
        val_survival = breslow_survival(self.t_train, self.e_train,
                                        train_risk, val_risk)
        val_metric = fold_metrics(self.t_train, self.e_train,
                                  self.t_val, self.e_val, val_risk, val_survival)
        score = float(val_metric["uno_c_36m"])
        self.validation_history.append({"epoch": self.current_epoch + 1, "val_uno_c_36m": score})

    def test_step(self, _batch, _batch_idx):
        train_risk = predict_neural(self.net, self.x_train, self.device, self.method)
        test_risk = predict_neural(self.net, self.x_test, self.device, self.method)
        test_survival = breslow_survival(self.t_train, self.e_train,
                                         train_risk, test_risk)
        self.test_metrics = fold_metrics(self.t_train, self.e_train,
                                         self.t_test, self.e_test,
                                         test_risk, test_survival)
        self.test_risk, self.test_survival = test_risk, test_survival


def split_fold(data: pd.DataFrame, folds: pd.DataFrame, inner: pd.DataFrame, fold: int, inner_fold: int | None):
    test = data.patient_id.isin(test_ids(folds, fold)).to_numpy()
    validation = np.zeros(len(data), dtype=bool)
    if inner_fold is not None:
        chosen = inner.loc[(inner.repetition == 0) & (inner.fold == fold) & (inner.inner_fold == inner_fold), "patient_id"]
        validation = data.patient_id.isin(chosen).to_numpy()
    return ~(test | validation), validation, test


def train_fold(method: str, features: np.ndarray, grid, data: pd.DataFrame, masks, fold: int, epochs: int) -> HeadFold:
    train, validation, test = masks
    time, event = data.os_time_days.to_numpy(float), data.os_event.to_numpy(int)
    pl.seed_everything(SEED + fold, workers=True)
    if method == "mlp":
        scaler = StandardScaler().fit(features[train])
        x = [scaler.transform(features[m]).astype(np.float32) if m.any()
             else np.zeros((0, features.shape[1]), np.float32) for m in masks]
        net = CoxMLP(features.shape[1], HIDDEN, DROPOUT)
    else:
        x_train, x_test = normalize_tokens(features[train], features[test])
        x_validation = normalize_tokens(features[train], features[validation])[1] if validation.any() else x_test[:0]
        x = [x_train, x_validation, x_test]
        net = SurvivalQueryAdapter(features.shape[-1], DROPOUT, grid)
    module = HeadFold(net, method, *(part for values, m in zip(x, masks) for part in (values, time[m], event[m])))
    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", max_epochs=epochs, logger=False,
                         limit_val_batches=1.0 if validation.any() else 0, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(module)
    if not validation.any():
        trainer.test(module, ckpt_path=None, verbose=False)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("inner", "final"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model", choices=ENCODERS + TUMOUR_NETWORKS, required=True)
    parser.add_argument("--epochs", type=int, help="override the maximum number of epochs (test runs)")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.method == "sqa" and args.model in TUMOUR_NETWORKS:
        parser.error("the survival query adapter needs a token grid")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A GPU with BF16 support is required")
    data = cohort(COHORT)
    folds = locked_folds(data, FOLDS)
    inner = inner_assignments(data, folds)
    features, grid = load_tokens(args.model, data) if args.method == "sqa" else (load_features(args.model, data), None)
    if args.stage == "inner":
        for inner_fold in range(3):
            for fold in range(5):
                path = args.output_root / "inner" / args.method / args.model / f"fold_{fold}_inner_{inner_fold}.json"
                if path.exists():
                    continue
                masks = split_fold(data, folds, inner, fold, inner_fold)
                module = train_fold(args.method, features, grid, data, masks, fold, args.epochs or EPOCHS[args.method])
                history = [{**h, "val_uno_c_36m": h["val_uno_c_36m"] if np.isfinite(h["val_uno_c_36m"]) else None}
                           for h in module.validation_history]
                write_json(path, {"validation_history": history})
                print(f"{args.method}/{args.model} fold={fold} inner={inner_fold} done", flush=True)
        return
    selected = json.loads((args.output_root / "selected_epochs.json").read_text())[args.method][args.model]
    output = args.output_root / "final" / args.method / args.model
    for fold in range(5):
        if (output / "folds" / f"fold_{fold}.json").exists():
            continue
        epochs = selected[str(fold)]["epochs"]
        masks = split_fold(data, folds, inner, fold, None)
        module = train_fold(args.method, features, grid, data, masks, fold, epochs)
        save_fold(output, fold_record({"model": args.model, "method": args.method, "fold": fold, "epochs": epochs},
                                      data.loc[masks[2]], module.test_risk, module.test_survival, module.test_metrics))
        print(f"{args.method}/{args.model} fold={fold} Uno C={module.test_metrics['uno_c_36m']:.3f}", flush=True)
    aggregate(output)


if __name__ == "__main__":
    main()
