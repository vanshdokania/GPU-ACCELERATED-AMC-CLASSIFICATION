from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from torch import nn
from tqdm import tqdm

from amc.data import build_dataset_bundle, load_radioml_2016_pickle, load_radioml_2018_h5, make_dataloaders
from amc.model import BasicAMCCNN
from amc.spectrogram import build_spectrograms


@dataclass
class TrainConfig:
    dataset_format: str
    dataset_path: str
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.2
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model_out: str = "models/checkpoints/week1_baseline.pt"
    metrics_out: str = "outputs/metrics/week1_metrics.json"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_raw_data(fmt: str, path: Path):
    if fmt == "radioml2016":
        return load_radioml_2016_pickle(path)
    if fmt == "radioml2018":
        return load_radioml_2018_h5(path)
    raise ValueError(f"Unsupported dataset format: {fmt}")


def train(config: TrainConfig) -> Dict[str, object]:
    set_seed(config.seed)
    x, y, class_names = _load_raw_data(config.dataset_format, Path(config.dataset_path))
    bundle = build_dataset_bundle(x, y, class_names, val_size=config.val_split, seed=config.seed)

    x_train_spec = build_spectrograms(bundle.x_train)
    x_val_spec = build_spectrograms(bundle.x_val)
    train_loader, val_loader = make_dataloaders(
        x_train_spec=x_train_spec,
        y_train=bundle.y_train,
        x_val_spec=x_val_spec,
        y_val=bundle.y_val,
        batch_size=config.batch_size,
    )

    model = BasicAMCCNN(len(bundle.class_names)).to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_losses = []
        train_preds = []
        train_targets = []

        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs} [train]"):
            xb = xb.to(config.device, non_blocking=True)
            yb = yb.to(config.device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_preds.extend(torch.argmax(logits, dim=1).detach().cpu().numpy().tolist())
            train_targets.extend(yb.detach().cpu().numpy().tolist())

        train_acc = accuracy_score(train_targets, train_preds)
        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, desc=f"Epoch {epoch}/{config.epochs} [val]"):
                xb = xb.to(config.device, non_blocking=True)
                yb = yb.to(config.device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_losses.append(loss.item())
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                val_targets.extend(yb.cpu().numpy().tolist())

        val_acc = accuracy_score(val_targets, val_preds)
        val_loss = float(np.mean(val_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = Path(config.model_out)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": bundle.class_names,
                    "config": asdict(config),
                },
                model_path,
            )

    report = classification_report(
        val_targets,
        val_preds,
        target_names=bundle.class_names,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "config": asdict(config),
        "best_val_acc": best_val_acc,
        "history": history,
        "classification_report": report,
    }
    metrics_path = Path(config.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

