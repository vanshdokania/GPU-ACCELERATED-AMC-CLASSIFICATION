from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amc.train import TrainConfig, train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Week 1 AMC baseline CNN")
    p.add_argument("--dataset-format", choices=["radioml2016", "radioml2018"], required=True)
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--model-out", type=str, default="models/checkpoints/week1_baseline.pt")
    p.add_argument("--metrics-out", type=str, default="outputs/metrics/week1_metrics.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        dataset_format=args.dataset_format,
        dataset_path=args.dataset_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        seed=args.seed,
        device=args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"),
        model_out=args.model_out,
        metrics_out=args.metrics_out,
    )
    result = train(config)
    print(f"Best validation accuracy: {result['best_val_acc']:.4f}")
    print(f"Metrics written to: {config.metrics_out}")


if __name__ == "__main__":
    main()

