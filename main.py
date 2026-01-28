"""Entry point for peptide retention time prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from peptide_rt.config import Config
from peptide_rt.data import build_dataloaders, load_csv
from peptide_rt.evaluate import compute_metrics, plot_predictions, predict
from peptide_rt.models import MLPRegressor
from peptide_rt.train import train_model
from peptide_rt.utils import get_device, load_checkpoint, save_json, set_seed


def parse_hidden_sizes(value: str) -> List[int]:
    """Parse comma-separated hidden sizes."""

    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def load_config(path: Path) -> Dict[str, Any]:
    """Load configuration overrides from a JSON file."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_config(args: argparse.Namespace) -> Config:
    """Build a Config object from CLI arguments."""

    config = Config()
    if args.config:
        overrides = load_config(Path(args.config))
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)

    if args.data_path:
        config.data_path = Path(args.data_path)
    if args.sequence_column:
        config.sequence_column = args.sequence_column
    if args.rt_column:
        config.rt_column = args.rt_column
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.epochs:
        config.epochs = args.epochs
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.hidden_sizes:
        config.hidden_sizes = parse_hidden_sizes(args.hidden_sizes)
    if args.dropout is not None:
        config.dropout = args.dropout
    if args.patience:
        config.patience = args.patience
    if args.seed:
        config.random_seed = args.seed

    return config


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(description="Peptide RT prediction with PyTorch")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config")
    parser.add_argument("--data-path", type=str, default=None, help="CSV file path")
    parser.add_argument(
        "--sequence-column", type=str, default=None, help="Sequence column name"
    )
    parser.add_argument("--rt-column", type=str, default=None, help="RT column name")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument(
        "--hidden-sizes",
        type=str,
        default=None,
        help="Comma-separated hidden sizes, e.g. 256,128,64",
    )
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main() -> None:
    """Run the training and evaluation pipeline."""

    args = build_arg_parser().parse_args()
    config = build_config(args)

    set_seed(config.random_seed)
    device = get_device()

    sequences, retention_times = load_csv(
        config.data_path, config.sequence_column, config.rt_column
    )
    train_loader, val_loader, test_loader, _ = build_dataloaders(
        sequences,
        retention_times,
        config.split_ratios,
        config.random_seed,
        config.batch_size,
    )

    input_size = train_loader.dataset.features.shape[1]
    model = MLPRegressor(input_size, config.hidden_sizes, config.dropout).to(device)

    history = train_model(
        model,
        train_loader,
        val_loader,
        device,
        config.epochs,
        config.learning_rate,
        config.weight_decay,
        config.patience,
        config.best_model_path(),
    )

    checkpoint = load_checkpoint(config.best_model_path(), map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    preds, targets = predict(model, test_loader, device)
    metrics = compute_metrics(preds, targets)

    print(f"Test MSE: {metrics['mse']:.4f}")
    print(f"Test Pearson: {metrics['pearson']:.4f}")

    plot_path = config.plot_dir / "pred_vs_true.png"
    plot_predictions(preds, targets, plot_path)
    save_json(config.plot_dir / "metrics.json", metrics)

    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()

