"""Configuration helpers for the peptide retention time project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class Config:
    """Configuration for data, model, and training settings."""

    data_path: Path = Path("data/peptides.csv")
    sequence_column: str = "sequence"
    rt_column: str = "retention_time"
    random_seed: int = 42
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)

    batch_size: int = 64
    epochs: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.2
    patience: int = 20
    
    checkpoint_dir: Path = Path("checkpoints")
    best_model_name: str = "best_model.pt"
    plot_dir: Path = Path("plots")

    def best_model_path(self) -> Path:
        """Return the path for the best model checkpoint."""
        return self.checkpoint_dir / self.best_model_name

