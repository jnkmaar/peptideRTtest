"""Data loading and dataset utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from peptide_rt.features import encode_sequences
from peptide_rt.utils import split_indices


@dataclass
class PeptideDataset(Dataset):
    """Torch dataset for peptide feature vectors and retention times."""

    features: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


def load_csv(
    path: Path,
    sequence_column: str,
    rt_column: str,
) -> Tuple[List[str], List[float]]:
    """Load sequences and retention times from a CSV file."""

    sequences: List[str] = []
    retention_times: List[float] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        if sequence_column not in fieldnames or rt_column not in fieldnames:
            raise ValueError(
                f"CSV must contain columns '{sequence_column}' and '{rt_column}'."
            )
        for row in reader:
            sequence = row[sequence_column].strip()
            if not sequence:
                continue
            try:
                rt_value = float(row[rt_column])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid retention time value: {row[rt_column]}"
                ) from exc
            sequences.append(sequence)
            retention_times.append(rt_value)

    if not sequences:
        raise ValueError("No sequences loaded from CSV.")

    return sequences, retention_times


def build_feature_matrix(
    sequences: Sequence[str],
    retention_times: Sequence[float],
    max_len: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Encode sequences into feature matrix and targets."""

    features, max_len = encode_sequences(sequences, max_len=max_len)
    targets = np.asarray(retention_times, dtype=np.float32)
    return features, targets, max_len


def build_dataloaders(
    sequences: Sequence[str],
    retention_times: Sequence[float],
    split_ratios: Tuple[float, float, float],
    seed: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Create train/val/test dataloaders with shared feature encoding."""

    indices = split_indices(len(sequences), split_ratios, seed)
    train_idx, val_idx, test_idx = indices

    train_seqs = [sequences[i] for i in train_idx]
    val_seqs = [sequences[i] for i in val_idx]
    test_seqs = [sequences[i] for i in test_idx]
    train_rts = [retention_times[i] for i in train_idx]
    val_rts = [retention_times[i] for i in val_idx]
    test_rts = [retention_times[i] for i in test_idx]

    train_features, train_targets, max_len = build_feature_matrix(train_seqs, train_rts)
    val_features, val_targets, _ = build_feature_matrix(val_seqs, val_rts, max_len=max_len)
    test_features, test_targets, _ = build_feature_matrix(test_seqs, test_rts, max_len=max_len)

    train_dataset = PeptideDataset(
        torch.from_numpy(train_features), torch.from_numpy(train_targets)
    )
    val_dataset = PeptideDataset(
        torch.from_numpy(val_features), torch.from_numpy(val_targets)
    )
    test_dataset = PeptideDataset(
        torch.from_numpy(test_features), torch.from_numpy(test_targets)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, max_len
