"""Feature engineering utilities for peptide sequences."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np


AMINO_ACIDS: Tuple[str, ...] = (
    "A",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "V",
    "W",
    "Y",
)

AA_TO_INDEX: Dict[str, int] = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}

# Kyte-Doolittle hydrophobicity values (approximate).
HYDROPHOBICITY: Dict[str, float] = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

# Simple charge mapping at neutral pH (approximate).
CHARGE: Dict[str, float] = {
    "A": 0.0,
    "C": 0.0,
    "D": -1.0,
    "E": -1.0,
    "F": 0.0,
    "G": 0.0,
    "H": 0.1,
    "I": 0.0,
    "K": 1.0,
    "L": 0.0,
    "M": 0.0,
    "N": 0.0,
    "P": 0.0,
    "Q": 0.0,
    "R": 1.0,
    "S": 0.0,
    "T": 0.0,
    "V": 0.0,
    "W": 0.0,
    "Y": 0.0,
}


def _one_hot_encode(sequence: str, max_len: int) -> np.ndarray:
    """One-hot encode a sequence into a (max_len, 20) array."""

    encoding = np.zeros((max_len, len(AMINO_ACIDS)), dtype=np.float32)
    for idx, aa in enumerate(sequence[:max_len]):
        aa_index = AA_TO_INDEX.get(aa)
        if aa_index is not None:
            encoding[idx, aa_index] = 1.0
    return encoding


def _physicochemical_features(sequence: str) -> np.ndarray:
    """Compute physicochemical summary features for a sequence."""

    if not sequence:
        return np.zeros(6, dtype=np.float32)

    hydro = np.array([HYDROPHOBICITY.get(aa, 0.0) for aa in sequence], dtype=np.float32)
    charge = np.array([CHARGE.get(aa, 0.0) for aa in sequence], dtype=np.float32)

    length = float(len(sequence))
    features = np.array(
        [
            length,
            hydro.mean(),
            hydro.sum(),
            charge.mean(),
            charge.sum(),
            np.abs(charge).sum(),
        ],
        dtype=np.float32,
    )
    return features


def encode_sequences(
    sequences: Iterable[str],
    max_len: int | None = None,
) -> Tuple[np.ndarray, int]:
    """Encode sequences into a feature matrix combining one-hot and physicochemical features."""

    sequences = [seq.strip().upper() for seq in sequences]
    if max_len is None:
        max_len = max(len(seq) for seq in sequences) if sequences else 0

    features: List[np.ndarray] = []
    for seq in sequences:
        one_hot = _one_hot_encode(seq, max_len).reshape(-1)
        phys = _physicochemical_features(seq)
        features.append(np.concatenate([one_hot, phys], axis=0))

    return np.vstack(features).astype(np.float32), max_len

