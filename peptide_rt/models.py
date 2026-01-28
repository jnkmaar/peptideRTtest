"""Model definitions for peptide retention time prediction."""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import nn


class MLPRegressor(nn.Module):
    """Configurable MLP regressor for retention time prediction."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Iterable[int],
        dropout: float,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        last_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(last_size, hidden_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            last_size = hidden_size
        layers.append(nn.Linear(last_size, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.model(inputs)
        return outputs.squeeze(-1)

