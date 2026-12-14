"""PyTorch challenger architecture for cancellation-risk classification."""

from __future__ import annotations

import torch
from torch import nn


class CancelMLP(nn.Module):
    """Two hidden layers (64, 32) with BatchNorm before ReLU and one logit."""

    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        nn.init.kaiming_normal_(self.output.weight, nonlinearity="linear")
        nn.init.zeros_(self.output.bias)
        nn.init.ones_(self.bn1.weight)
        nn.init.zeros_(self.bn1.bias)
        nn.init.ones_(self.bn2.weight)
        nn.init.zeros_(self.bn2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.output(x).squeeze(-1)


def parameter_count_formula(input_features: int) -> int:
    """Count Linear weights/biases and trainable BatchNorm scale/shift."""
    linear_parameters = (
        input_features * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )
    batch_norm_parameters = 2 * 64 + 2 * 32
    return linear_parameters + batch_norm_parameters
