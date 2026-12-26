"""Two small PyTorch sequence models for windows of shape (batch, channels, time)."""

from __future__ import annotations

import torch
from torch import nn


class CNN1D(nn.Module):
    """1D convolutional network: learns local motion patterns, then pools over time."""

    def __init__(self, n_channels: int = 9, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        return self.classifier(self.features(x).squeeze(-1))


class LSTMClassifier(nn.Module):
    """Two-layer LSTM reading the window step by step; the last hidden state is classified."""

    def __init__(
        self, n_channels: int = 9, n_classes: int = 6, hidden: int = 64, dropout: float = 0.2
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_channels, hidden, num_layers=2, batch_first=True, dropout=dropout
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        out, _ = self.lstm(x.transpose(1, 2))  # LSTM wants (B, T, C)
        return self.classifier(out[:, -1])


def build_model(name: str, n_channels: int = 9, n_classes: int = 6) -> nn.Module:
    if name == "cnn":
        return CNN1D(n_channels, n_classes)
    if name == "lstm":
        return LSTMClassifier(n_channels, n_classes)
    raise ValueError(f"Unknown model '{name}'. Use 'cnn' or 'lstm'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
