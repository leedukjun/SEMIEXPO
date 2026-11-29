"""PyTorch neural architectures for sub-fab monitoring, pump/cooling safety, and water quality."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VibrationAutoencoder(nn.Module):
    """Compact 1D convolutional autoencoder for unsupervised vibration FFT anomaly detection."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 4, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(4, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.ConvTranspose1d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class FabDenoisingAutoencoder(nn.Module):
    """Tabular denoising autoencoder for high-dimensional fab telemetry (UCI SECOM)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 32),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class FabYieldClassifier(nn.Module):
    """Regularized MLP classifier for imbalanced wafer yield excursion triage."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 24),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PumpCoolingNet(nn.Module):
    """Multi-sensor 1D-CNN diagnosing cooler degradation & pump leakage on real ZeMA cycles."""

    def __init__(self, in_channels: int = 8, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.GELU(),
        )
        self.head = nn.Linear(24, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=-1))


class ConservativeQNetwork(nn.Module):
    """State-action value network Q(s, a) for offline CQL pump power modulation."""

    def __init__(self, state_dim: int = 4, action_dim: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1)).squeeze(-1)


class IdleQuantileLSTM(nn.Module):
    """Sequence-to-scalar LSTM predicting lower-quantile low-load duration on real factory logs."""

    def __init__(self, input_dim: int = 7, hidden_dim: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)
        return self.head(out[:, -1, :]).squeeze(-1)


class WaterPhaseNet(nn.Module):
    """Compact causal 1D-CNN classifying multi-sensor industrial water purity into 3 reclaim tiers."""

    def __init__(self, in_channels: int = 12, num_classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=2, padding=0),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Conv1d(24, 16, kernel_size=2, padding=0),
            nn.BatchNorm1d(16),
            nn.GELU(),
        )
        self.skip = nn.Linear(in_channels, 16)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        temporal = self.conv(window)[:, :, -1]
        current_day = F.gelu(self.skip(window[:, :, -1]))
        return self.classifier(torch.cat([temporal, current_day], dim=-1))
