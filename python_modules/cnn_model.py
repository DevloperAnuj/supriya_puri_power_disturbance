"""
cnn_model.py
------------
1D-CNN for raw-waveform power quality classification.

Research Objective 4 - deep learning approach.

Architecture (input shape: [batch, 1, 2000]):
  Block 1:  Conv1d(1,  32, k=16, s=2)  -> BN -> ReLU -> MaxPool(4)
  Block 2:  Conv1d(32, 64, k=8,  s=1)  -> BN -> ReLU -> MaxPool(4)
  Block 3:  Conv1d(64,128, k=4,  s=1)  -> BN -> ReLU -> AdaptiveAvgPool(16)
  Flatten  -> FC(128*16, 256) -> Dropout(0.4) -> FC(256, 4)

The model learns its own spectral and temporal features from the raw
voltage waveform without any hand-crafted FFT / RMS / THD features,
satisfying Objective 4 which requires an end-to-end deep learning
pipeline distinct from the RF feature-engineering pipeline.
"""

from __future__ import annotations

import torch
import torch.nn as nn


CLASSES = [
    "Normal",
    "Voltage Sag",
    "Voltage Swell",
    "Harmonic Distortion",
    "Transient",
    "Voltage Flicker",
]
N_CLASSES = len(CLASSES)
WAVEFORM_LEN = 2000   # 10 kHz x 0.2 s


class PQConvNet(nn.Module):
    """Lightweight 1-D CNN for 4-class power quality disturbance detection."""

    def __init__(self, n_classes: int = N_CLASSES, dropout: float = 0.4):
        super().__init__()

        self.features = nn.Sequential(
            # --- block 1 ---
            nn.Conv1d(1, 32, kernel_size=16, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),

            # --- block 2 ---
            nn.Conv1d(32, 64, kernel_size=8, stride=1, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),

            # --- block 3 ---
            nn.Conv1d(64, 128, kernel_size=4, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(output_size=16),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, 1, waveform_len)  — raw voltage samples, normalised to [-1, 1]
        returns logits : (batch, n_classes)
        """
        return self.classifier(self.features(x))

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities."""
        self.eval()
        with torch.no_grad():
            return torch.softmax(self(x), dim=1)
