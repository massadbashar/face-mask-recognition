"""The original four-block CNN and its checkpoint format."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = self._block(3, 16)
        self.layer2 = self._block(16, 32)
        self.layer3 = self._block(32, 64)
        self.layer4 = self._block(64, 128)
        self.fc = nn.Linear(128 * 14 * 14, 2)
        self.dropout = nn.Dropout(p=0.5)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    @staticmethod
    def _block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, images):
        features = self.layer1(images)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        return self.logsoftmax(self.fc(self.dropout(features.flatten(1))))


def load_model(checkpoint: Path, device: torch.device) -> CNN:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Run model_training.py or supply --checkpoint.")
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Expected a CNN state dict in {checkpoint}.")
    model = CNN()
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint {checkpoint} is incompatible with the original CNN: {error}") from error
    return model.to(device).eval()
