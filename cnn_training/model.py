"""Fully convolutional focal-field predictor used by the working notebook."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from common.optics import ifft2c


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        output = self.bn2(self.conv2(output))
        return F.relu(output + inputs, inplace=True)


class HologramCNN(nn.Module):
    """Map `[A_input, phi_input]` to focal `[A_output, phi_output]`."""

    def __init__(self):
        super().__init__()
        channels = 16
        self.conv1 = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True))
        self.res1 = ResidualBlock(channels)
        self.res2 = ResidualBlock(channels)
        self.res3 = ResidualBlock(channels)
        self.out_conv = nn.Conv2d(channels, 2, 3, padding=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.conv1(inputs)
        output = self.conv2(output)
        output = self.conv3(output)
        output = self.res1(output)
        output = self.res2(output)
        output = self.res3(output)
        return self.out_conv(output)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_model(checkpoint_path: str | Path, device: torch.device) -> HologramCNN:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    model = HologramCNN().to(device, dtype=torch.float32)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_hologram(
    model: HologramCNN,
    amplitude_input: np.ndarray,
    phase_input: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    inputs = np.stack((amplitude_input, phase_input), axis=0).astype(np.float32)
    tensor = torch.from_numpy(inputs).unsqueeze(0).to(device)
    _synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        prediction = model(tensor)
    _synchronize(device)
    forward_ms = (time.perf_counter() - start) * 1e3

    start = time.perf_counter()
    prediction_np = prediction[0].cpu().numpy()
    amplitude = prediction_np[0].astype(np.float32)
    phase = prediction_np[1].astype(np.float32)
    focal_field = amplitude.astype(np.float64) * np.exp(1j * phase.astype(np.float64))
    slm_phase = (np.angle(ifft2c(focal_field)) % (2.0 * np.pi)).astype(np.float32)
    postprocess_ms = (time.perf_counter() - start) * 1e3
    return {
        "amplitude": amplitude,
        "phase": phase,
        "slm_phase": slm_phase,
        "forward_time_ms": forward_ms,
        "postprocess_time_ms": postprocess_ms,
    }

