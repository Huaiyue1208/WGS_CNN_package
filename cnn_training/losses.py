"""Focal-plane amplitude and phase loss definitions."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def build_tweezer_mask(amplitude_input: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilate every nonzero tweezer-input pixel by the requested radius."""
    spot_pixels = (amplitude_input > 1e-8).to(amplitude_input.dtype)
    return F.max_pool2d(
        spot_pixels, kernel_size=2 * radius + 1, stride=1, padding=radius
    )


def focal_plane_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    amplitude_input: torch.Tensor,
    *,
    definition: str,
    mask_radius: int,
    phase_mask_radius: int,
    amplitude_weight: float,
    global_amplitude_weight: float,
    unwrapped_phase_weight: float,
    local_wrapped_phase_weight: float,
    global_wrapped_phase_weight: float,
) -> dict[str, torch.Tensor]:
    """Calculate a local or global focal-plane training objective.

    The local definition is

        L = amplitude_weight * (A_local + global_amplitude_weight * A_global)
            + local_wrapped_phase_weight * phi_wrapped_local
            + global_wrapped_phase_weight * phi_wrapped_global
            + unwrapped_phase_weight * phi_unwrapped_local

    All coefficients and mask radii are supplied by ``config.yaml``. The
    global definition evaluates phase errors over the complete focal plane.
    """
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 2:
        raise ValueError("Prediction and target must share shape (B,2,H,W)")
    if amplitude_input.shape != prediction[:, 0:1].shape:
        raise ValueError("Amplitude input must have shape (B,1,H,W)")
    if definition not in {"local", "global"}:
        raise ValueError("Loss definition must be 'local' or 'global'")

    amplitude_error = torch.abs(prediction[:, 0:1] - target[:, 0:1])
    amplitude_mask = build_tweezer_mask(amplitude_input, mask_radius)
    amplitude_pixels = amplitude_mask.sum().clamp_min(1.0)
    local_amplitude = (amplitude_error * amplitude_mask).sum() / amplitude_pixels
    global_amplitude = amplitude_error.mean()
    amplitude_loss = local_amplitude + global_amplitude_weight * global_amplitude

    phase_difference = prediction[:, 1:2] - target[:, 1:2]
    wrapped_phase_difference = (
        torch.remainder(phase_difference + torch.pi, 2.0 * torch.pi) - torch.pi
    )
    phase_mask = build_tweezer_mask(amplitude_input, phase_mask_radius)
    phase_pixels = phase_mask.sum().clamp_min(1.0)
    local_wrapped_phase = (
        wrapped_phase_difference.square() * phase_mask
    ).sum() / phase_pixels
    local_unwrapped_phase = (
        phase_difference.square() * phase_mask
    ).sum() / phase_pixels
    global_wrapped_phase = wrapped_phase_difference.square().mean()
    global_unwrapped_phase = phase_difference.square().mean()

    if definition == "local":
        phase_loss = (
            local_wrapped_phase_weight * local_wrapped_phase
            + global_wrapped_phase_weight * global_wrapped_phase
            + unwrapped_phase_weight * local_unwrapped_phase
        )
        circular_phase_mae = (
            wrapped_phase_difference.abs() * phase_mask
        ).sum() / phase_pixels
    else:
        phase_loss = global_wrapped_phase + unwrapped_phase_weight * global_unwrapped_phase
        circular_phase_mae = wrapped_phase_difference.abs().mean()

    return {
        "total_loss": amplitude_weight * amplitude_loss + phase_loss,
        "A_loss": amplitude_loss,
        "A_local_loss": local_amplitude,
        "A_global_loss": global_amplitude,
        "phi_loss": phase_loss,
        "phi_wrapped_loss_masked": local_wrapped_phase,
        "phi_wrapped_loss_global": global_wrapped_phase,
        "amplitude_mae": amplitude_error.mean(),
        "circular_phase_mae": circular_phase_mae,
    }
