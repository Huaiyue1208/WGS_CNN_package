"""Core WGS solvers used by dataset generation and endpoint inference."""

from __future__ import annotations

import numpy as np
import torch

from common.optics import (
    EPS,
    bilinear_sample,
    gaussian_intensity,
    ifft2c,
    propagate_slm_phase,
    sample_wrapped_phase,
)


def fft2c_torch(field: torch.Tensor) -> torch.Tensor:
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(field, dim=dims), dim=dims), dim=dims
    )


def ifft2c_torch(field: torch.Tensor) -> torch.Tensor:
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(field, dim=dims), dim=dims), dim=dims
    )


def _local_peak_intensities(
    intensity: torch.Tensor,
    centers_xy: torch.Tensor,
    radius: int = 3,
) -> torch.Tensor:
    """Match the notebook's maximum intensity inside each 7x7 spot window."""
    batch_values = []
    height, width = intensity.shape[-2:]
    for batch_index in range(intensity.shape[0]):
        values = []
        for x, y in centers_xy[batch_index]:
            cx, cy = int(x.item()), int(y.item())
            values.append(
                intensity[
                    batch_index,
                    max(0, cy - radius) : min(height, cy + radius + 1),
                    max(0, cx - radius) : min(width, cx + radius + 1),
                ].max()
            )
        batch_values.append(torch.stack(values))
    return torch.stack(batch_values)


@torch.no_grad()
def wgs_expanded_batch(
    positions_xy: torch.Tensor,
    initial_phase: torch.Tensor,
    iterations: int,
    wgs_grid_size: int,
    slm_grid_size: int,
    beam_radius_slm_px: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run expanded-grid WGS and return cropped focal amplitude/phase labels.

    Positions are expressed on the expanded WGS focal grid. Each batch member
    starts from the same fixed phase map, which is cloned before iteration.
    """
    device = positions_xy.device
    batch_size, atom_count, _ = positions_xy.shape
    centers = positions_xy.round().long()
    crop_start = (wgs_grid_size - slm_grid_size) // 2
    crop_stop = crop_start + slm_grid_size

    y, x = torch.meshgrid(
        torch.arange(slm_grid_size, device=device, dtype=torch.float32),
        torch.arange(slm_grid_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    center = slm_grid_size / 2.0
    cropped_intensity = torch.exp(
        -2.0 * ((x - center) ** 2 + (y - center) ** 2) / beam_radius_slm_px**2
    )
    incident_intensity = torch.nn.functional.pad(
        cropped_intensity,
        (crop_start, wgs_grid_size - crop_stop, crop_start, wgs_grid_size - crop_stop),
    )
    incident_amplitude = torch.sqrt(incident_intensity)

    slm_phase = initial_phase.expand(batch_size, -1, -1).clone()
    correction = torch.ones((batch_size, atom_count), device=device)
    batch_indices = torch.arange(batch_size, device=device)[:, None].expand(-1, atom_count)

    for _ in range(iterations):
        focal = fft2c_torch(incident_amplitude * torch.exp(1j * slm_phase))
        focal_intensity = torch.abs(focal).square()
        achieved = _local_peak_intensities(focal_intensity, centers)
        achieved_normalized = achieved / achieved.mean(dim=1, keepdim=True).clamp_min(EPS)
        correction *= torch.sqrt(1.0 / achieved_normalized.clamp_min(EPS))

        constrained = torch.zeros_like(focal)
        values = correction * torch.exp(
            1j * torch.angle(focal[batch_indices, centers[..., 1], centers[..., 0]])
        )
        constrained.index_put_(
            (batch_indices, centers[..., 1], centers[..., 0]), values, accumulate=True
        )
        slm_phase = torch.angle(ifft2c_torch(constrained))

    full_focal_phase = torch.angle(
        fft2c_torch(incident_amplitude * torch.exp(1j * slm_phase))
    )
    cropped_slm_phase = slm_phase[:, crop_start:crop_stop, crop_start:crop_stop]
    cropped_field = torch.sqrt(cropped_intensity) * torch.exp(1j * cropped_slm_phase)
    cropped_focal = fft2c_torch(cropped_field)
    cropped_intensity_result = torch.abs(cropped_focal).square()
    maximum = cropped_intensity_result.flatten(1).max(dim=1).values[:, None, None]
    cropped_amplitude = torch.sqrt(cropped_intensity_result / maximum.clamp_min(EPS))
    cropped_phase = torch.angle(cropped_focal)
    return cropped_amplitude.float(), cropped_phase.float(), full_focal_phase.float()


def wgs_direct(
    positions_xy: np.ndarray,
    grid_size: int,
    beam_radius_px: float,
    iterations: int,
    rng_seed: int,
    initial_slm_phase: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run direct-grid WGS for inference endpoint phase construction."""
    positions = np.asarray(positions_xy, dtype=np.float64)
    source_amplitude = np.sqrt(gaussian_intensity(grid_size, beam_radius_px))
    if initial_slm_phase is None:
        rng = np.random.default_rng(rng_seed)
        slm_phase = rng.random((grid_size, grid_size)) * (2.0 * np.pi)
    else:
        slm_phase = np.mod(np.asarray(initial_slm_phase, dtype=np.float64), 2.0 * np.pi).copy()
    correction = np.ones(len(positions), dtype=np.float64)

    for _ in range(iterations):
        focal = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(source_amplitude * np.exp(1j * slm_phase))))
        achieved = bilinear_sample(np.abs(focal) ** 2, positions)
        achieved /= achieved.mean() + EPS
        correction *= np.sqrt(1.0 / (achieved + EPS))
        constrained = np.zeros((grid_size, grid_size), dtype=np.complex128)
        phases = sample_wrapped_phase(np.angle(focal), positions)
        for (x, y), weight, phase in zip(positions, correction, phases, strict=True):
            x = float(np.clip(x, 0, grid_size - 1 - 1e-9))
            y = float(np.clip(y, 0, grid_size - 1 - 1e-9))
            x0, y0 = int(x), int(y)
            x1, y1 = min(x0 + 1, grid_size - 1), min(y0 + 1, grid_size - 1)
            dx, dy = x - x0, y - y0
            for py, px, fraction in (
                (y0, x0, (1 - dx) * (1 - dy)),
                (y0, x1, dx * (1 - dy)),
                (y1, x0, (1 - dx) * dy),
                (y1, x1, dx * dy),
            ):
                constrained[py, px] += weight * fraction * np.exp(1j * phase)
        slm_phase = np.angle(ifft2c(constrained)) + np.pi

    slm_phase = np.mod(slm_phase, 2.0 * np.pi).astype(np.float32)
    amplitude, focal_phase, intensity = propagate_slm_phase(slm_phase, beam_radius_px)
    return {
        "slm_phase": slm_phase,
        "amplitude": amplitude,
        "phase": focal_phase,
        "intensity": intensity,
        "spot_phases": sample_wrapped_phase(focal_phase, positions),
    }

