"""Centered Fourier optics, input encoding, and hardware metrics."""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np

EPS = 1e-12


def fft2c(field: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))


def ifft2c(field: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(field)))


def gaussian_intensity(grid_size: int, beam_radius_px: float) -> np.ndarray:
    y, x = np.indices((grid_size, grid_size), dtype=np.float64)
    center = grid_size / 2.0
    return np.exp(-2.0 * ((x - center) ** 2 + (y - center) ** 2) / beam_radius_px**2)


def _corners(x: float, y: float, grid_size: int):
    x = float(np.clip(x, 0, grid_size - 1 - 1e-9))
    y = float(np.clip(y, 0, grid_size - 1 - 1e-9))
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, grid_size - 1), min(y0 + 1, grid_size - 1)
    return x0, x1, y0, y1, x - x0, y - y0


def encode_amplitude_weights(positions_xy: np.ndarray, grid_size: int) -> np.ndarray:
    """Bilinearly distribute unit intensity over four neighboring pixels."""
    image = np.zeros((grid_size, grid_size), dtype=np.float32)
    for x, y in np.asarray(positions_xy, dtype=np.float64):
        x0, x1, y0, y1, dx, dy = _corners(x, y, grid_size)
        image[y0, x0] += (1 - dx) * (1 - dy)
        image[y0, x1] += dx * (1 - dy)
        image[y1, x0] += (1 - dx) * dy
        image[y1, x1] += dx * dy
    return image


def encode_phase_input(
    positions_xy: np.ndarray,
    phases: np.ndarray,
    grid_size: int,
) -> np.ndarray:
    """Copy each spot phase to its four neighbors, matching the source notebook."""
    image = np.zeros((grid_size, grid_size), dtype=np.float32)
    for (x, y), phase in zip(positions_xy, phases, strict=True):
        x0, x1, y0, y1, _, _ = _corners(float(x), float(y), grid_size)
        image[y0, x0] = phase
        image[y0, x1] = phase
        image[y1, x0] = phase
        image[y1, x1] = phase
    return image


def bilinear_sample(image: np.ndarray, positions_xy: np.ndarray) -> np.ndarray:
    # Preserve complex values when sampling exp(i * phase).
    values = np.empty(
        len(positions_xy), dtype=np.result_type(image.dtype, np.float64)
    )
    grid_size = image.shape[0]
    for index, (x, y) in enumerate(positions_xy):
        x0, x1, y0, y1, dx, dy = _corners(float(x), float(y), grid_size)
        values[index] = (
            image[y0, x0] * (1 - dx) * (1 - dy)
            + image[y0, x1] * dx * (1 - dy)
            + image[y1, x0] * (1 - dx) * dy
            + image[y1, x1] * dx * dy
        )
    return values


def sample_wrapped_phase(phase: np.ndarray, positions_xy: np.ndarray) -> np.ndarray:
    return np.angle(bilinear_sample(np.exp(1j * phase), positions_xy)).astype(np.float32)


def build_cnn_inputs(
    positions_xy: np.ndarray,
    spot_phases: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    amplitude = np.sqrt(encode_amplitude_weights(positions_xy, grid_size)).astype(np.float32)
    phase = encode_phase_input(positions_xy, spot_phases, grid_size)
    return amplitude, phase


def propagate_slm_phase(
    slm_phase: np.ndarray,
    beam_radius_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = np.asarray(slm_phase, dtype=np.float64)
    incident = np.sqrt(gaussian_intensity(phase.shape[0], beam_radius_px))
    focal = fft2c(incident * np.exp(1j * phase))
    intensity = np.abs(focal) ** 2
    amplitude = np.sqrt(intensity)
    amplitude /= amplitude.max() + EPS
    return amplitude.astype(np.float32), np.angle(focal).astype(np.float32), intensity


def nominal_tweezer_positions(amplitude_input: np.ndarray) -> np.ndarray:
    """Recover subpixel (x, y) centers from the sqrt-bilinear CNN input."""
    from scipy import ndimage

    weights = np.abs(np.asarray(amplitude_input, dtype=np.float64)) ** 2
    labels, count = ndimage.label(weights > 1e-12, structure=np.ones((3, 3), np.uint8))
    centers_yx = ndimage.center_of_mass(weights, labels, np.arange(1, count + 1))
    return np.asarray([(x, y) for y, x in centers_yx], dtype=np.float64)


def union_window_mask(
    positions_xy: np.ndarray,
    grid_size: int,
    window_size: int,
) -> np.ndarray:
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("Efficiency window size must be a positive odd integer")
    half = window_size // 2
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    for x, y in positions_xy:
        cx, cy = int(np.rint(x)), int(np.rint(y))
        mask[max(0, cy - half) : min(grid_size, cy + half + 1),
             max(0, cx - half) : min(grid_size, cx + half + 1)] = True
    return mask


def detect_spot_centers(
    intensity: np.ndarray,
    positions_xy: np.ndarray,
    search_radius: int,
    centroid_radius: int,
) -> np.ndarray:
    """Locate a local peak, then calculate its intensity-weighted centroid."""
    height, width = intensity.shape
    detected = np.empty_like(np.asarray(positions_xy, dtype=np.float64))
    for index, (x, y) in enumerate(positions_xy):
        cx, cy = int(np.rint(x)), int(np.rint(y))
        x0, x1 = max(0, cx - search_radius), min(width, cx + search_radius + 1)
        y0, y1 = max(0, cy - search_radius), min(height, cy + search_radius + 1)
        peak_y, peak_x = np.unravel_index(np.argmax(intensity[y0:y1, x0:x1]), (y1 - y0, x1 - x0))
        peak_x, peak_y = peak_x + x0, peak_y + y0
        px0, px1 = max(0, peak_x - centroid_radius), min(width, peak_x + centroid_radius + 1)
        py0, py1 = max(0, peak_y - centroid_radius), min(height, peak_y + centroid_radius + 1)
        patch = intensity[py0:py1, px0:px1]
        yy, xx = np.indices(patch.shape, dtype=np.float64)
        total = patch.sum()
        if total <= EPS:
            detected[index] = (peak_x, peak_y)
        else:
            detected[index] = ((patch * (xx + px0)).sum() / total, (patch * (yy + py0)).sum() / total)
    return detected


def focal_metrics(
    intensity: np.ndarray,
    phase: np.ndarray,
    positions_xy: np.ndarray,
    window_size: int,
    search_radius: int,
    centroid_radius: int,
) -> dict[str, float]:
    mask = union_window_mask(positions_xy, intensity.shape[0], window_size)
    center_intensities = bilinear_sample(intensity, positions_xy)
    detected = detect_spot_centers(intensity, positions_xy, search_radius, centroid_radius)
    offsets = np.linalg.norm(detected - positions_xy, axis=1)
    return {
        "diffraction_efficiency": float(intensity[mask].sum() / max(float(intensity.sum()), EPS)),
        "uniformity_sigma_over_mu": float(np.std(center_intensities) / max(float(np.mean(center_intensities)), EPS)),
        "radial_offset_rmse_px": float(np.sqrt(np.mean(offsets**2))),
        "radial_offset_max_px": float(offsets.max()),
        "mean_spot_phase_rad": float(np.angle(np.mean(np.exp(1j * sample_wrapped_phase(phase, positions_xy))))),
        "total_focal_power_fft_units": float(intensity.sum()),
        "target_power_fft_units": float(intensity[mask].sum()),
        "peak_focal_intensity_fft_units": float(intensity.max()),
    }


def phase_to_uint8(slm_phase: np.ndarray) -> np.ndarray:
    """Apply the successful notebook's truncating [-pi, pi] SLM mapping."""
    wrapped = np.angle(np.exp(1j * np.asarray(slm_phase, dtype=np.float64)))
    normalized = (wrapped + np.pi) / (2.0 * np.pi) * 255.0
    return np.clip(normalized, 0.0, 255.0).astype(np.uint8)


def summarize_rows(rows: Iterable[dict[str, float | int]]) -> list[dict[str, float | str]]:
    rows = list(rows)
    if not rows:
        return []
    numeric_keys = [key for key, value in rows[0].items() if isinstance(value, (int, float, np.number)) and key != "frame"]
    summary = []
    for key in numeric_keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary.append({"metric": key, "mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()), "max": float(values.max())})
    return summary

