"""Compute non-visual WGS-versus-CNN physical verification metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np

from cnn_training.dataset import WGSHologramDataset
from cnn_training.model import load_model, predict_hologram
from common.config import load_config, physical_values, resolve_path, select_device
from common.optics import (
    focal_metrics,
    ifft2c,
    nominal_tweezer_positions,
    propagate_slm_phase,
    sample_wrapped_phase,
    summarize_rows,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(config: dict) -> Path:
    settings = config["verification"]
    training = config["training"]
    device = select_device(config)
    data_path = resolve_path(config, training["data_path"])
    checkpoint = resolve_path(config, settings["checkpoint_path"])
    output_dir = resolve_path(config, settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = WGSHologramDataset(data_path)
    model = load_model(checkpoint, device)
    beam_radius = physical_values(config)["beam_radius_px"]

    rows = []
    for frame in range(min(int(settings["first_n_frames"]), len(dataset))):
        inputs, labels = dataset[frame]
        amplitude_input, phase_input = inputs.numpy()
        amplitude_reference, phase_reference = labels.numpy()
        positions = nominal_tweezer_positions(amplitude_input)
        prediction = predict_hologram(model, amplitude_input, phase_input, device)

        propagation_start = time.perf_counter()
        cnn_amplitude, cnn_phase, cnn_intensity = propagate_slm_phase(
            prediction["slm_phase"], beam_radius
        )
        propagation_ms = (time.perf_counter() - propagation_start) * 1e3
        reference_field = amplitude_reference.astype(np.float64) * np.exp(
            1j * phase_reference.astype(np.float64)
        )
        reference_slm = np.angle(ifft2c(reference_field))
        wgs_amplitude, wgs_phase, wgs_intensity = propagate_slm_phase(reference_slm, beam_radius)

        metric_args = (
            int(settings["efficiency_window_size_px"]),
            int(settings["position_search_radius_px"]),
            int(settings["position_centroid_radius_px"]),
        )
        wgs_metrics = focal_metrics(wgs_intensity, wgs_phase, positions, *metric_args)
        cnn_metrics = focal_metrics(cnn_intensity, cnn_phase, positions, *metric_args)
        phase_error = np.angle(
            np.exp(
                1j
                * (
                    sample_wrapped_phase(prediction["phase"], positions)
                    - sample_wrapped_phase(phase_reference, positions)
                )
            )
        )
        row = {
            "frame": frame,
            **{f"wgs_{key}": value for key, value in wgs_metrics.items()},
            **{f"cnn_{key}": value for key, value in cnn_metrics.items()},
            "local_focal_circular_phase_mae_rad": float(np.abs(phase_error).mean()),
            "cnn_forward_time_ms": float(prediction["forward_time_ms"]),
            "cnn_hologram_time_ms": float(prediction["forward_time_ms"] + prediction["postprocess_time_ms"]),
            "physical_propagation_time_ms": propagation_ms,
        }
        rows.append(row)
        print(f"Verified frame {frame + 1}/{min(int(settings['first_n_frames']), len(dataset))}")

    write_csv(output_dir / "per_frame_metrics.csv", rows)
    write_csv(output_dir / "summary_metrics.csv", summarize_rows(rows))
    dataset.close()
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(f"Verification metrics: {verify(load_config(args.config))}")


if __name__ == "__main__":
    main()

