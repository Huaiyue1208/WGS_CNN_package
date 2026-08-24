"""Infer a matched trajectory, evaluate it, and export 8-bit SLM BMP files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
import torch

from cnn_training.model import load_model, predict_hologram
from common.config import (
    load_config,
    physical_values,
    resolve_path,
    select_device,
    target_atom_count,
)
from common.optics import (
    build_cnn_inputs,
    focal_metrics,
    phase_to_uint8,
    propagate_slm_phase,
    sample_wrapped_phase,
    summarize_rows,
)
from common.trajectory_io import load_trajectories, select_trajectory
from dataset_generation_wgs.wgs import wgs_direct


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed_initial_phase(config: dict, device: torch.device) -> np.ndarray:
    """Load the stored phase when available, otherwise reproduce it from its seed."""
    inference = config["inference"]
    physical = config["physical"]
    configured_path = inference.get("fixed_phase_dataset_path")
    if configured_path:
        dataset_path = resolve_path(config, configured_path)
        if dataset_path.is_file():
            wgs_grid = int(physical["wgs_grid_size"])
            slm_grid = int(physical["slm_grid_size"])
            crop_start = (wgs_grid - slm_grid) // 2
            with h5py.File(dataset_path, "r") as h5_file:
                return np.asarray(
                    h5_file["fixed_initial_phase"][
                        crop_start : crop_start + slm_grid,
                        crop_start : crop_start + slm_grid,
                    ],
                    dtype=np.float32,
                )

    # The original phase was created on the active torch device, so use the
    # same generator and crop only after reproducing the full random stream.
    wgs_grid = int(physical["wgs_grid_size"])
    slm_grid = int(physical["slm_grid_size"])
    generator = torch.Generator(device=device)
    generator.manual_seed(int(config["wgs"]["fixed_initial_phase_seed"]))
    full_phase = (
        torch.rand((wgs_grid, wgs_grid), generator=generator, device=device)
        * (2.0 * torch.pi)
        - torch.pi
    )
    crop_start = (wgs_grid - slm_grid) // 2
    cropped = full_phase[
        crop_start : crop_start + slm_grid,
        crop_start : crop_start + slm_grid,
    ].cpu().numpy().astype(np.float32)
    del full_phase
    return cropped


def endpoint_phase_table(
    positions_xy: np.ndarray,
    fixed_phase: np.ndarray,
    config: dict,
) -> np.ndarray:
    settings = config["inference"]
    physical = config["physical"]
    beam_radius = physical_values(config)["beam_radius_px"]
    endpoint_phases = []
    for frame_index in (0, len(positions_xy) - 1):
        result = wgs_direct(
            positions_xy[frame_index],
            grid_size=int(physical["slm_grid_size"]),
            beam_radius_px=beam_radius,
            iterations=int(settings["endpoint_wgs_iterations"]),
            rng_seed=int(config["wgs"]["fixed_initial_phase_seed"]) + frame_index,
            initial_slm_phase=fixed_phase,
        )
        endpoint_phases.append(result["spot_phases"])
    alpha = np.linspace(0.0, 1.0, len(positions_xy), dtype=np.float32)[:, None]
    return (
        endpoint_phases[0][None] * (1.0 - alpha)
        + endpoint_phases[1][None] * alpha
    ).astype(np.float32)


def infer(config: dict, trajectory_override: int | None = None) -> Path:
    settings = config["inference"]
    physical = config["physical"]
    geometry = config["geometry"]
    device = select_device(config)
    trajectory_path = resolve_path(config, settings["trajectory_path"])
    frames_per_trajectory = int(geometry["trajectory_frames"])
    archive = load_trajectories(trajectory_path, frames_per_trajectory)
    trajectory_index = (
        int(settings["trajectory_index"])
        if trajectory_override is None
        else int(trajectory_override)
    )
    expanded_positions = select_trajectory(
        archive, trajectory_index, expected_atoms=target_atom_count(config)
    )
    ratio = int(physical["wgs_grid_size"]) / int(physical["slm_grid_size"])
    positions = expanded_positions / ratio
    slm_grid = int(physical["slm_grid_size"])
    if positions.min() < 0 or positions.max() > slm_grid - 1:
        raise ValueError("Selected trajectory lies outside the CNN/SLM grid")

    checkpoint = resolve_path(config, settings["checkpoint_path"])
    model = load_model(checkpoint, device)
    initial_phase = fixed_initial_phase(config, device)
    input_phase_table = endpoint_phase_table(positions, initial_phase, config)
    beam_radius = physical_values(config)["beam_radius_px"]
    output_dir = (
        resolve_path(config, settings["output_dir"])
        / f"trajectory_{trajectory_index:03d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_rows, manifest_rows = [], []
    focal_phase_frames, slm_phase_frames = [], []
    metric_args = (
        int(settings["efficiency_window_size_px"]),
        int(settings["position_search_radius_px"]),
        int(settings["position_centroid_radius_px"]),
    )
    for frame, (frame_positions, spot_phases) in enumerate(
        zip(positions, input_phase_table, strict=True)
    ):
        amplitude_input, phase_input = build_cnn_inputs(
            frame_positions, spot_phases, slm_grid
        )
        prediction = predict_hologram(model, amplitude_input, phase_input, device)
        propagation_start = time.perf_counter()
        _, focal_phase, focal_intensity = propagate_slm_phase(
            prediction["slm_phase"], beam_radius
        )
        propagation_ms = (time.perf_counter() - propagation_start) * 1e3
        metrics = focal_metrics(focal_intensity, focal_phase, frame_positions, *metric_args)
        frame_rows.append(
            {
                "trajectory_id": trajectory_index,
                "frame": frame,
                "matched_atom_count": len(frame_positions),
                **{f"cnn_{key}": value for key, value in metrics.items()},
                "cnn_forward_time_ms": float(prediction["forward_time_ms"]),
                "cnn_hologram_time_ms": float(
                    prediction["forward_time_ms"] + prediction["postprocess_time_ms"]
                ),
                "physical_propagation_time_ms": propagation_ms,
            }
        )
        focal_phase_frames.append(focal_phase)
        slm_phase_frames.append(prediction["slm_phase"])

        image = phase_to_uint8(prediction["slm_phase"])
        filename = f"phi_slm_{frame:02d}.bmp"
        Image.fromarray(image, mode="L").save(output_dir / filename, format="BMP")
        manifest_rows.append(
            {
                "trajectory_id": trajectory_index,
                "frame": frame,
                "file": filename,
                "height_px": image.shape[0],
                "width_px": image.shape[1],
                "dtype": str(image.dtype),
                "grayscale_min": int(image.min()),
                "grayscale_max": int(image.max()),
                "phase_mapping": "uint8((wrap_to_minuspi_pi(phi)+pi)/(2*pi)*255)",
                "rotation_or_flip": "none",
            }
        )
        print(f"Inferred and exported frame {frame:02d}/{frames_per_trajectory - 1:02d}")

    focal_phase_frames = np.stack(focal_phase_frames)
    atom_phases = np.stack(
        [
            sample_wrapped_phase(focal_phase_frames[frame], positions[frame])
            for frame in range(frames_per_trajectory)
        ]
    )
    transition_rows, per_atom_rows = [], []
    for destination in range(1, frames_per_trajectory):
        source = destination - 1
        change = np.angle(np.exp(1j * (atom_phases[destination] - atom_phases[source])))
        global_shift = float(np.angle(np.mean(np.exp(1j * change))))
        aligned = np.angle(np.exp(1j * (change - global_shift)))
        transition_rows.append(
            {
                "trajectory_id": trajectory_index,
                "from_frame": source,
                "to_frame": destination,
                "atom_count": len(change),
                "mean_absolute_phase_change_rad": float(np.abs(change).mean()),
                "rms_phase_change_rad": float(np.sqrt(np.mean(change**2))),
                "max_absolute_phase_change_rad": float(np.abs(change).max()),
                "common_global_phase_shift_rad": global_shift,
                "aligned_mean_absolute_phase_change_rad": float(np.abs(aligned).mean()),
                "aligned_rms_phase_change_rad": float(np.sqrt(np.mean(aligned**2))),
                "aligned_max_absolute_phase_change_rad": float(np.abs(aligned).max()),
            }
        )
        for atom in range(len(change)):
            per_atom_rows.append(
                {
                    "trajectory_id": trajectory_index,
                    "from_frame": source,
                    "to_frame": destination,
                    "atom_index": atom,
                    "from_x_px": float(positions[source, atom, 0]),
                    "from_y_px": float(positions[source, atom, 1]),
                    "to_x_px": float(positions[destination, atom, 0]),
                    "to_y_px": float(positions[destination, atom, 1]),
                    "wrapped_phase_change_rad": float(change[atom]),
                    "absolute_phase_change_rad": float(abs(change[atom])),
                    "aligned_phase_change_rad": float(aligned[atom]),
                    "aligned_absolute_phase_change_rad": float(abs(aligned[atom])),
                }
            )

    write_csv(output_dir / "per_frame_metrics.csv", frame_rows)
    write_csv(output_dir / "summary_metrics.csv", summarize_rows(frame_rows))
    write_csv(output_dir / "phase_change_by_transition.csv", transition_rows)
    write_csv(output_dir / "phase_change_per_atom.csv", per_atom_rows)
    write_csv(output_dir / "manifest.csv", manifest_rows)
    print(f"SLM holograms and metrics: {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--trajectory-index", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["training"]["device"] = args.device
    infer(config, args.trajectory_index)


if __name__ == "__main__":
    main()

