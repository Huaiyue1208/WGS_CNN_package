"""Generate random physical-coordinate WGS labels as a streamed HDF5 file."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from common.config import load_config, physical_values, resolve_path, select_device
from common.optics import encode_amplitude_weights, encode_phase_input
from dataset_generation_wgs.wgs import wgs_expanded_batch


def generate_random_coordinates(config: dict) -> torch.Tensor:
    """Reproduce the notebook's seeded random sites and physical contraction."""
    geometry = config["geometry"]
    wgs = config["wgs"]
    physical = config["physical"]
    sample_count = int(config["dataset"]["sample_count"])
    atom_count = int(geometry["training_atom_count"])
    logical_grid = int(geometry["training_random_grid_size"])
    margin = int(geometry["training_grid_margin"])
    valid_size = logical_grid - 2 * margin

    generator = torch.Generator().manual_seed(int(wgs["coordinate_seed"]))
    scores = torch.rand((sample_count, valid_size * valid_size), generator=generator)
    indices = scores.topk(atom_count, dim=-1).indices
    del scores
    x = (indices % valid_size) + margin
    y = (indices // valid_size) + margin
    coordinates = torch.stack((x, y), dim=-1).float()

    wgs_grid = int(physical["wgs_grid_size"])
    jitter = torch.rand(coordinates.shape, generator=generator)
    expanded = torch.round(
        coordinates * (wgs_grid / logical_grid)
        + float(wgs["expanded_coordinate_jitter_px"]) * jitter
    )
    center = wgs_grid / 2.0
    scale = float(physical["physical_target_extent_px"]) / wgs_grid
    return torch.round(center + (expanded - center) * scale)


def generate_dataset(config: dict) -> Path:
    physical = config["physical"]
    wgs_config = config["wgs"]
    output = resolve_path(config, config["dataset"]["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not bool(config["dataset"].get("overwrite", False)):
        raise FileExistsError(f"Dataset already exists: {output}")

    device = select_device(config)
    coordinates = generate_random_coordinates(config)
    sample_count, atom_count, _ = coordinates.shape
    wgs_grid = int(physical["wgs_grid_size"])
    slm_grid = int(physical["slm_grid_size"])
    ratio = wgs_grid / slm_grid
    batch_size = int(wgs_config["batch_size"])
    beam_radius_px = physical_values(config)["beam_radius_px"]

    phase_generator = torch.Generator(device=device)
    phase_generator.manual_seed(int(wgs_config["fixed_initial_phase_seed"]))
    fixed_phase = (
        torch.rand((1, wgs_grid, wgs_grid), generator=phase_generator, device=device)
        * (2.0 * torch.pi)
        - torch.pi
    ).float()

    with h5py.File(output, "w") as h5_file:
        chunk = (min(batch_size, sample_count), 1, slm_grid, slm_grid)
        arrays = {
            name: h5_file.create_dataset(
                name, shape=(sample_count, 1, slm_grid, slm_grid), dtype="float32", chunks=chunk
            )
            for name in ("A_input", "phi_input", "A_label", "phi_label")
        }
        h5_file.create_dataset(
            "fixed_initial_phase",
            data=fixed_phase[0].cpu().numpy(),
            compression="gzip",
            compression_opts=4,
        )
        h5_file.attrs.update(
            {
                "wgs_initialization": "fixed_random_phase_shared_by_all_samples",
                "wgs_initialization_seed": int(wgs_config["fixed_initial_phase_seed"]),
                "wgs_iterations": int(wgs_config["iterations"]),
                "phase_gauge": str(wgs_config["phase_gauge"]),
                "coordinate_seed": int(wgs_config["coordinate_seed"]),
                "atom_count": atom_count,
                "wgs_grid_size": wgs_grid,
                "slm_grid_size": slm_grid,
            }
        )

        for start in range(0, sample_count, batch_size):
            stop = min(sample_count, start + batch_size)
            batch_positions = coordinates[start:stop].to(device=device, dtype=torch.float32)
            amplitude_label, phase_label, full_focal_phase = wgs_expanded_batch(
                batch_positions,
                fixed_phase,
                iterations=int(wgs_config["iterations"]),
                wgs_grid_size=wgs_grid,
                slm_grid_size=slm_grid,
                beam_radius_slm_px=beam_radius_px,
            )

            centers = batch_positions.round().long()
            batch_index = torch.arange(stop - start, device=device)[:, None]
            spot_phase = full_focal_phase[
                batch_index, centers[..., 1], centers[..., 0]
            ]
            reference = spot_phase[:, :1]
            phase_label = torch.atan2(
                torch.sin(phase_label - reference[:, :, None]),
                torch.cos(phase_label - reference[:, :, None]),
            )
            spot_phase = torch.atan2(torch.sin(spot_phase - reference), torch.cos(spot_phase - reference))

            positions_slm = (batch_positions / ratio).cpu().numpy()
            spot_phase_np = spot_phase.cpu().numpy()
            amplitude_input = np.stack(
                [np.sqrt(encode_amplitude_weights(position, slm_grid)) for position in positions_slm]
            ).astype(np.float32)
            phase_input = np.stack(
                [
                    encode_phase_input(position, phases, slm_grid)
                    for position, phases in zip(positions_slm, spot_phase_np, strict=True)
                ]
            )
            arrays["A_input"][start:stop] = amplitude_input[:, None]
            arrays["phi_input"][start:stop] = phase_input[:, None]
            arrays["A_label"][start:stop] = amplitude_label.cpu().numpy()[:, None]
            arrays["phi_label"][start:stop] = phase_label.cpu().numpy()[:, None]
            print(f"WGS frames {start + 1}-{stop}/{sample_count}", flush=True)

    print(f"Dataset: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    generate_dataset(load_config(args.config))


if __name__ == "__main__":
    main()

