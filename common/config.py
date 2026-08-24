"""Configuration loading and validation for every pipeline stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML, validate cross-stage invariants, and attach its root path."""
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("The configuration root must be a mapping")
    config["_config_path"] = config_path
    config["_project_root"] = config_path.parent
    validate_config(config)
    return config


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a configured path relative to the directory containing YAML."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config["_project_root"] / path).resolve()


def source_atom_count(config: dict[str, Any]) -> int:
    """Return the exact number of initially loaded atoms used for matching."""
    geometry = config["geometry"]
    explicit = geometry.get("matching_source_atom_count")
    if explicit is not None:
        return int(explicit)
    sites = int(geometry["matching_source_grid_rows"]) * int(
        geometry["matching_source_grid_cols"]
    )
    return int(round(sites * float(geometry["matching_filling_fraction"])))


def target_atom_count(config: dict[str, Any]) -> int:
    geometry = config["geometry"]
    return int(geometry["matching_target_rows"]) * int(
        geometry["matching_target_cols"]
    )


def physical_values(config: dict[str, Any]) -> dict[str, float]:
    """Compute the sampling quantities shared by generation and inference."""
    physical = config["physical"]
    wavelength = float(physical["wavelength_m"])
    focal_length = float(physical["focal_length_m"])
    pitch = float(physical["slm_pixel_pitch_m"])
    wgs_grid = int(physical["wgs_grid_size"])
    slm_grid = int(physical["slm_grid_size"])
    expanded_sampling = wavelength * focal_length / (wgs_grid * pitch)
    slm_sampling = wavelength * focal_length / (slm_grid * pitch)
    return {
        "beam_radius_px": float(physical["beam_radius_m"]) / pitch,
        "expanded_focal_pixel_size_m": expanded_sampling,
        "slm_focal_pixel_size_m": slm_sampling,
        "trap_spacing_slm_px": float(physical["trap_spacing_m"]) / slm_sampling,
        "grid_ratio": float(wgs_grid / slm_grid),
    }


def select_device(config: dict[str, Any], override: str | None = None):
    """Select a torch device while honoring the configured CUDA index."""
    import torch

    training = config["training"]
    requested = override or str(training.get("device", "auto"))
    cuda_index = int(training.get("cuda_index", 0))
    if requested == "auto":
        requested = f"cuda:{cuda_index}" if torch.cuda.is_available() else "cpu"
    elif requested == "cuda":
        requested = f"cuda:{cuda_index}"
    device = torch.device(requested)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def validate_config(config: dict[str, Any]) -> None:
    required = (
        "physical",
        "geometry",
        "wgs",
        "dataset",
        "path_matching",
        "training",
        "loss",
        "verification",
        "inference",
    )
    missing = [name for name in required if name not in config]
    if missing:
        raise KeyError(f"Missing configuration sections: {missing}")

    physical = config["physical"]
    geometry = config["geometry"]
    wgs_grid = int(physical["wgs_grid_size"])
    slm_grid = int(physical["slm_grid_size"])
    if wgs_grid <= 0 or slm_grid <= 0 or wgs_grid % slm_grid:
        raise ValueError("wgs_grid_size must be a positive multiple of slm_grid_size")

    random_grid = int(geometry["training_random_grid_size"])
    margin = int(geometry["training_grid_margin"])
    available = max(0, random_grid - 2 * margin) ** 2
    if not 0 < int(geometry["training_atom_count"]) <= available:
        raise ValueError("training_atom_count exceeds the available random-grid sites")

    source_sites = int(geometry["matching_source_grid_rows"]) * int(
        geometry["matching_source_grid_cols"]
    )
    source_atoms = source_atom_count(config)
    target_atoms = target_atom_count(config)
    if not target_atoms <= source_atoms <= source_sites:
        raise ValueError("Matching requires target_atoms <= source_atoms <= source_sites")
    if int(geometry["trajectory_frames"]) < 2:
        raise ValueError("trajectory_frames must be at least two")

    loss = config["loss"]
    required_loss_fields = {
        "definition",
        "mask_radius",
        "phase_mask_radius",
        "amplitude_weight",
        "global_amplitude_weight",
        "unwrapped_phase_weight",
        "local_wrapped_phase_weight",
        "global_wrapped_phase_weight",
    }
    missing_loss_fields = sorted(required_loss_fields.difference(loss))
    if missing_loss_fields:
        raise ValueError(f"Missing loss configuration fields: {missing_loss_fields}")
    if loss["definition"] not in {"local", "global"}:
        raise ValueError("loss.definition must be 'local' or 'global'")
    if int(loss["mask_radius"]) < 0 or int(loss["phase_mask_radius"]) < 0:
        raise ValueError("Loss mask radii must be non-negative")
    weight_fields = required_loss_fields.difference(
        {"definition", "mask_radius", "phase_mask_radius"}
    )
    if any(float(loss[key]) < 0.0 for key in weight_fields):
        raise ValueError("Loss weights must be non-negative")
