"""Lightweight numerical and interface regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cnn_training.losses import focal_plane_loss
from cnn_training.model import HologramCNN
from common.config import load_config, physical_values, source_atom_count, target_atom_count
from common.optics import phase_to_uint8
from main import ordered_stages
from path_matching.generate_trajectories import (
    centered_target,
    global_d2_assignment,
    interpolate,
    random_source,
)


ROOT = Path(__file__).resolve().parents[1]


def test_default_atom_and_grid_contract() -> None:
    config = load_config(ROOT / "config.yaml")
    assert source_atom_count(config) == 585
    assert target_atom_count(config) == 400
    assert config["geometry"]["training_atom_count"] == 400
    assert config["geometry"]["training_random_grid_size"] == 128
    assert config["geometry"]["matching_source_grid_rows"] == 30
    assert config["geometry"]["matching_target_rows"] == 20
    assert config["physical"]["wgs_grid_size"] == 8192
    assert config["physical"]["slm_grid_size"] == 1024
    derived = physical_values(config)
    assert np.isclose(derived["grid_ratio"], 8.0)
    assert np.isclose(derived["trap_spacing_slm_px"], 16.3616, rtol=1e-4)


def test_focal_plane_local_is_term_for_term_equivalent() -> None:
    generator = torch.Generator().manual_seed(7)
    prediction = torch.randn((2, 2, 16, 16), generator=generator, requires_grad=True)
    target = torch.randn((2, 2, 16, 16), generator=generator)
    amplitude_input = torch.zeros((2, 1, 16, 16))
    amplitude_input[:, :, 5, 6] = 1.0
    loss = load_config(ROOT / "config.yaml")["loss"]
    terms = focal_plane_loss(
        prediction,
        target,
        amplitude_input,
        definition=str(loss["definition"]),
        mask_radius=int(loss["mask_radius"]),
        phase_mask_radius=int(loss["phase_mask_radius"]),
        amplitude_weight=float(loss["amplitude_weight"]),
        global_amplitude_weight=float(loss["global_amplitude_weight"]),
        unwrapped_phase_weight=float(loss["unwrapped_phase_weight"]),
        local_wrapped_phase_weight=float(loss["local_wrapped_phase_weight"]),
        global_wrapped_phase_weight=float(loss["global_wrapped_phase_weight"]),
    )
    expected = (
        10.0 * (terms["A_local_loss"] + 0.001 * terms["A_global_loss"])
        + 10.0 * terms["phi_wrapped_loss_masked"]
        + 0.001 * terms["phi_wrapped_loss_global"]
    )
    assert torch.allclose(terms["total_loss"], expected, atol=1e-7, rtol=1e-7)
    terms["total_loss"].backward()
    assert torch.isfinite(prediction.grad).all()


def test_model_preserves_spatial_shape() -> None:
    model = HologramCNN()
    output = model(torch.zeros((1, 2, 32, 32)))
    assert output.shape == (1, 2, 32, 32)


def test_hungarian_matching_and_frame_endpoints() -> None:
    source = random_source(8, 8, 32, seed=11)
    target = centered_target(8, 8, 4, 4)
    assignment = global_d2_assignment(source, target)
    assert len(assignment) == 16
    assert len(np.unique(assignment)) == 16
    frames = interpolate(source[assignment], target, 5)
    assert np.array_equal(frames[0], source[assignment])
    assert np.array_equal(frames[-1], target)


def test_bmp_mapping_matches_notebook_truncation() -> None:
    phase = np.asarray([[-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi]])
    levels = phase_to_uint8(phase)
    assert levels.dtype == np.uint8
    assert np.array_equal(levels, np.asarray([[0, 63, 127, 191, 255]], dtype=np.uint8))



def test_main_enforces_pipeline_order() -> None:
    assert ordered_stages(["infer", "dataset", "train", "dataset"]) == [
        "dataset",
        "train",
        "infer",
    ]
