"""Canonical trajectory loading for generated NPZ and legacy flattened PT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TrajectoryArchive:
    moving_atom_frames: np.ndarray
    coordinate_order: str
    coordinate_space: str

    @property
    def trajectory_count(self) -> int:
        return int(self.moving_atom_frames.shape[0])


def load_trajectories(path: str | Path, frames_per_trajectory: int) -> TrajectoryArchive:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            frames = np.asarray(archive["moving_atom_frames"], dtype=np.float64)
            order = str(archive["coordinate_order"].item()) if "coordinate_order" in archive else "xy"
            space = str(archive["coordinate_space"].item()) if "coordinate_space" in archive else "wgs_expanded_pixels"
        if frames.ndim != 4 or frames.shape[-1] != 2:
            raise ValueError("NPZ moving_atom_frames must have shape (S,F,N,2)")
    elif path.suffix.lower() in {".pt", ".pth"}:
        import torch

        tensor = torch.load(path, map_location="cpu", weights_only=True)
        frames = np.asarray(tensor, dtype=np.float64)
        if frames.ndim != 3 or frames.shape[-1] != 2 or len(frames) % frames_per_trajectory:
            raise ValueError("Flattened PT trajectory must have shape (S*F,N,2)")
        frames = frames.reshape(-1, frames_per_trajectory, frames.shape[1], 2)
        order, space = "xy", "wgs_expanded_pixels"
    else:
        raise ValueError("Trajectory files must use .npz, .pt, or .pth")
    if frames.shape[1] != frames_per_trajectory or not np.isfinite(frames).all():
        raise ValueError("Trajectory frame count or coordinate values are invalid")
    return TrajectoryArchive(frames, order, space)


def select_trajectory(
    archive: TrajectoryArchive,
    index: int,
    expected_atoms: int | None = None,
) -> np.ndarray:
    if not 0 <= index < archive.trajectory_count:
        raise IndexError(f"Trajectory index {index} is outside 0..{archive.trajectory_count - 1}")
    frames = archive.moving_atom_frames[index]
    if expected_atoms is not None and frames.shape[1] != expected_atoms:
        raise ValueError(f"Expected {expected_atoms} moving atoms, found {frames.shape[1]}")
    return frames.copy()

