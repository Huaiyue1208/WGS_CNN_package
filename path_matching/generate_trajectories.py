"""Generate deterministic global-d2 Hungarian atom-rearrangement paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.config import load_config, resolve_path, source_atom_count, target_atom_count


def centered_target(rows: int, columns: int, target_rows: int, target_columns: int) -> np.ndarray:
    row0 = (rows - target_rows) // 2
    column0 = (columns - target_columns) // 2
    rr, cc = np.meshgrid(
        np.arange(row0, row0 + target_rows),
        np.arange(column0, column0 + target_columns),
        indexing="ij",
    )
    return np.stack((rr.ravel(), cc.ravel()), axis=-1).astype(np.float64)


def random_source(rows: int, columns: int, atom_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = rng.choice(rows * columns, size=atom_count, replace=False)
    return np.stack((selected // columns, selected % columns), axis=-1).astype(np.float64)


def global_d2_assignment(source_rc: np.ndarray, target_rc: np.ndarray) -> np.ndarray:
    cost = ((source_rc[:, None] - target_rc[None, :]) ** 2).sum(axis=2)
    source_indices, target_indices = linear_sum_assignment(cost)
    assignment = np.full(len(target_rc), -1, dtype=np.int32)
    assignment[target_indices] = source_indices
    if np.any(assignment < 0) or len(np.unique(assignment)) != len(target_rc):
        raise RuntimeError("Hungarian matching did not produce a complete assignment")
    return assignment


def rc_to_physical_xy(
    coordinates_rc: np.ndarray,
    rows: int,
    columns: int,
    wgs_grid_size: int,
    physical_extent_px: float,
) -> np.ndarray:
    """Map lattice row/column coordinates into centered physical WGS pixels."""
    coordinates = np.asarray(coordinates_rc, dtype=np.float64)
    expanded_x = coordinates[..., 1] / (columns - 1) * (wgs_grid_size - 1)
    expanded_y = coordinates[..., 0] / (rows - 1) * (wgs_grid_size - 1)
    center = wgs_grid_size / 2.0
    scale = physical_extent_px / wgs_grid_size
    return np.stack(
        (center + (expanded_x - center) * scale, center + (expanded_y - center) * scale),
        axis=-1,
    )


def interpolate(starts: np.ndarray, ends: np.ndarray, frame_count: int) -> np.ndarray:
    alpha = np.linspace(0.0, 1.0, frame_count, dtype=np.float64)[:, None, None]
    return starts[None] + alpha * (ends - starts)[None]


def continuous_clearance(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    assignment: np.ndarray,
) -> tuple[float, float, str, tuple[int, int]]:
    starts = source_xy[assignment]
    velocity = target_xy - starts
    relative_start = starts[:, None] - starts[None]
    relative_velocity = velocity[:, None] - velocity[None]
    denominator = (relative_velocity**2).sum(axis=2)
    closest = np.divide(
        -(relative_start * relative_velocity).sum(axis=2),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    closest = np.clip(closest, 0.0, 1.0)
    distance = np.linalg.norm(
        relative_start + closest[..., None] * relative_velocity, axis=2
    )
    np.fill_diagonal(distance, np.inf)
    pair = np.unravel_index(np.argmin(distance), distance.shape)
    best = (float(distance[pair]), float(closest[pair]), "moving-moving", (int(pair[0]), int(pair[1])))

    unused = np.ones(len(source_xy), dtype=bool)
    unused[assignment] = False
    stationary_indices = np.flatnonzero(unused)
    if len(stationary_indices):
        relative_start = starts[:, None] - source_xy[stationary_indices][None]
        denominator = (velocity**2).sum(axis=1)[:, None]
        closest = np.divide(
            -(relative_start * velocity[:, None]).sum(axis=2),
            denominator,
            out=np.zeros((len(starts), len(stationary_indices))),
            where=denominator > 0,
        )
        closest = np.clip(closest, 0.0, 1.0)
        distance = np.linalg.norm(relative_start + closest[..., None] * velocity[:, None], axis=2)
        pair = np.unravel_index(np.argmin(distance), distance.shape)
        candidate = (
            float(distance[pair]),
            float(closest[pair]),
            "moving-stationary",
            (int(pair[0]), int(stationary_indices[pair[1]])),
        )
        if candidate[0] < best[0]:
            best = candidate
    return best


def generate_trajectory_archive(config: dict) -> Path:
    geometry = config["geometry"]
    physical = config["physical"]
    matching = config["path_matching"]
    rows = int(geometry["matching_source_grid_rows"])
    columns = int(geometry["matching_source_grid_cols"])
    source_count = source_atom_count(config)
    moving_count = target_atom_count(config)
    target_rc = centered_target(
        rows,
        columns,
        int(geometry["matching_target_rows"]),
        int(geometry["matching_target_cols"]),
    )
    target_xy = rc_to_physical_xy(
        target_rc,
        rows,
        columns,
        int(physical["wgs_grid_size"]),
        float(physical["physical_target_extent_px"]),
    )
    frame_count = int(geometry["trajectory_frames"])
    sample_count = int(matching["num_trajectories"])
    base_seed = int(matching["base_seed"])

    moving_frames, all_frames = [], []
    source_coordinates, assignments, moving_ids = [], [], []
    path_lengths, minimums, minimum_times, minimum_kinds, minimum_pairs = [], [], [], [], []
    for sample_index in range(sample_count):
        source_rc = random_source(rows, columns, source_count, base_seed + sample_index)
        assignment = global_d2_assignment(source_rc, target_rc)
        source_xy = rc_to_physical_xy(
            source_rc,
            rows,
            columns,
            int(physical["wgs_grid_size"]),
            float(physical["physical_target_extent_px"]),
        )
        moving = interpolate(source_xy[assignment], target_xy, frame_count)
        all_atom = np.repeat(source_xy[None], frame_count, axis=0)
        all_atom[:, assignment] = moving
        clearance = continuous_clearance(source_xy, target_xy, assignment)

        source_coordinates.append(source_xy)
        assignments.append(assignment)
        moving_ids.append(assignment.copy())
        moving_frames.append(moving)
        all_frames.append(all_atom)
        path_lengths.append(np.linalg.norm(target_xy - source_xy[assignment], axis=1))
        minimums.append(clearance[0])
        minimum_times.append(clearance[1])
        minimum_kinds.append(clearance[2])
        minimum_pairs.append(clearance[3])
        print(f"Matched trajectory {sample_index + 1}/{sample_count}", flush=True)

    adjacent_sites = rc_to_physical_xy(
        np.array([[0, 0], [0, 1]], dtype=np.float64),
        rows,
        columns,
        int(physical["wgs_grid_size"]),
        float(physical["physical_target_extent_px"]),
    )
    source_lattice_spacing = float(np.linalg.norm(adjacent_sites[1] - adjacent_sites[0]))
    threshold = float(matching["collision_threshold_fraction"]) * source_lattice_spacing
    output = resolve_path(config, matching["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        moving_atom_frames=np.asarray(moving_frames, dtype=np.float32),
        all_atom_frames=np.asarray(all_frames, dtype=np.float32),
        source_coordinates=np.asarray(source_coordinates, dtype=np.float32),
        moving_source_indices=np.asarray(assignments, dtype=np.int32),
        moving_atom_ids=np.asarray(moving_ids, dtype=np.int32),
        path_lengths=np.asarray(path_lengths, dtype=np.float32),
        continuous_min_distance=np.asarray(minimums, dtype=np.float64),
        continuous_min_time=np.asarray(minimum_times, dtype=np.float64),
        continuous_min_kind=np.asarray(minimum_kinds, dtype="<U32"),
        continuous_min_pair=np.asarray(minimum_pairs, dtype=np.int32),
        collision_risk=np.asarray(minimums) < threshold,
        target_coordinates=target_xy.astype(np.float32),
        seeds=np.arange(base_seed, base_seed + sample_count, dtype=np.int64),
        source_grid_rows=np.int32(rows),
        source_grid_cols=np.int32(columns),
        source_atom_count=np.int32(source_count),
        target_atom_count=np.int32(moving_count),
        frames_per_trajectory=np.int32(frame_count),
        coordinate_order=np.asarray("xy"),
        coordinate_space=np.asarray("wgs_expanded_pixels"),
        wgs_grid_size=np.int32(physical["wgs_grid_size"]),
        physical_target_extent_px=np.float64(physical["physical_target_extent_px"]),
        collision_threshold=np.float64(threshold),
    )
    print(f"Trajectories: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    generate_trajectory_archive(load_config(args.config))


if __name__ == "__main__":
    main()

