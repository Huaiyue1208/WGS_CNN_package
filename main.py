"""Run the complete WGS-CNN-SLM pipeline or selected stages.

Default order:
    dataset -> path -> train -> infer

Verification is available as an optional stage. Existing dataset and path
files are reused unless ``--regenerate-existing`` is supplied.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common.config import load_config, resolve_path


STAGE_ORDER = ("dataset", "path", "train", "verify", "infer")
DEFAULT_STAGES = ("dataset", "path", "train", "infer")


def ordered_stages(selected: list[str] | tuple[str, ...]) -> list[str]:
    """Deduplicate requested stages and enforce dependency-safe ordering."""
    selected_set = set(selected)
    return [stage for stage in STAGE_ORDER if stage in selected_set]


def run_pipeline(
    config: dict,
    stages: list[str] | tuple[str, ...] = DEFAULT_STAGES,
    *,
    trajectory_index: int | None = None,
    regenerate_existing: bool = False,
) -> dict[str, Path]:
    """Execute selected stages and return their principal output paths."""
    requested = ordered_stages(stages)
    if not requested:
        raise ValueError("At least one pipeline stage must be selected")

    outputs: dict[str, Path] = {}
    trained_checkpoint: Path | None = None

    for stage in requested:
        print(f"\n=== Pipeline stage: {stage} ===", flush=True)

        if stage == "dataset":
            from dataset_generation_wgs.generate_dataset import generate_dataset

            dataset_path = resolve_path(config, config["dataset"]["output_path"])
            if dataset_path.is_file() and not regenerate_existing:
                print(f"Reusing dataset: {dataset_path}", flush=True)
                outputs[stage] = dataset_path
            else:
                if regenerate_existing:
                    config["dataset"]["overwrite"] = True
                outputs[stage] = generate_dataset(config)

        elif stage == "path":
            from path_matching.generate_trajectories import generate_trajectory_archive

            trajectory_path = resolve_path(
                config, config["path_matching"]["output_path"]
            )
            if trajectory_path.is_file() and not regenerate_existing:
                print(f"Reusing trajectories: {trajectory_path}", flush=True)
                outputs[stage] = trajectory_path
            else:
                outputs[stage] = generate_trajectory_archive(config)

        elif stage == "train":
            from cnn_training.train import train

            trained_checkpoint = train(config)
            outputs[stage] = trained_checkpoint

            # Downstream stages in the same run must use the model just trained.
            config["verification"]["checkpoint_path"] = str(trained_checkpoint)
            config["inference"]["checkpoint_path"] = str(trained_checkpoint)

        elif stage == "verify":
            from cnn_training.verify import verify

            if trained_checkpoint is not None:
                config["verification"]["checkpoint_path"] = str(trained_checkpoint)
            outputs[stage] = verify(config)

        elif stage == "infer":
            from inference_slm.infer_and_export import infer

            if trained_checkpoint is not None:
                config["inference"]["checkpoint_path"] = str(trained_checkpoint)
            outputs[stage] = infer(config, trajectory_index)

    print("\n=== Pipeline complete ===", flush=True)
    for stage, path in outputs.items():
        print(f"{stage}: {path}", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGE_ORDER,
        default=list(DEFAULT_STAGES),
        help="Stages to run; execution always follows dependency order",
    )
    parser.add_argument("--trajectory-index", type=int, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="Override config training.device, for example cuda:0 or cpu",
    )
    parser.add_argument(
        "--regenerate-existing",
        action="store_true",
        help="Regenerate configured dataset and trajectory files instead of reusing them",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.device is not None:
        config["training"]["device"] = args.device
    run_pipeline(
        config,
        args.stages,
        trajectory_index=args.trajectory_index,
        regenerate_existing=args.regenerate_existing,
    )


if __name__ == "__main__":
    main()
