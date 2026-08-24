"""Train the hologram CNN with deterministic validation and resume support."""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from cnn_training.dataset import WGSHologramDataset
from cnn_training.losses import focal_plane_loss
from cnn_training.model import HologramCNN
from common.config import load_config, resolve_path, select_device


METRICS = ("total_loss", "A_loss", "phi_loss", "amplitude_mae", "circular_phase_mae")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_history(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(config: dict) -> Path:
    training = config["training"]
    loss_config = config["loss"]
    device = select_device(config)
    seed = int(training["seed"])
    seed_everything(seed)

    data_path = resolve_path(config, training["data_path"])
    output_dir = resolve_path(config, training["output_dir"])
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best_cnn.pt"
    dataset = WGSHologramDataset(data_path)

    resume_payload = None
    if bool(training["resume"]) and latest_path.is_file():
        resume_payload = torch.load(latest_path, map_location="cpu", weights_only=True)
    if resume_payload and "train_indices" in resume_payload:
        train_indices = torch.as_tensor(resume_payload["train_indices"], dtype=torch.long)
        validation_indices = torch.as_tensor(resume_payload["validation_indices"], dtype=torch.long)
    else:
        permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
        validation_count = max(1, min(len(dataset) - 1, int(round(len(dataset) * float(training["validation_fraction"])))))
        validation_indices = permutation[:validation_count]
        train_indices = permutation[validation_count:]

    loader_kwargs = {
        "batch_size": int(training["batch_size"]),
        "num_workers": int(training["num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_kwargs,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices.tolist()), shuffle=False, **loader_kwargs
    )

    epochs = int(training["epochs"])
    model = HologramCNN().to(device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    amp_enabled = bool(training["use_amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history, best_validation, start_epoch = [], float("inf"), 1

    if resume_payload:
        model.load_state_dict(resume_payload["model_state"])
        optimizer.load_state_dict(resume_payload["optimizer_state"])
        scheduler.load_state_dict(resume_payload["scheduler_state"])
        if amp_enabled and resume_payload.get("scaler_state"):
            scaler.load_state_dict(resume_payload["scaler_state"])
        history = list(resume_payload.get("history", []))
        best_validation = float(resume_payload.get("best_validation_loss", float("inf")))
        start_epoch = int(resume_payload["epoch"]) + 1

    def run_epoch(loader: DataLoader, training_mode: bool):
        model.train(training_mode)
        totals = {name: 0.0 for name in METRICS}
        seen = 0
        started = time.perf_counter()
        gradient_context = torch.enable_grad() if training_mode else torch.no_grad()
        with gradient_context:
            for inputs, labels in loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if training_mode:
                    optimizer.zero_grad(set_to_none=True)
                autocast = torch.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext()
                with autocast:
                    prediction = model(inputs)
                    terms = focal_plane_loss(
                        prediction,
                        labels,
                        inputs[:, 0:1],
                        definition=str(loss_config["definition"]),
                        mask_radius=int(loss_config["mask_radius"]),
                        phase_mask_radius=int(loss_config["phase_mask_radius"]),
                        amplitude_weight=float(loss_config["amplitude_weight"]),
                        global_amplitude_weight=float(loss_config["global_amplitude_weight"]),
                        unwrapped_phase_weight=float(loss_config["unwrapped_phase_weight"]),
                        local_wrapped_phase_weight=float(loss_config["local_wrapped_phase_weight"]),
                        global_wrapped_phase_weight=float(loss_config["global_wrapped_phase_weight"]),
                    )
                if training_mode:
                    scaler.scale(terms["total_loss"]).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                batch_size = inputs.shape[0]
                seen += batch_size
                for name in METRICS:
                    totals[name] += float(terms[name].detach()) * batch_size
        return {name: value / seen for name, value in totals.items()}, time.perf_counter() - started

    for epoch in range(start_epoch, epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics, train_seconds = run_epoch(train_loader, True)
        validation_metrics, validation_seconds = run_epoch(validation_loader, False)
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            **{f"train_{name}": value for name, value in train_metrics.items()},
            **{f"validation_{name}": value for name, value in validation_metrics.items()},
        }
        history.append(row)
        improved = validation_metrics["total_loss"] < best_validation
        if improved:
            best_validation = validation_metrics["total_loss"]
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_validation_loss": best_validation,
            "history": history,
            "train_indices": train_indices.tolist(),
            "validation_indices": validation_indices.tolist(),
            "data_path": str(data_path),
            "loss_config": dict(loss_config),
            "training_config": {key: value for key, value in training.items()},
        }
        atomic_save(payload, latest_path)
        if improved:
            atomic_save(payload, best_path)
        write_history(output_dir / "training_history.csv", history)
        print(
            f"Epoch {epoch:03d}/{epochs} | train={train_metrics['total_loss']:.6f} | "
            f"validation={validation_metrics['total_loss']:.6f} | "
            f"{train_seconds + validation_seconds:.2f}s" + (" | best" if improved else ""),
            flush=True,
        )
    dataset.close()
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["training"]["device"] = args.device
    print(f"Best checkpoint: {train(config)}")


if __name__ == "__main__":
    main()

