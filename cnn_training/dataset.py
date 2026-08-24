"""Lazy HDF5 dataset compatible with the streamed WGS generator."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class WGSHologramDataset(Dataset):
    required_keys = ("A_input", "phi_input", "A_label", "phi_label")

    def __init__(self, path: str | Path):
        self.path = str(Path(path).resolve())
        self._handle = None
        with h5py.File(self.path, "r") as h5_file:
            missing = [key for key in self.required_keys if key not in h5_file]
            if missing:
                raise KeyError(f"Missing HDF5 arrays: {missing}")
            shapes = {key: tuple(h5_file[key].shape) for key in self.required_keys}
            reference = shapes["A_input"]
            if any(shape != reference for shape in shapes.values()) or len(reference) != 4 or reference[1] != 1:
                raise ValueError(f"Expected matching (N,1,H,W) arrays, found {shapes}")
            self.sample_count = reference[0]
            self.spatial_shape = reference[-2:]

    def __len__(self) -> int:
        return self.sample_count

    def _file(self):
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __getitem__(self, index: int):
        h5_file = self._file()
        inputs = torch.cat(
            [
                torch.from_numpy(np.asarray(h5_file["A_input"][index], dtype=np.float32)),
                torch.from_numpy(np.asarray(h5_file["phi_input"][index], dtype=np.float32)),
            ],
            dim=0,
        )
        labels = torch.cat(
            [
                torch.from_numpy(np.asarray(h5_file["A_label"][index], dtype=np.float32)),
                torch.from_numpy(np.asarray(h5_file["phi_label"][index], dtype=np.float32)),
            ],
            dim=0,
        )
        return inputs, labels

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self):
        self.close()

