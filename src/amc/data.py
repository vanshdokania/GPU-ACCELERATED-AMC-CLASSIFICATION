from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


@dataclass
class DatasetBundle:
    x_train: np.ndarray
    x_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    class_names: List[str]


def _normalize_per_example(iq: np.ndarray) -> np.ndarray:
    # Normalize each sample independently for stable spectrogram intensity.
    power = np.sqrt(np.mean(np.square(iq), axis=(1, 2), keepdims=True) + 1e-8)
    return iq / power


def load_radioml_2016_pickle(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with path.open("rb") as f:
        raw: Dict[Tuple[str, int], np.ndarray] = pickle.load(f, encoding="latin1")

    mods = sorted({k[0] for k in raw.keys()})
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for mod_idx, mod in enumerate(mods):
        for (m, _snr), arr in raw.items():
            if m != mod:
                continue
            x_parts.append(arr.astype(np.float32))
            y_parts.append(np.full(arr.shape[0], mod_idx, dtype=np.int64))

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    # Handle both common layouts:
    # - [N, 128, 2] from standard RadioML pickle dumps
    # - [N, 2, 128] from custom/synthetic generators
    if x.ndim != 3:
        raise ValueError(f"Expected 3D IQ tensor, got shape {x.shape}")
    if x.shape[1] == 2:
        pass  # already [N, 2, T]
    elif x.shape[2] == 2:
        x = np.transpose(x, (0, 2, 1))  # [N, T, 2] -> [N, 2, T]
    else:
        raise ValueError(f"Could not infer IQ channel axis from shape {x.shape}")

    x = _normalize_per_example(x)
    return x, y, mods


def load_radioml_2018_h5(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with h5py.File(path, "r") as h5:
        x = np.array(h5["X"], dtype=np.float32)  # [N, 1024, 2]
        y_oh = np.array(h5["Y"], dtype=np.float32)
        classes_raw = h5.get("classes")
        if classes_raw is None:
            class_names = [f"class_{i}" for i in range(y_oh.shape[1])]
        else:
            class_names = [
                c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in classes_raw[:]
            ]

    y = np.argmax(y_oh, axis=1).astype(np.int64)
    x = np.transpose(x, (0, 2, 1))
    x = _normalize_per_example(x)
    return x, y, class_names


def build_dataset_bundle(
    x: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    val_size: float = 0.2,
    seed: int = 42,
) -> DatasetBundle:
    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=val_size,
        random_state=seed,
        stratify=y,
    )
    return DatasetBundle(
        x_train=x_train,
        x_val=x_val,
        y_train=y_train,
        y_val=y_val,
        class_names=class_names,
    )


class SpectrogramDataset(Dataset):
    def __init__(self, x_spec: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x_spec, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def make_dataloaders(
    x_train_spec: np.ndarray,
    y_train: np.ndarray,
    x_val_spec: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 64,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = SpectrogramDataset(x_train_spec, y_train)
    val_ds = SpectrogramDataset(x_val_spec, y_val)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader

