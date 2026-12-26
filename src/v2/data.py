"""Dataset v2 in memory, one object per split."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.protocol3600 import bundle_version, load_bundle
from src.v2.config import DATA_SHA256


@dataclass
class Split:
    clean: np.ndarray  # (N, 1, 3600) float32, mV
    noisy: np.ndarray
    record_id: np.ndarray
    channel: np.ndarray
    start_360hz: np.ndarray
    is_tile: np.ndarray
    q: np.ndarray

    def __len__(self) -> int:
        return len(self.clean)

    def take(self, rows) -> 'Split':
        return Split(**{name: getattr(self, name)[rows] for name in self.__dataclass_fields__})

    def batch(self, rows, device='cpu'):
        """x0 and y divided by max|y| of each segment (as in ECGPairs), and that scale."""
        noisy = self.noisy[rows]
        scale = np.maximum(np.abs(noisy).max(axis=(1, 2), keepdims=True), 1e-8)
        return (torch.from_numpy(self.clean[rows] / scale).to(device),
                torch.from_numpy(noisy / scale).to(device), scale)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def load_data(path: str | Path, splits) -> dict[str, Split]:
    """Load splits of the one dataset file all models must share."""
    found = file_sha256(path)
    if found != DATA_SHA256:
        raise ValueError(f'{path} is not the agreed dataset v2: SHA-256 {found}, expected {DATA_SHA256}')
    if bundle_version(path) != 2:
        raise ValueError(f'{path}: noise_version is not 2')
    pairs = load_bundle(path, splits)  # also checks counts and record lists
    result = {}
    with np.load(path, allow_pickle=False) as source:
        for split, (clean, noisy, records) in pairs.items():
            result[split] = Split(clean, noisy, records, *(source[f'{key}_{split}'] for key in
                                                          ('channel', 'start_360hz', 'is_tile', 'q')))
    return result
