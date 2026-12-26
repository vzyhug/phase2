"""DDIM reconstruction of one split with EMA weights, saved with per-window metrics."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.protocol3600 import metrics
from src.v2.config import build_network, run_name
from src.v2.data import Split
from src.v2.diffusion import alpha_bar_table, ddim, initial_noise
from src.v2.train import load


def load_ema(checkpoint: str | Path, device):
    state = load(checkpoint)
    network = build_network(state['meta']['model'])
    network.load_state_dict(state['ema'])
    return network.to(device).eval().requires_grad_(False), state


def reconstruct(network, data: Split, indices, batch_size: int, device, report=None) -> np.ndarray:
    """Predictions in mV. `indices` are the rows in the full split; they seed the initial noise."""
    alpha_bar = alpha_bar_table(device)
    result = np.empty_like(data.noisy)
    for start in range(0, len(data), batch_size):
        rows = slice(start, start + batch_size)
        _, y, scale = data.batch(rows, device)
        noise = initial_noise(indices[rows], y.shape[-1]).to(device)
        result[rows] = ddim(network, alpha_bar, y, noise).cpu().numpy() * scale
        if report:
            report(min(start + batch_size, len(data)), len(data))
    return result


def record_mean(rows: list[dict], names) -> dict:
    """Mean within each record, then mean over records."""
    groups = {}
    for row in rows:
        groups.setdefault(row['record_id'], []).append([row[name] for name in names])
    means = np.array([np.mean(group, axis=0) for group in groups.values()])
    return dict(zip(names, means.mean(axis=0).tolist()))


def evaluate(checkpoint: str | Path, data: Split, split: str, out: str | Path, batch_size: int = 16,
             device: str | None = None) -> dict:
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    network, state = load_ema(checkpoint, device)
    meta, indices = state['meta'], np.arange(len(data))
    print(f'{meta["model"]} seed {meta["seed"]}, EMA {meta["ema_decay"]:g}, epoch {state["epoch"]}, {split}: {len(data)} windows', flush=True)

    def report(done, total):
        if done == total or (done // batch_size) % 20 == 0:
            print(f'  {done}/{total}', flush=True)

    prediction = reconstruct(network, data, indices, batch_size, device, report)
    rows = []
    for i in indices:
        rows.append({'index': int(i), 'record_id': str(data.record_id[i]), 'channel': int(data.channel[i]),
                     'start_360hz': int(data.start_360hz[i]), 'is_tile': int(data.is_tile[i]),
                     'q': float(data.q[i]), **metrics(data.clean[i], data.noisy[i], prediction[i])})
    names = [name for name in rows[0] if name not in
             ('index', 'record_id', 'channel', 'start_360hz', 'is_tile', 'q')]
    summary = {'checkpoint_epoch': state['epoch'], 'split': split, 'meta': meta,
               'records': len({row['record_id'] for row in rows}),
               'tiles': record_mean([row for row in rows if row['is_tile']], names),
               'all_windows': record_mean(rows, names)}

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f'{run_name(meta["model"], meta["seed"], meta["ema_decay"])}_{split}'
    np.savez(out / f'{stem}_predictions.npz', prediction=prediction, index=indices,
             **{key: getattr(data, key) for key in ('record_id', 'channel', 'start_360hz', 'is_tile', 'q')},
             meta=json.dumps(meta))
    with open(out / f'{stem}_windows.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / f'{stem}_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'{"":14s}{"consecutive windows":>22s}{"all windows":>14s}   (mean per record, then over '
          f'{summary["records"]} records)')
    for name in names:
        print(f'{name:14s}{summary["tiles"][name]:22.4f}{summary["all_windows"][name]:14.4f}')
    return summary
