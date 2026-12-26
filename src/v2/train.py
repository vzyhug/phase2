"""Training loop with exact resume. Identical for every model except the loss terms."""
from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.v2.config import (BATCH_SIZE, DATA_SHA256, EMA_DECAY, GRADIENT_CLIP, LEARNING_RATE, MODELS,
                           VALIDATION_SEED, build_network, source_sha256)
from src.v2.data import Split
from src.v2.diffusion import alpha_bar_table, draw, losses

LOG_FIELDS = ('model', 'seed', 'epoch', 'train_loss', 'train_eps_l1', 'val_eps_l1_ema', 'best_val', 'seconds')
# A checkpoint may only be continued by a run that agrees on these.
FIXED = ('model', 'flags', 'seed', 'data_sha256', 'batch_size', 'learning_rate', 'gradient_clip',
         'ema_decay', 'amp', 'train_segments')


def validation_draws(count: int, length: int):
    """Fixed t, u and epsilon per validation segment: the same for every model and training seed."""
    parts = [draw(1, length, torch.Generator().manual_seed(VALIDATION_SEED + i)) for i in range(count)]
    return tuple(torch.cat(column) for column in zip(*parts))


@torch.no_grad()
def validation_loss(network, config, alpha_bar, data: Split, draws, micro_batch: int) -> float:
    """Mean |eps - eps_hat| in full precision; no STFT or noise term, so models are comparable."""
    device, total = alpha_bar.device, 0.0
    for start in range(0, len(data), micro_batch):
        rows = slice(start, start + micro_batch)
        x0, y, _ = data.batch(rows, device)
        _, main = losses(network, config, alpha_bar, x0, y, *(d[rows].to(device) for d in draws))
        total += float(main.double().sum())
    return total / len(data)


def save(content: dict, path: Path) -> None:
    part = path.with_suffix('.part')
    torch.save(content, part)
    os.replace(part, path)  # a killed session never leaves a half-written checkpoint


def load(path: str | Path) -> dict:
    return torch.load(path, map_location='cpu', weights_only=True)


def write_log(out: Path, history: list[dict], meta: dict) -> None:
    with open(out / 'log.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, LOG_FIELDS)
        writer.writeheader()
        writer.writerows(history)
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


def train(model: str, seed: int, data: dict[str, Split], out: str | Path, epochs: int = 100,
          micro_batch: int = 16, device: str | None = None, amp: bool = False, resume: bool = False,
          max_hours: float | None = None, ema_decay: float = EMA_DECAY) -> dict:
    """Train up to `epochs` in total. Returns the content of the last checkpoint."""
    began = time.monotonic()
    config, out = MODELS[model], Path(out)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if amp and device.type != 'cuda':
        raise ValueError('--amp needs a CUDA device')
    if not 1 <= micro_batch <= BATCH_SIZE:
        raise ValueError(f'The micro-batch must be between 1 and {BATCH_SIZE}')
    if not 0 <= ema_decay < 1:
        raise ValueError('The EMA decay must be at least 0 and below 1')
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / 'last.pth'
    if last_path.exists() and not resume:
        raise FileExistsError(f'{last_path} exists; pass --resume to continue it, or choose another --out')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.manual_seed(seed)
    network = build_network(model).to(device)
    ema = copy.deepcopy(network).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    alpha_bar = alpha_bar_table(device)
    generator = torch.Generator().manual_seed(seed)  # shuffling, t, u and epsilon
    train_data, val_data = data['train'], data['val']
    count, length = len(train_data), train_data.clean.shape[-1]
    meta = {'model': model, 'flags': asdict(config), 'seed': seed, 'parameters': config.parameters,
            'data_sha256': DATA_SHA256, 'source_sha256': source_sha256(), 'train_segments': count,
            'batch_size': BATCH_SIZE, 'micro_batch': micro_batch, 'learning_rate': LEARNING_RATE,
            'gradient_clip': GRADIENT_CLIP, 'ema_decay': ema_decay, 'amp': amp, 'epochs': epochs,
            'torch': str(torch.__version__),
            'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}
    history, best, done, state = [], float('inf'), 0, None

    if last_path.exists():
        state = load(last_path)
        different = [key for key in FIXED if state['meta'][key] != meta[key]]
        if different:
            raise ValueError(f'{last_path} belongs to another run; it differs in {", ".join(different)}')
        if state['meta']['source_sha256'] != meta['source_sha256']:
            print('WARNING: the source code changed since this checkpoint was written', flush=True)
        network.load_state_dict(state['network'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        generator.set_state(state['generator'])
        history, best, done = state['history'], state['best_val'], state['epoch']
        print(f'Resumed {model} seed {seed} after epoch {done}', flush=True)

    draws = validation_draws(len(val_data), length)
    for epoch in range(done + 1, epochs + 1):
        epoch_began = time.monotonic()
        network.train()
        sums = torch.zeros(2, dtype=torch.float64, device=device)
        order = torch.randperm(count, generator=generator)
        for start in range(0, count, BATCH_SIZE):
            rows = order[start:start + BATCH_SIZE].numpy()
            noise = draw(len(rows), length, generator)
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(rows), micro_batch):
                x0, y, _ = train_data.batch(rows[i:i + micro_batch], device)
                total, main = losses(network, config, alpha_bar, x0, y,
                                     *(d[i:i + micro_batch].to(device) for d in noise), amp=amp)
                # Mean over the whole batch, so the micro-batch size does not change the gradient.
                scaler.scale(total.sum() / len(rows)).backward()
                sums += torch.stack((total.detach().double().sum(), main.detach().double().sum()))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), network.parameters()):
                    target.lerp_(source, 1 - ema_decay)
        train_loss, train_main = (sums / count).tolist()
        value = validation_loss(ema, config, alpha_bar, val_data, draws, micro_batch)
        if not all(map(torch.isfinite, torch.tensor([train_loss, value]))):
            raise FloatingPointError(f'Epoch {epoch}: loss is not finite; last.pth still holds epoch {epoch - 1}')
        improved, best = value < best, min(best, value)
        seconds = time.monotonic() - epoch_began
        history.append(dict(zip(LOG_FIELDS, (model, seed, epoch, train_loss, train_main, value, best,
                                             round(seconds, 1)))))
        if improved:
            save({'meta': meta, 'epoch': epoch, 'val_eps_l1_ema': value, 'ema': ema.state_dict()},
                 out / 'best.pth')
        state = {'meta': meta, 'epoch': epoch, 'best_val': best, 'history': history,
                 'network': network.state_dict(), 'ema': ema.state_dict(),
                 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                 'generator': generator.get_state()}
        save(state, last_path)
        write_log(out, history, meta)
        print(f'{model} seed {seed} epoch {epoch}/{epochs}: train {train_loss:.5f} '
              f'(eps {train_main:.5f}), val {value:.5f}{" *" if improved else ""}, {seconds:.0f} s', flush=True)
        used = (time.monotonic() - began) / 3600
        if max_hours and epoch < epochs and used + 1.1 * seconds / 3600 > max_hours:
            print(f'Stopped after epoch {epoch}: the next one may not fit in {max_hours} h. '
                  'Run again with --resume.', flush=True)
            break
    return state
