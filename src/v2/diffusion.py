"""Diffusion schedule, losses and DDIM sampling, shared by every model.

The schedule, the continuous draw of s and the STFT term are those of
`ConditionalDDPM` in src/protocol3600.py; tests/test_v2.py checks the agreement.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.v2.config import NOISE_LOSS_WEIGHT, SAMPLING_SEED, STFT_LOSS_WEIGHT

STEPS = 50
RMS_WINDOW, RMS_HOP = 72, 8  # 200 ms, and the stride of z_4


def alpha_bar_table(device='cpu') -> torch.Tensor:
    """alpha_bar[0..T], with alpha_bar[0] = 1."""
    beta = torch.linspace(1e-4 ** 0.5, 0.5 ** 0.5, STEPS).square()
    return torch.cat((torch.ones(1), torch.cumprod(1.0 - beta, dim=0))).to(device)


def draw(count: int, length: int, generator: torch.Generator):
    """t in 1..T, position u inside step t, and epsilon. On the CPU, so every device sees the same."""
    return (torch.randint(1, STEPS + 1, (count,), generator=generator),
            torch.rand(count, generator=generator),
            torch.randn(count, 1, length, generator=generator))


def local_log_rms(d: torch.Tensor) -> torch.Tensor:
    """log RMS of d in 72-sample windows centred on samples 0, 8, 16, ... (the centres of z_4)."""
    half = RMS_WINDOW // 2
    padded = F.pad(d.square(), (half, half - RMS_HOP), mode='reflect')
    return 0.5 * torch.log(F.avg_pool1d(padded, RMS_WINDOW, RMS_HOP) + 1e-6)


def stft_term(x0, xs, s, eps_hat):
    x0_hat = (xs - torch.sqrt((1.0 - s.square()).clamp_min(0)) * eps_hat) / s.clamp_min(1e-6)
    window = torch.hann_window(128, device=x0.device)

    def magnitude(x):
        return torch.stft(x[:, 0], n_fft=128, hop_length=64, window=window, center=True,
                          pad_mode='reflect', return_complex=True).abs()

    predicted, reference = magnitude(x0_hat), magnitude(x0)
    relative = ((predicted - reference).square().mean(dim=(1, 2))
                / reference.square().mean(dim=(1, 2)).clamp_min(1e-6))
    power = s.flatten().square()
    return (power / (1 - power).clamp_min(1e-6)).clamp(max=1) * relative


def losses(network, config, alpha_bar, x0, y, t, u, eps, amp: bool = False):
    """Per-segment (training loss, mean |eps - eps_hat|)."""
    high, low = alpha_bar[t - 1].sqrt(), alpha_bar[t].sqrt()
    s = (low + u * (high - low)).view(-1, 1, 1)
    xs = s * x0 + torch.sqrt((1.0 - s.square()).clamp_min(0)) * eps
    with torch.autocast(x0.device.type, enabled=amp):
        z = network.encode_noise(y)
        eps_hat = network(xs, y, s.flatten(1), z)
        r_hat = network.noise_level(z) if config.noise_loss else None
    eps_hat = eps_hat.float()
    main = (eps_hat - eps).abs().mean(dim=(1, 2))
    total = main
    if config.stft_loss:
        total = total + STFT_LOSS_WEIGHT * stft_term(x0, xs, s, eps_hat)
    if config.noise_loss:
        error = (r_hat.float() - local_log_rms(y - x0)).abs().mean(dim=(1, 2))
        total = total + NOISE_LOSS_WEIGHT * error
    return total, main


def ddim_times(skip_repeats: bool = True) -> list[int]:
    """Increasing quadratic schedule 0..T. Flooring repeats 13 times; a repeat changes nothing."""
    times = [int(STEPS * (j / STEPS) ** 2) for j in range(STEPS + 1)]
    return sorted(set(times)) if skip_repeats else times


def initial_noise(indices, length: int = 3600) -> torch.Tensor:
    """Starting point of each segment. Depends on its index only, not on batching or model."""
    return torch.stack([torch.randn(1, length, generator=torch.Generator().manual_seed(SAMPLING_SEED + int(i)))
                        for i in indices])


@torch.no_grad()
def ddim(network, alpha_bar, y, noise, skip_repeats: bool = True):
    """Deterministic DDIM (eta = 0): 37 network calls, one Noise Encoder call."""
    x, z = noise, network.encode_noise(y)
    times = ddim_times(skip_repeats)
    for now, previous in zip(times[:0:-1], times[-2::-1]):
        at, ap = alpha_bar[now], alpha_bar[previous]
        eps_hat = network(x, y, at.sqrt().expand(len(y), 1), z)
        x0_hat = (x - (1 - at).sqrt() * eps_hat) / at.sqrt().clamp_min(1e-6)
        x = ap.sqrt() * x0_hat + (1 - ap).sqrt() * eps_hat
    return x
