"""U-Net for the phase 2 study: one network whose parts are switched by a config.

With every switch off this is the phase 1 `UNet1D`, with the same parameter names.
The switches add, in ablation order: the revised FiLM, the adaptive kernel gate of
NA-HNF, the Noise Encoder on y, the normalization gate, and the auxiliary noise head.
Design: new_architecture.md section 5 and TASK_model_v2.md section 3.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import BridgeBlock, HNFBlock, SelfAttention1D

EMB_DIM = 128
KAPPA = 1000.0  # s lies in [0, 1]; without rescaling most embedding dimensions barely move
GATE_WIDTH = 32
KERNELS = 4
NOISE_CHANNELS = (32, 64, 128, 256)
NORM_GATE_BIAS = (4.0, -4.0)  # sigmoid: 0.982 / 0.018, close to HNF but not saturated


def embed_level(s: torch.Tensor) -> torch.Tensor:
    """Sinusoidal embedding of kappa * s, (B,) -> (B, 128)."""
    half = EMB_DIM // 2
    frequency = torch.exp(torch.arange(half, device=s.device) * -(math.log(10000) / (half - 1)))
    angle = (KAPPA * s).unsqueeze(-1) * frequency
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class FiLM(nn.Module):
    """h * (1 + gamma(s) + gamma_z(t)) + xi(s), without the output SiLU of BridgeBlock."""

    def __init__(self, channels: int, z_channels: int | None):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(EMB_DIM, 2 * channels))  # key film.0, as in BridgeBlock
        self.gamma_z = None
        if z_channels:
            self.gamma_z = nn.Conv1d(z_channels, channels, 1)
            nn.init.zeros_(self.gamma_z.weight)
            nn.init.zeros_(self.gamma_z.bias)

    def forward(self, h, e, z=None):
        gamma, xi = self.film(e).unsqueeze(-1).chunk(2, dim=1)
        scale = 1 + gamma
        if self.gamma_z is not None:
            scale = scale + self.gamma_z(z)
        return h * scale + xi


class Gate(nn.Module):
    """Position-wise control signal from h, the diffusion level and, if given, z_l."""

    def __init__(self, in_channels: int, z_channels: int | None, norm_gate: bool):
        super().__init__()
        self.from_h = nn.Conv1d(in_channels, GATE_WIDTH, 1)
        self.from_z = nn.Conv1d(z_channels, GATE_WIDTH, 1) if z_channels else None
        self.from_s = nn.Linear(EMB_DIM, GATE_WIDTH)
        self.depthwise = nn.Conv1d(GATE_WIDTH, GATE_WIDTH, 9, padding=4, groups=GATE_WIDTH,
                                   padding_mode='reflect')
        bias = (0.0,) * KERNELS + (NORM_GATE_BIAS if norm_gate else ())
        self.out = nn.Conv1d(GATE_WIDTH, len(bias), 1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor(bias))

    def forward(self, h, e, z=None):
        g = self.from_h(h) + self.from_s(e).unsqueeze(-1)
        if self.from_z is not None:
            g = g + self.from_z(z)
        return self.out(self.depthwise(F.silu(g)))


class NAHNFBlock(HNFBlock):
    """HNF whose kernel mixture, and optionally normalization, varies along the signal."""

    def __init__(self, in_channels: int, out_channels: int, z_channels: int | None, norm_gate: bool):
        super().__init__(in_channels, out_channels)
        self.norm_gate = norm_gate
        self.gate = Gate(in_channels, z_channels, norm_gate)

    def forward(self, h, e, z=None):
        g = self.gate(h, e, z)
        a = torch.softmax(g[:, :KERNELS], dim=1)
        u = self.agg_conv(torch.cat([KERNELS * a[:, k:k + 1] * conv(h)
                                     for k, conv in enumerate(self.multi_convs)], dim=1))
        half = u.shape[1] // 2
        if self.norm_gate:
            m = torch.sigmoid(g[:, KERNELS:]).repeat_interleave(half, dim=1)
            v = m * F.instance_norm(u) + (1 - m) * u
        else:
            v = torch.cat([self.half_inst_norm(u[:, :half]), u[:, half:]], dim=1)
        return F.relu(v) + self.residual(h)


class NoiseEncoder(nn.Module):
    """y -> z_1..z_4 at the four U-Net lengths. Independent of the diffusion level."""

    def __init__(self):
        super().__init__()
        c = NOISE_CHANNELS
        self.down = nn.ModuleList([
            nn.Conv1d(i, o, 7, stride=stride, padding=3, padding_mode='reflect')
            for i, o, stride in zip((1, *c[:3]), c, (1, 2, 2, 2))])
        self.context = nn.ModuleList([
            nn.Sequential(nn.Conv1d(c[3], c[3], 15, dilation=d, padding=7 * d, groups=c[3],
                                    padding_mode='reflect'),
                          nn.Conv1d(c[3], c[3], 1))
            for d in (4, 8)])
        self.lateral = nn.ModuleList([nn.Conv1d(k, k, 1) for k in c])
        self.top_down = nn.ModuleList([nn.Conv1d(c[i + 1], c[i], 1) for i in range(3)])
        # Under the PyTorch default the biases outweigh the signal, more so at each layer: z_4 starts
        # as a constant that does not depend on y. This keeps the signal at every level.
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(module.bias)

    def forward(self, y):
        features, x = [], y
        for conv in self.down:
            x = F.silu(conv(x))
            features.append(x)
        for block in self.context:
            x = F.silu(block(x))
        z = [None, None, None, self.lateral[3](x)]
        for i in (2, 1, 0):
            up = F.interpolate(z[i + 1], scale_factor=2, mode='nearest')
            z[i] = self.lateral[i](features[i]) + self.top_down[i](up)
        return tuple(z)


class NAHNFUNet(nn.Module):
    """`config` needs: base, level4, film_fix, kernel_gate, noise_encoder, norm_gate, noise_loss."""

    def __init__(self, config):
        super().__init__()
        if config.kernel_gate and not config.film_fix:
            raise ValueError('The kernel gate uses the embedding of the revised FiLM')
        if (config.noise_encoder or config.norm_gate) and not config.kernel_gate:
            raise ValueError('The Noise Encoder and the normalization gate need the kernel gate')
        if config.noise_loss and not config.noise_encoder:
            raise ValueError('The noise loss needs the Noise Encoder')
        self.film_fix, self.kernel_gate = config.film_fix, config.kernel_gate
        c = (config.base, 2 * config.base, 4 * config.base, config.level4 * config.base)
        z = NOISE_CHANNELS if config.noise_encoder else (None,) * 4

        def block(inside, outside, level):
            if config.kernel_gate:
                return NAHNFBlock(inside, outside, z[level], config.norm_gate)
            return HNFBlock(inside, outside)

        def film(level):
            return FiLM(c[level], z[level]) if config.film_fix else BridgeBlock(c[level], EMB_DIM)

        def down(level):
            return nn.Conv1d(c[level], c[level + 1], 4, stride=2, padding=1)

        def up(level):
            return nn.ConvTranspose1d(c[level + 1], c[level], 4, stride=2, padding=1)

        # Attribute names follow UNet1D, so weights can be exchanged by name.
        self.enc1, self.bridge1, self.down1 = block(2, c[0], 0), film(0), down(0)
        self.enc2, self.bridge2, self.down2 = block(c[1], c[1], 1), film(1), down(1)
        self.enc3, self.bridge3, self.down3 = block(c[2], c[2], 2), film(2), down(2)
        self.enc4, self.bridge4, self.attn = block(c[3], c[3], 3), film(3), SelfAttention1D(c[3])
        self.up4, self.dec4 = up(2), block(2 * c[2], c[2], 2)
        self.up3, self.dec3 = up(1), block(2 * c[1], c[1], 1)
        self.up2, self.dec2 = up(0), block(2 * c[0], c[0], 0)
        self.final = nn.Conv1d(c[0], 1, 1)
        self.noise_encoder = NoiseEncoder() if config.noise_encoder else None
        self.noise_head = nn.Conv1d(NOISE_CHANNELS[3], 1, 1) if config.noise_loss else None

    def encode_noise(self, y):
        """z_1..z_4 of y, or None for models without a Noise Encoder. Call once per segment."""
        return None if self.noise_encoder is None else self.noise_encoder(y)

    def noise_level(self, z):
        """Predicted log local RMS of the noise, (B, 1, L / 8). Training only."""
        return self.noise_head(z[3])

    def forward(self, x, y, s, z=None):
        """x: diffusion state, y: noisy ECG, s: sqrt(alpha_bar) per segment, z: encode_noise(y)."""
        s = s.reshape(-1)
        if z is None:
            z = self.encode_noise(y)
        levels = z if z is not None else (None,) * 4
        e = embed_level(s) if self.film_fix else None

        def block(module, h, level):
            return module(h, e, levels[level]) if self.kernel_gate else module(h)

        def film(module, h, level):
            return module(h, e, levels[level]) if self.film_fix else module(h, s)

        e1 = film(self.bridge1, block(self.enc1, torch.cat([x, y], dim=1), 0), 0)
        e2 = film(self.bridge2, block(self.enc2, self.down1(e1), 1), 1)
        e3 = film(self.bridge3, block(self.enc3, self.down2(e2), 2), 2)
        e4 = film(self.bridge4, block(self.enc4, self.down3(e3), 3), 3)
        h = block(self.dec4, torch.cat([self.up4(self.attn(e4)), e3], dim=1), 2)
        h = block(self.dec3, torch.cat([self.up3(h), e2], dim=1), 1)
        h = block(self.dec2, torch.cat([self.up2(h), e1], dim=1), 0)
        return self.final(h)
