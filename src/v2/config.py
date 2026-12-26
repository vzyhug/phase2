"""Model configurations and the training settings shared by all of them."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

DATA_NAME = 'qtdb_patient_split_3600_v2.npz'
DATA_SHA256 = '0853d1191e6385f15bed677cbfcc2903be2508b748cecaaf71f299f01878f031'
TRAIN_SEEDS = (1234, 2345, 3456)

BATCH_SIZE = 96
LEARNING_RATE = 1e-4
GRADIENT_CLIP = 1.0
EMA_DECAY = 0.9  # default of --ema-decay; every compared model must use the same value
NOISE_LOSS_WEIGHT = 0.1
STFT_LOSS_WEIGHT = 0.1
SAMPLING_SEED = 2024          # + segment index: initial DDIM noise
VALIDATION_SEED = 10_000_000  # + segment index: fixed t, s and epsilon of the validation loss


@dataclass(frozen=True)
class ModelConfig:
    name: str
    parameters: int  # expected count, checked whenever the model is built
    base: int = 80
    level4: int = 4  # channels of level 4 as a multiple of base
    film_fix: bool = False
    kernel_gate: bool = False
    noise_encoder: bool = False  # z_l in the gates and in FiLM
    norm_gate: bool = False
    noise_loss: bool = False
    stft_loss: bool = False


MODELS = {config.name: config for config in (
    ModelConfig('U4', 11_506_721, level4=8, stft_loss=True),
    ModelConfig('M0', 11_506_721, level4=8),
    ModelConfig('M1', 6_609_121),
    ModelConfig('M2', 6_609_121, film_fix=True),
    ModelConfig('M3', 7_971_217, base=88, film_fix=True),
    ModelConfig('M4', 6_702_909, film_fix=True, kernel_gate=True),
    ModelConfig('M5', 7_434_509, film_fix=True, kernel_gate=True, noise_encoder=True),
    ModelConfig('M6', 7_434_971, film_fix=True, kernel_gate=True, noise_encoder=True, norm_gate=True),
    ModelConfig('M7', 7_435_228, film_fix=True, kernel_gate=True, noise_encoder=True, norm_gate=True,
                noise_loss=True),
)}


def build_network(name: str):
    from src.models.na_hnf import NAHNFUNet
    config = MODELS[name]
    network = NAHNFUNet(config)
    count = sum(p.numel() for p in network.parameters())
    if count != config.parameters:
        raise RuntimeError(f'{name}: {count} parameters, the design has {config.parameters}')
    return network


def run_name(model: str, seed: int, ema_decay: float = EMA_DECAY) -> str:
    """Folder and file name of a run. A non-default EMA decay is part of it, so runs never mix."""
    return f'{model}_seed{seed}' + ('' if ema_decay == EMA_DECAY else f'_ema{ema_decay:g}')


ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ('run_v2.py', 'src/__init__.py', 'src/protocol3600.py', 'src/models/__init__.py',
                'src/models/unet_1d.py', 'src/models/na_hnf.py', 'src/models/blocks/__init__.py',
                'src/models/blocks/attention_1d.py', 'src/models/blocks/bridge_block.py',
                'src/models/blocks/hnf_block.py', 'src/v2/__init__.py', 'src/v2/config.py',
                'src/v2/data.py', 'src/v2/diffusion.py', 'src/v2/train.py', 'src/v2/evaluate.py')


def source_sha256() -> str:
    """One hash of every file the v2 commands run, whatever their line endings."""
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update(name.encode() + b'\0' + (ROOT / name).read_bytes().replace(b'\r\n', b'\n') + b'\0')
    return digest.hexdigest()
