"""Phase 2 study on dataset v2: check, train and evaluate U4 and M0-M7.

  python run_v2.py check --data data/v2/qtdb_patient_split_3600_v2.npz
  python run_v2.py train --model M5 --seed 1234 --data ... --out runs/M5_seed1234 --resume
  python run_v2.py eval --checkpoint runs/M5_seed1234/best.pth --data ... --out runs/M5_seed1234

Evaluation uses the validation split. The test split needs --split test --confirm-test
and is meant to be opened once, after the final model has been chosen.
"""
import argparse
from pathlib import Path

import torch

from src.v2.config import DATA_NAME, EMA_DECAY, MODELS, TRAIN_SEEDS, build_network, run_name, source_sha256

DATA = Path('data/v2') / DATA_NAME


def check(args):
    """Parameter counts, output shapes and the equalities that must hold at initialisation."""
    print(f'source {source_sha256()}\ntorch {torch.__version__}, '
          f'{torch.cuda.get_device_name() if torch.cuda.is_available() else "no CUDA device"}')
    torch.manual_seed(0)
    x, y, s = torch.randn(2, 1, 3600), torch.randn(2, 1, 3600), torch.tensor([[0.2], [0.9]])
    networks = {name: build_network(name).eval() for name in MODELS}  # raises on a wrong count
    for name, network in networks.items():
        with torch.no_grad():
            shape = tuple(network(x, y, s).shape)
        if shape != (2, 1, 3600):
            raise RuntimeError(f'{name}: output {shape}')
        print(f'{name}: {MODELS[name].parameters:>10,} parameters, output {shape}')
    from src.models.unet_1d import UNet1D
    networks['UNet1D'] = UNet1D().eval()
    for name, reference in (('M0', 'UNet1D'), ('M4', 'M2'), ('M5', 'M4')):
        networks[name].load_state_dict(networks[reference].state_dict(), strict=False)
        with torch.no_grad():
            difference = float((networks[name](x, y, s) - networks[reference](x, y, s)).abs().max())
        print(f'{name} against {reference} with shared weights: largest difference {difference:.1e}')
        if difference > 1e-5:
            raise RuntimeError(f'{name} does not start equal to {reference}')
    if args.data:
        from src.v2.data import load_data
        for split, data in load_data(args.data, ('train', 'val', 'test')).items():
            print(f'{split}: {len(data)} segments, {len(set(data.record_id))} records')
    print('CHECK PASSED')


def train(args):
    from src.v2.data import load_data
    from src.v2.train import train as run
    run(args.model, args.seed, load_data(args.data, ('train', 'val')), args.out or
        Path('runs') / run_name(args.model, args.seed, args.ema_decay), args.epochs, args.micro_batch, args.device,
        args.amp, args.resume, args.max_hours, args.ema_decay)


def evaluate(args):
    if args.split == 'test' and not args.confirm_test:
        raise SystemExit('The test split is locked until the final model is chosen. '
                         'Add --confirm-test if that is the case.')
    from src.v2.data import load_data
    from src.v2.evaluate import evaluate as run
    run(args.checkpoint, load_data(args.data, (args.split,))[args.split], args.split,
        args.out or args.checkpoint.parent, args.batch_size, args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('check', help='verify the models, and the dataset if --data is given')
    p.add_argument('--data', type=Path)
    p.set_defaults(run=check)

    p = commands.add_parser('train')
    p.add_argument('--model', choices=list(MODELS), required=True)
    p.add_argument('--seed', type=int, default=TRAIN_SEEDS[0], help=f'study seeds: {TRAIN_SEEDS}')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, help='default: runs/MODEL_seedSEED, plus _emaDECAY if not the default decay')
    p.add_argument('--epochs', type=int, default=100, help='total, including epochs already done')
    p.add_argument('--micro-batch', type=int, default=16, help='segments per backward pass; the batch stays 96')
    p.add_argument('--ema-decay', type=float, default=EMA_DECAY,
                   help='default %(default)s; must be the same for every compared model')
    p.add_argument('--device')
    p.add_argument('--amp', action='store_true', help='mixed precision (CUDA); recorded in the checkpoint')
    p.add_argument('--resume', action='store_true', help='continue OUT/last.pth if it exists')
    p.add_argument('--max-hours', type=float, help='stop after an epoch when the next may not fit')
    p.set_defaults(run=train)

    p = commands.add_parser('eval')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path, help='default: folder of the checkpoint')
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--confirm-test', action='store_true')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device')
    p.set_defaults(run=evaluate)

    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
