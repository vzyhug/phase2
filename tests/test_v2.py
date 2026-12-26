"""Checks required by TASK_model_v2.md section 8. CPU only, a few minutes in total.

  python -X utf8 -m pytest tests/test_v2.py -s
"""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.blocks import BridgeBlock  # noqa: E402
from src.models.na_hnf import NAHNFBlock, NoiseEncoder  # noqa: E402
from src.models.unet_1d import UNet1D  # noqa: E402
from src.protocol3600 import ConditionalDDPM, ECGPairs  # noqa: E402
from src.v2 import train as training  # noqa: E402
from src.v2.config import DATA_NAME, MODELS, build_network, run_name  # noqa: E402
from src.v2.data import Split  # noqa: E402
from src.v2.diffusion import (alpha_bar_table, ddim, ddim_times, draw, initial_noise, local_log_rms,  # noqa: E402
                              losses)
from src.v2.evaluate import evaluate, reconstruct, record_mean  # noqa: E402

DATA = ROOT / 'data' / 'v2' / DATA_NAME
ALPHA_BAR = alpha_bar_table()


@pytest.fixture(scope='session')
def val():
    """A few validation segments with weak to strong noise."""
    with np.load(DATA) as source:
        q = source['q_val']
        rows = np.array([np.argmin(np.abs(q - level)) for level in (0.3, 0.8, 1.2, 1.9, 0.5, 1.6)])
        return Split(*(source[f'{key}_val'][rows] for key in
                       ('clean', 'noisy', 'record_id', 'channel', 'start_360hz', 'is_tile', 'q')))


def fresh(name, seed=0):
    torch.manual_seed(seed)
    return build_network(name)


def fit(name, data, steps, rate=1e-3):
    """Plain Adam steps on all of `data`, with new t, u, epsilon each step."""
    network, config = fresh(name), MODELS[name]
    optimizer = torch.optim.Adam(network.parameters(), lr=rate)
    generator = torch.Generator().manual_seed(1)
    x0, y, _ = data.batch(slice(None))
    for _ in range(steps):
        optimizer.zero_grad()
        losses(network, config, ALPHA_BAR, x0, y, *draw(len(x0), x0.shape[-1], generator))[0].mean().backward()
        optimizer.step()
    return network


@pytest.fixture(scope='session')
def fitted(val):
    """Each requested model after a few updates, so that no zero-initialised layer is still zero."""
    cache = {}
    return lambda name: cache.setdefault(name, fit(name, val.take(slice(0, 2)), 4))


# 1 ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', MODELS)
def test_01_parameters_and_shape(name):
    network = fresh(name)
    assert sum(p.numel() for p in network.parameters()) == MODELS[name].parameters
    x = torch.randn(1, 1, 3600)
    with torch.no_grad():
        assert network(x, x, torch.tensor([[0.5]])).shape == (1, 1, 3600)


# 2 ---------------------------------------------------------------------------------------------

def test_02_equal_at_initialisation(val):
    _, y, _ = val.batch(slice(0, 3))
    x, s = initial_noise(range(3)), torch.tensor([[0.05], [0.5], [0.99]])
    torch.manual_seed(0)
    networks = {'UNet1D': UNet1D()} | {name: fresh(name) for name in ('M0', 'M2', 'M4', 'M5', 'M6')}

    def outputs(name, reference):
        networks[name].load_state_dict(networks[reference].state_dict(), strict=False)
        with torch.no_grad():
            return networks[name](x, y, s), networks[reference](x, y, s)

    assert set(networks['M0'].state_dict()) == set(networks['UNet1D'].state_dict())
    for name, reference in (('M0', 'UNet1D'), ('M4', 'M2'), ('M5', 'M4')):
        a, b = outputs(name, reference)
        print(f'\n{name} against {reference}: {float((a - b).abs().max()):.1e}', end='')
        assert (a - b).abs().max() <= 1e-5
    m5 = {k: v for k, v in networks['M5'].state_dict().items() if '.gate.out.' not in k}  # 4 against 6 outputs
    networks['M6'].load_state_dict(m5, strict=False)
    with torch.no_grad():
        a, b = networks['M6'](x, y, s), networks['M5'](x, y, s)
    print(f'\nM6 against M5: relative RMS difference {float((a - b).norm() / b.norm()):.3f}')


def test_02_embedding_matches_bridge_block():
    from src.models.na_hnf import KAPPA, embed_level
    s = torch.rand(5)
    assert torch.equal(embed_level(s), BridgeBlock(4).sinusoidal_embedding(KAPPA * s))


def test_noise_encoder_starts_with_a_signal():
    """std of z over segments and time against mean |z|. PyTorch's default init gives 0.0008 at z_4."""
    with np.load(DATA) as source:
        noisy = source['noisy_val'][::80]  # 63 segments of every validation record
    y = torch.from_numpy(noisy / np.abs(noisy).max(axis=(1, 2), keepdims=True))
    ratios = []
    for seed in range(8):
        torch.manual_seed(seed)
        encoder = NoiseEncoder()
        with torch.no_grad():
            ratios.append([float(z.std(dim=(0, 2)).mean() / z.abs().mean()) for z in encoder(y)])
    ratios = np.array(ratios)
    print('\nstd / mean|z| for z_1..z_4: mean', ratios.mean(0).round(2), 'smallest', ratios.min(0).round(2))
    assert ratios.min() > 0.5


def test_he_init_is_limited_to_the_noise_encoder():
    network = fresh('M7')
    assert all(not p.any() for key, p in network.noise_encoder.named_parameters() if key.endswith('bias'))
    kept = [m.gate.from_z.bias for m in network.modules() if isinstance(m, NAHNFBlock)] + [network.noise_head.bias]
    assert len(kept) == 8 and all(p.any() for p in kept)  # still the PyTorch default
    for bridge in (network.bridge1, network.bridge2, network.bridge3, network.bridge4):
        assert not bridge.gamma_z.weight.any() and not bridge.gamma_z.bias.any()


# 3, 4 ------------------------------------------------------------------------------------------

def test_03_ddim_37_calls(val, fitted):
    old = ConditionalDDPM()
    tau = [int(np.floor(50 * (j / 50) ** 2)) for j in range(51)]
    assert ddim_times(False) == tau and len(ddim_times()) - 1 == 37
    assert torch.equal(old.alpha_bar, ALPHA_BAR)
    # In float64: a barely trained network gives outputs near 30, where float32 rounding alone reaches 1e-5.
    old, alpha_bar = old.double(), ALPHA_BAR.double()
    y, noise = val.batch([3])[1].double(), initial_noise([3]).double()
    for name in ('U4', 'M7'):
        network = copy.deepcopy(fitted(name)).double()
        calls = {'network': 0, 'encoder': 0}
        network.register_forward_hook(lambda *_: calls.__setitem__('network', calls['network'] + 1))
        if network.noise_encoder is not None:
            network.noise_encoder.register_forward_hook(
                lambda *_: calls.__setitem__('encoder', calls['encoder'] + 1))
        short = ddim(network, alpha_bar, y, noise)
        assert calls == {'network': 37, 'encoder': int(name == 'M7')}
        counted = dict(calls)
        if name == 'U4':
            old.net.load_state_dict(network.state_dict())
            full = old.ddim(y, initial_noise=noise)
        else:
            full = ddim(network, alpha_bar, y, noise, skip_repeats=False)
        print(f'\n{name}: 37 against 50 steps {float((short - full).abs().max()):.1e}, calls {counted}', end='')
        assert (short - full).abs().max() <= 1e-9


def test_04_sampling_does_not_depend_on_batching(val, fitted):
    network, data = fitted('M7'), val.take(slice(0, 4))
    scale = np.abs(data.noisy).max(axis=(1, 2), keepdims=True)
    together = reconstruct(network, data, np.arange(4), 4, 'cpu') / scale
    alone = reconstruct(network, data, np.arange(4), 1, 'cpu') / scale
    print(f'\nbatch 4 against batch 1: {np.abs(together - alone).max():.1e}')
    assert np.abs(together - alone).max() <= 1e-4
    assert torch.equal(initial_noise([7]), initial_noise([3, 7])[1:])


# 5, 6 ------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', MODELS)
def test_05_every_parameter_gets_a_gradient(name, val, fitted):
    network = copy.deepcopy(fitted(name))
    network.zero_grad()
    x0, y, _ = val.batch(slice(0, 2))
    noise = draw(2, 3600, torch.Generator().manual_seed(5))
    losses(network, MODELS[name], ALPHA_BAR, x0, y, *noise)[0].mean().backward()
    dead = [key for key, p in network.named_parameters() if p.grad is None or not p.grad.abs().max() > 0]
    assert not dead, dead


def test_06_gate_uses_z(val, fitted):
    network = fitted('M5')
    _, y, _ = val.batch(slice(0, 2))
    x, s = initial_noise((0, 1)), torch.full((2, 1), 0.5)
    seen = []
    hooks = [m.gate.register_forward_hook(lambda _, __, g: seen.append(torch.softmax(g[:, :4], 1)))
             for m in network.modules() if isinstance(m, NAHNFBlock)]
    with torch.no_grad():
        z = network.encode_noise(y)
        network(x, y, s, z)
        network(x, y, s, tuple(v.flip(0) for v in z))  # z of the other segment
        generator = torch.Generator().manual_seed(3)
        network(x, y, s, tuple(v + torch.randn(v.shape, generator=generator) for v in z))
    for hook in hooks:
        hook.remove()
    assert len(seen) == 21
    for label, other in (('z of the other segment', seen[7:14]), ('z + unit noise', seen[14:])):
        changes = [float((a - b).abs().max()) for a, b in zip(seen[:7], other)]
        print(f'\nlargest change of a_k(t) per block, {label}:', ' '.join(f'{c:.1e}' for c in changes), end='')
    assert min(changes) > 1e-4
    assert max(float(a.std(dim=-1).max()) for a in seen) > 0  # and it varies along the segment


# 7 ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['M2', 'M5', 'M7'])
def test_07_overfits_four_segments(name, val):
    data, config = val.take(slice(0, 4)), MODELS[name]
    x0, y, _ = data.batch(np.repeat(np.arange(4), 4))
    noise = draw(16, 3600, torch.Generator().manual_seed(99))  # fixed probe, not used for training

    def probe(network):
        with torch.no_grad():
            total, main = losses(network, config, ALPHA_BAR, x0, y, *noise)
        return float(total.mean()), float(main.mean())

    before, after = probe(fresh(name)), probe(fit(name, data, 30))
    print(f'\n{name}: loss {before[0]:.3f} -> {after[0]:.3f}, |eps - eps_hat| {before[1]:.3f} -> {after[1]:.3f}')
    assert after[0] < 0.5 * before[0] and after[1] < 0.5 * before[1]


# 8 ---------------------------------------------------------------------------------------------

def test_08_resume_is_exact(val, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    data = {'train': val.take(slice(0, 5)), 'val': val.take(slice(4, 6))}  # last batch is incomplete
    straight = training.train('M7', 1234, data, tmp_path / 'a', epochs=3, micro_batch=1, device='cpu')
    stopped = training.train('M7', 1234, data, tmp_path / 'b', epochs=3, micro_batch=1, device='cpu', max_hours=1e-9)
    assert stopped['epoch'] == 1
    resumed = training.train('M7', 1234, data, tmp_path / 'b', epochs=3, micro_batch=1, device='cpu', resume=True)
    assert resumed['epoch'] == straight['epoch'] == 3
    for part in ('network', 'ema'):
        assert all(torch.equal(v, resumed[part][k]) for k, v in straight[part].items())
    keep = [{k: v for k, v in row.items() if k != 'seconds'} for row in straight['history']]
    assert keep == [{k: v for k, v in row.items() if k != 'seconds'} for row in resumed['history']]
    saved = training.load(tmp_path / 'b' / 'best.pth')
    assert saved['val_eps_l1_ema'] == min(row['val_eps_l1_ema'] for row in resumed['history'])
    assert saved['meta']['flags']['noise_loss'] and len((tmp_path / 'b' / 'log.csv').read_text().splitlines()) == 4
    with pytest.raises(FileExistsError):
        training.train('M7', 1234, data, tmp_path / 'b', epochs=3, micro_batch=1, device='cpu')
    with pytest.raises(ValueError, match='seed'):
        training.train('M7', 2345, data, tmp_path / 'b', epochs=3, micro_batch=1, device='cpu', resume=True)


def test_08_micro_batch_does_not_change_training(val, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'BATCH_SIZE', 4)
    data = {'train': val.take(slice(0, 5)), 'val': val.take(slice(5, 6))}
    a, b = (training.train('M1', 1, data, tmp_path / str(m), epochs=1, micro_batch=m, device='cpu') for m in (1, 4))
    assert abs(a['history'][0]['train_loss'] - b['history'][0]['train_loss']) < 1e-5
    # Adam's first steps are about the learning rate (1e-4) whatever the gradient size, so compare the mean.
    distance = sum(float((a['network'][k] - b['network'][k]).abs().sum()) for k in a['network']) / 6_609_121
    assert distance < 1e-6


def test_08_ema_decay_is_used_and_recorded(val, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    data = {'train': val.take(slice(0, 4)), 'val': val.take(slice(4, 5))}

    def run(folder, **options):
        return training.train('M1', 1, data, tmp_path / folder, epochs=1, micro_batch=2, device='cpu', **options)

    default, slow, none = run('a'), run('b', ema_decay=0.999), run('c', ema_decay=0.0)
    assert [s['meta']['ema_decay'] for s in (default, slow, none)] == [0.9, 0.999, 0.0]
    assert all(torch.equal(default['network'][k], slow['network'][k]) for k in default['network'])  # same training

    def lag(state):
        return sum(float((state['network'][k] - state['ema'][k]).abs().sum()) for k in state['network'])

    assert lag(none) < 1e-6 * lag(default) and lag(default) < lag(slow)
    with pytest.raises(ValueError, match='ema_decay'):
        run('a', ema_decay=0.999, resume=True)
    with pytest.raises(ValueError, match='EMA decay'):
        run('d', ema_decay=1.0)
    assert (run_name('M1', 1), run_name('M1', 1, 0.999)) == ('M1_seed1', 'M1_seed1_ema0.999')


# 9 ---------------------------------------------------------------------------------------------

def test_09_u4_loss_is_the_phase_1_loss(val):
    old, network = ConditionalDDPM(), fresh('U4')
    network.load_state_dict(old.net.state_dict())
    x0, y, _ = val.batch(slice(0, 4))
    generator = torch.Generator().manual_seed(7)
    expected = old.loss(x0, y, generator=torch.Generator().manual_seed(7))
    total, main = losses(network, MODELS['U4'], ALPHA_BAR, x0, y, *draw(4, 3600, generator))
    print(f'\nphase 1 {float(expected):.8f}, v2 {float(total.mean()):.8f}, eps part {float(main.mean()):.8f}')
    assert abs(float(expected - total.mean())) < 1e-6
    assert float(total.mean()) > float(main.mean())  # the STFT term is really there


# supporting parts ------------------------------------------------------------------------------

def test_local_log_rms_against_definition():
    d = torch.randn(1, 1, 3600)
    r = local_log_rms(d)
    signal = d[0, 0].double().numpy()
    padded = np.pad(signal, 36, mode='reflect')  # sample i of the signal is padded[i + 36]
    expected = [0.5 * np.log(np.mean(padded[8 * j:8 * j + 72] ** 2) + 1e-6) for j in range(450)]
    assert r.shape == (1, 1, 450)
    np.testing.assert_allclose(r[0, 0].numpy(), expected, atol=1e-5)


def test_normalisation_matches_ecg_pairs(val):
    x0, y, scale = val.batch(slice(None))
    pairs = ECGPairs(val.clean, val.noisy)
    for i in range(len(val)):
        x_old, y_old, scale_old = pairs[i]
        assert torch.equal(x0[i], x_old) and torch.equal(y[i], y_old) and scale[i, 0, 0] == np.float32(scale_old)


def test_record_mean_weights_records_equally():
    rows = [{'record_id': 'a', 'PRD': 1.0}, {'record_id': 'a', 'PRD': 3.0}, {'record_id': 'b', 'PRD': 10.0}]
    assert record_mean(rows, ['PRD']) == {'PRD': 6.0}


def test_evaluate_end_to_end(val, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    data = val.take(slice(0, 3))
    training.train('M5', 1234, {'train': data, 'val': data}, tmp_path, epochs=1, micro_batch=2, device='cpu')
    summary = evaluate(tmp_path / 'best.pth', data, 'val', tmp_path, batch_size=2, device='cpu')
    with np.load(tmp_path / 'M5_seed1234_val_predictions.npz') as saved:
        prediction = saved['prediction']
        assert prediction.dtype == np.float32 and prediction.shape == (3, 1, 3600)
        assert list(saved['record_id']) == list(data.record_id)
    rows = (tmp_path / 'M5_seed1234_val_windows.csv').read_text(encoding='utf-8').splitlines()
    assert rows[0].startswith('index,record_id,channel,start_360hz,is_tile,q,') and len(rows) == 4
    from src.protocol3600 import metrics
    by_hand = [metrics(data.clean[i], data.noisy[i], prediction[i]) for i in range(3)]
    groups = {}
    for i in np.flatnonzero(data.is_tile):
        groups.setdefault(data.record_id[i], []).append(by_hand[i]['PRD'])
    assert summary['tiles']['PRD'] == pytest.approx(np.mean([np.mean(v) for v in groups.values()]))


def test_test_split_is_locked():
    done = subprocess.run([sys.executable, 'run_v2.py', 'eval', '--checkpoint', 'none.pth', '--split', 'test'],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and 'confirm-test' in done.stderr


# 10 --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('kind', ['train', 'eval'])
def test_10_notebook_unpacks_and_checks_elsewhere(kind, tmp_path):
    """Run the notebook's own cells, up to the data cell, in an empty folder outside the project."""
    notebook = json.loads((ROOT / 'notebooks' / f'kaggle_{kind}_v2.ipynb').read_text(encoding='utf-8'))
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    wanted = [source for source in code if 'needs-data' not in source.splitlines()[0]]
    assert len(wanted) == 3  # settings, source, check
    script = tmp_path / 'cells.py'
    script.write_text('\n'.join(wanted), encoding='utf-8')
    environment = {**os.environ, 'V2_INPUT': str(tmp_path / 'input'), 'V2_WORK': str(tmp_path / 'work'),
                   'PYTHONUTF8': '1'}
    environment.pop('PYTHONPATH', None)
    done = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=environment, capture_output=True, text=True,
                          encoding='utf-8')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'CHECK PASSED' in done.stdout and str(ROOT) not in done.stdout
    from src.v2.config import source_sha256
    assert source_sha256() in done.stdout  # the notebook carries the current source


@pytest.mark.parametrize('kind', ['train', 'eval'])
def test_10_notebook_finds_data_and_checkpoint(kind, tmp_path):
    """Run every cell with the training command replaced by a print (it needs a GPU)."""
    source, runs = tmp_path / 'input', tmp_path / 'input' / 'notebooks' / 'x'
    for folder, epoch, value in (('old', 3, 0.3), ('new', 7, 0.2)):
        out = runs / folder / 'M0_seed1234'
        out.mkdir(parents=True)
        for name in ('last.pth', 'best.pth'):
            torch.save({'epoch': epoch, 'val_eps_l1_ema': value}, out / name)
    (source / 'data').mkdir()
    (source / 'data' / DATA_NAME).touch()
    notebook = json.loads((ROOT / 'notebooks' / f'kaggle_{kind}_v2.ipynb').read_text(encoding='utf-8'))
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(code) == 5
    code[2] = "def run(*arguments):\n    print('RUN', *arguments)"
    script = tmp_path / 'cells.py'
    script.write_text('\n'.join(code), encoding='utf-8')
    environment = {**os.environ, 'V2_INPUT': str(source), 'V2_WORK': str(tmp_path / 'work'), 'PYTHONUTF8': '1'}
    done = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=environment, capture_output=True,
                          text=True, encoding='utf-8')
    assert done.returncode == 0, done.stdout + done.stderr
    command = done.stdout.split('RUN ')[1]
    assert str(source / 'data' / DATA_NAME) in command and '--confirm-test' not in command
    if kind == 'train':
        assert command.startswith('train --model M0 --seed 1234') and '--resume' in command
        assert '--ema-decay 0.9 ' in command
        assert training.load(tmp_path / 'work' / 'M0_seed1234' / 'last.pth')['epoch'] == 7
    else:
        assert str(runs / 'new' / 'M0_seed1234' / 'best.pth') in command
