"""Check a dataset made by build_qtdb_patient_split_3600_v2.py. Exits with 1 on any failure.

The record lists, noise regions and mixing formula are restated here on purpose
instead of imported, so that a mistake in the build script cannot hide itself.

  python -X utf8 scripts/validate_qtdb_patient_split_3600_v2.py
  python -X utf8 scripts/validate_qtdb_patient_split_3600_v2.py --data-dir data/v2_trial --allow-partial
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.options.future.infer_string = False  # wfdb 4.1.2 fails to import with pandas 3 otherwise
import wfdb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NPZ_NAME = 'qtdb_patient_split_3600_v2.npz'
SPLITS = ('train', 'val', 'test')
FULL_COUNT = {'train': 27_208, 'val': 5_012, 'test': 5_012}
RECORD_COUNT = {'train': 76, 'val': 14, 'test': 14}
PER_RECORD = 358
W = 3600

TEST = {'sel123', 'sel233', 'sel302', 'sel307', 'sel820', 'sel853', 'sel16420', 'sel16795',
        'sele0106', 'sele0121', 'sel32', 'sel49', 'sel14046', 'sel15814'}
VAL = {'sel102', 'sel116', 'sel14157', 'sel16786', 'sel17453', 'sel30', 'sel51', 'sel308',
       'sel310', 'sel821', 'sel872', 'sele0111', 'sele0409', 'sele0604'}
EXCLUDED = {'sele0122'}
SAME_PATIENT = [{'sele0121', 'sele0122'}, {'sele0124', 'sele0126'}, {'sele0129', 'sele0133'}]
NOISE = {'train': (0, 0, 260_000), 'val': (0, 263_600, 325_000), 'test': (1, 325_000, 650_000)}

failures = 0


def check(ok, message: str) -> bool:
    global failures
    failures += not ok
    print(f'[{"ok" if ok else "FAIL"}] {message}')
    return bool(ok)


def check_arrays(data: dict, manifests: dict, partial: bool) -> None:
    for s in SPLITS:
        clean, noisy = data[f'clean_{s}'], data[f'noisy_{s}']
        records = set(data[f'record_id_{s}'].tolist())
        expected = len(records) * PER_RECORD if partial else FULL_COUNT[s]
        check(clean.shape == noisy.shape == (expected, 1, W), f'{s}: shape {clean.shape}, expected {expected} segments')
        check(clean.dtype == noisy.dtype == np.float32, f'{s}: float32')
        check(np.isfinite(clean).all() and np.isfinite(noisy).all(), f'{s}: no NaN or Inf')
        check(partial or len(records) == RECORD_COUNT[s], f'{s}: {len(records)} records')
        m = manifests[s]
        same = len(m) == len(clean) and np.array_equal(m['row'], np.arange(len(m))) and all(
            np.array_equal(m[c].to_numpy(), data[f'{c}_{s}'])
            for c in ('record_id', 'channel', 'start_360hz', 'is_tile', 'q'))
        check(same, f'{s}: manifest rows match the npz')
        check(m['q'].between(0.20, 1.99).all() and m['a1'].between(0, 100).all() and m['a2'].between(0, 100).all(),
              f'{s}: q in [{m["q"].min() if len(m) else "-"}, {m["q"].max() if len(m) else "-"}], a1 and a2 in 0..100')
        windows = True
        for _, lead in m.groupby(['record_id', 'channel']):
            tiles = lead.loc[lead['is_tile'] == 1, 'start_360hz'].to_numpy()
            other = lead.loc[lead['is_tile'] == 0, 'start_360hz']
            windows &= np.array_equal(tiles, np.arange(89) * W) and len(other) == 90 and other.between(0, 324_000 - 2 - W).all()
        check(windows, f'{s}: 89 consecutive and 90 random windows per lead')


def check_separation(data: dict, manifests: dict, nstdb: dict) -> None:
    records = {s: set(data[f'record_id_{s}'].tolist()) for s in SPLITS}
    check(records['test'] <= TEST and records['val'] <= VAL
          and not records['train'] & (TEST | VAL | EXCLUDED), 'records are in their planned split; sele0122 is absent')
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    check(not any(records[a] & records[b] for a, b in pairs), 'no record in two splits')
    check(all(sum(bool(records[s] & group) for s in SPLITS) <= 1 for group in SAME_PATIENT),
          'no known patient in two splits')

    hashes = {s: [hashlib.sha256(x.tobytes()).digest() for x in data[f'clean_{s}']] for s in SPLITS}
    check(not any(set(hashes[a]) & set(hashes[b]) for a, b in pairs), 'no clean segment in two splits')
    print('     repeated clean segments inside a split:',
          {s: len(hashes[s]) - len(set(hashes[s])) for s in SPLITS})

    used = {}
    for s in SPLITS:
        channel, low, high = NOISE[s]
        m = manifests[s]
        inside = (m['noise_channel'] == channel).all()
        used[s] = np.zeros(len(nstdb['bw']), dtype=bool)  # by time, whatever the lead or noise type
        for start in np.unique(m[['bw_start', 'em_start', 'ma_start']].to_numpy()):
            inside &= low <= start and start + W <= high
            used[s][start:start + W] = True
        check(inside, f'{s}: every noise cut lies wholly in lead {channel}, [{low}, {high})')
    check(not any((used[a] & used[b]).any() for a, b in pairs), 'no NSTDB sample time used by two splits')


def check_noise(data: dict, manifests: dict, nstdb: dict, stored_sd: dict) -> None:
    for s in SPLITS:
        channel, low, high = NOISE[s]
        region_sd = np.array([np.std(nstdb[n][low:high, channel]) for n in ('bw', 'em', 'ma')])
        check(np.allclose(region_sd, [stored_sd[s][n] for n in ('bw', 'em', 'ma')], rtol=1e-9),
              f'{s}: region std in build_info.json matches NSTDB (BW, EM, MA = '
              f'{", ".join(f"{v:.3f}" for v in region_sd)} mV)')
        clean, noisy = data[f'clean_{s}'], data[f'noisy_{s}']
        errors, share, offset = [], [], []
        for row in manifests[s].itertuples(index=False):
            parts = np.stack([nstdb[n][start:start + W, row.noise_channel] for n, start in
                              (('bw', row.bw_start), ('em', row.em_start), ('ma', row.ma_start))])
            weight = np.array([row.a1, (100 - row.a1) * row.a2 / 100, (100 - row.a1) * (100 - row.a2) / 100]) / 100
            parts /= region_sd[:, None]
            mixture = weight @ parts
            x0 = clean[row.row, 0].astype(np.float64)
            amplitude = x0.max() - x0.min()
            y = x0 + row.q * amplitude * mixture / (mixture.max() - mixture.min())
            errors.append(np.abs(y - noisy[row.row, 0]).max() / amplitude)
            share.append(weight * parts.std(axis=1) / mixture.std())
            offset.append(abs(mixture.mean()) / mixture.std())
        if not errors:
            continue
        check(max(errors) <= 1e-4, f'{s}: noisy rebuilt from manifest + NSTDB for {len(errors)} segments, '
                                   f'max error {max(errors):.1e} of the segment amplitude')
        middle = np.median(share, axis=0)
        print(f'     median std relative to the mixture: BW {middle[0]:.3f}, EM {middle[1]:.3f}, '
              f'MA {middle[2]:.3f}; median |mean|/std {np.median(offset):.2f}')
        largest = 100 * np.bincount(np.argmax(share, axis=1), minlength=3) / len(share)
        check(largest.min() >= 10, f'{s}: largest component is BW / EM / MA in '
                                   f'{largest[0]:.1f} / {largest[1]:.1f} / {largest[2]:.1f} % of segments (each >= 10 %)')


def check_waves(data: dict, manifests: dict, raw_dir: Path) -> None:
    """Peak-to-peak of hand-labelled (q1c) QRS and T waves, v2 clean against the raw record.

    QRS window: N mark +-80 ms. T window: labelled onset (else peak - 60 ms) to labelled end.
    """
    absent = sorted({r for s in SPLITS for r in data[f'record_id_{s}'].tolist()
                     if not all((raw_dir / f'{r}.{e}').exists() for e in ('hea', 'dat', 'q1c'))})
    if not check(not absent, f'raw QTDB files present for the waveform check{": missing " + ", ".join(absent) if absent else ""}'):
        return
    ratios = {'QRS': [], 'T': []}
    for s in SPLITS:
        m = manifests[s]
        for (record, channel), lead in m[m['is_tile'] == 1].groupby(['record_id', 'channel']):
            raw = wfdb.rdrecord(str(raw_dir / record)).p_signal[:, channel]
            marks = wfdb.rdann(str(raw_dir / record), 'q1c')
            symbol, sample = ['', *marks.symbol, ''], [0, *(int(v) for v in marks.sample), 0]
            for k in range(1, len(symbol) - 1):
                if symbol[k] == 'N':
                    wave, first, last = 'QRS', sample[k] - 20, sample[k] + 20
                elif symbol[k] == 't':
                    wave = 'T'
                    first = sample[k - 1] if symbol[k - 1] == '(' else sample[k] - 15
                    last = sample[k + 1] if symbol[k + 1] == ')' else sample[k] + 15
                else:
                    continue
                # 250 -> 360 Hz; one sample was dropped at the start after resampling
                tile, low = divmod(round(first * 1.44 - 1), W)
                high = low + round((last - first) * 1.44) + 1
                if first < 0 or last >= len(raw) or tile < 0 or tile >= 89 or high > W:
                    continue
                x0 = data[f'clean_{s}'][lead['row'].iloc[tile], 0, low:high].astype(np.float64)
                ratios[wave].append(np.ptp(x0) / np.ptp(raw[first:last + 1]))
    for wave, values in ratios.items():
        if check(values, f'hand-labelled {wave} waves found'):
            low, middle, high = np.percentile(values, [5, 50, 95])
            check(middle >= 0.95, f'median {wave} amplitude {middle:.3f} of the raw record '
                                  f'({len(values)} waves, 5th-95th percentile {low:.3f}-{high:.3f})')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'v2')
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data' / 'raw' / 'qtdb')
    parser.add_argument('--nstdb-dir', type=Path, default=ROOT / 'data' / 'nstdb')
    parser.add_argument('--allow-partial', action='store_true', help='accept a trial build')
    args = parser.parse_args()

    info = json.loads((args.data_dir / 'build_info.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256()
    with open(args.data_dir / NPZ_NAME, 'rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    check(digest.hexdigest() == info['sha256'][NPZ_NAME], 'npz SHA-256 matches build_info.json')
    check(args.allow_partial or not info['partial'], f'build is {"partial" if info["partial"] else "complete"}')
    with np.load(args.data_dir / NPZ_NAME, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    check(int(data['noise_version']) == 2 and int(data['sampling_rate']) == 360
          and not {'train_idx', 'val_idx'} & set(data), 'noise_version 2, 360 Hz, no train_idx / val_idx')
    manifests = {s: pd.read_csv(args.data_dir / f'manifest_{s}.csv', dtype={'record_id': object}) for s in SPLITS}
    nstdb = {n: wfdb.rdrecord(str(args.nstdb_dir / n)).p_signal for n in ('bw', 'em', 'ma')}

    check_arrays(data, manifests, args.allow_partial and info['partial'])
    check_separation(data, manifests, nstdb)
    check_noise(data, manifests, nstdb, info['noise']['region_sd_mv'])
    check_waves(data, manifests, args.raw_dir)
    print(f'{"FAILED: " + str(failures) + " check(s)" if failures else "ALL CHECKS PASSED"}: {args.data_dir / NPZ_NAME}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
