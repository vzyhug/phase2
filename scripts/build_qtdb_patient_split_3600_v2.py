"""Build the QTDB + NSTDB clean/noisy dataset v2 (3600 points at 360 Hz).

Differences from common_qtdb_mixed_bwem_ma_3600_ntype1.npz (the "old bundle"):
  * no nine-sample moving average on the clean signal (it shrank the QRS);
  * no beat-wise baseline correction (its junctions overwrote the end of the T wave:
    median T amplitude 0.72 of the raw record with it, 0.99 without; the 0.5 Hz
    high-pass edge of the band-pass filter already removes baseline wander);
  * train / validation / test are split by record and by patient;
  * the BW / EM / MA mixture is normalised correctly, so BW is really present;
  * BW, EM and MA are brought to equal size before mixing (each divided by its
    standard deviation over the split's whole NSTDB region), so MA is present too;
  * lead, window position and every noise parameter are stored for all splits.

Usage (Python 3.12 of this machine, see TASK_dataset_v2.md section 8):
  python -X utf8 scripts/build_qtdb_patient_split_3600_v2.py --download
      full build into data/v2 (about 1.1 GB)
  python -X utf8 scripts/build_qtdb_patient_split_3600_v2.py --records sel123 sel102 sel100
      trial build into data/v2_trial
  python -X utf8 scripts/build_qtdb_patient_split_3600_v2.py --legacy
      re-create the old bundle's test split and compare; writes a report, no dataset

The beat-wise baseline correction (_detrend, _find_crossing, _join,
correct_baseline) is used by --legacy only. It is adapted from Data_Preparation/Prepare_QTDatabase.py of
TFCDiff, https://github.com/Miroircivil/TFCDiff, commit
7a397e7a0d990b5a7ee13ff209f128222353a558. TFCDiff is distributed under an
academic, non-commercial, same-license public license.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import butter, filtfilt, resample_poly

pd.options.future.infer_string = False  # wfdb 4.1.2 fails to import with pandas 3 otherwise
import wfdb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QTDB_URL = 'https://physionet.org/files/qtdb/1.0.0/'
NPZ_NAME = 'qtdb_patient_split_3600_v2.npz'
OLD_BUNDLE = ROOT / 'common_qtdb_mixed_bwem_ma_3600_ntype1.npz'

FS = 360
LENGTH = 3600
TILES_PER_LEAD = 89
RANDOM_PER_LEAD = 90
SEGMENTS_PER_RECORD = 2 * (TILES_PER_LEAD + RANDOM_PER_LEAD)

TEST = ('sel123 sel233 sel302 sel307 sel820 sel853 sel16420 sel16795 '
        'sele0106 sele0121 sel32 sel49 sel14046 sel15814').split()
VAL = ('sel102 sel116 sel14157 sel16786 sel17453 sel30 sel51 sel308 sel310 '
       'sel821 sel872 sele0111 sele0409 sele0604').split()
EXCLUDED = {'sele0122': 'same patient as test record sele0121 (EDB e0118-e0122)'}
TRAIN = ('sel100 sel103 sel104 sel114 sel117 sel14172 sel16265 sel16272 sel16273 '
         'sel16483 sel16539 sel16773 sel17152 sel213 sel221 sel223 sel230 sel231 '
         'sel232 sel301 sel306 sel31 sel33 sel34 sel35 sel36 sel37 sel38 sel39 '
         'sel40 sel41 sel42 sel43 sel44 sel45 sel46 sel47 sel48 sel50 sel52 '
         'sel803 sel808 sel811 sel840 sel847 sel871 sel873 sel883 sel891 '
         'sele0104 sele0107 sele0110 sele0112 sele0114 sele0116 sele0124 '
         'sele0126 sele0129 sele0133 sele0136 sele0166 sele0170 sele0203 '
         'sele0210 sele0211 sele0303 sele0405 sele0406 sele0411 sele0509 '
         'sele0603 sele0606 sele0607 sele0609 sele0612 sele0704').split()
SPLITS = {'train': TRAIN, 'val': VAL, 'test': TEST}
PATIENT_GROUPS = [['sele0121', 'sele0122'], ['sele0124', 'sele0126'], ['sele0129', 'sele0133']]
ALL_RECORDS = sorted(TRAIN + VAL + TEST + list(EXCLUDED))
assert (len(TRAIN), len(VAL), len(TEST), len(set(ALL_RECORDS))) == (76, 14, 14, 105)

# NSTDB lead and half-open sample range per split. A whole 3600-sample cut must fit inside.
NOISE_REGION = {'train': (0, 0, 260_000), 'val': (0, 263_600, 325_000), 'test': (1, 325_000, 650_000)}
SPLIT_CODE = {'train': 1, 'val': 2, 'test': 3}
WINDOW_STREAM, NOISE_STREAM = 0, 1

MANIFEST_FIELDS = ['row', 'record_id', 'channel', 'start_360hz', 'is_tile', 'noise_channel',
                   'bw_start', 'em_start', 'ma_start', 'a1', 'a2', 'q']


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- raw data

def fetch(url: str, target: Path) -> None:
    part = target.with_name(target.name + '.part')
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:  # follows PhysioNet's 302
                part.write_bytes(response.read())
            os.replace(part, target)
            return
        except OSError as error:
            if attempt == 3:
                raise RuntimeError(f'Download failed: {url}: {error}') from error
            time.sleep(2 * attempt)


def ensure_raw(raw_dir: Path, names: list[str], download: bool) -> dict[str, str]:
    """Check the named QTDB files against PhysioNet's SHA-256 list; download if allowed."""
    sums_path = raw_dir / 'SHA256SUMS.txt'
    if download:
        raw_dir.mkdir(parents=True, exist_ok=True)
        if not sums_path.exists():
            fetch(QTDB_URL + 'SHA256SUMS.txt', sums_path)
    if not sums_path.exists():
        raise FileNotFoundError(f'{sums_path} is missing; run again with --download')
    expected = {}
    for line in sums_path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.strip()] = digest
    if download:
        needed = [n for n in names if not (raw_dir / n).exists() or sha256(raw_dir / n) != expected[n]]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda n: fetch(QTDB_URL + n, raw_dir / n), needed))
    found, bad = {}, []
    for name in names:
        path = raw_dir / name
        if not path.exists():
            bad.append(f'{name} (missing)')
        elif sha256(path) != expected[name]:
            bad.append(f'{name} (checksum differs from PhysioNet)')
        else:
            found[name] = expected[name]
    if bad:
        raise RuntimeError(f'QTDB files not usable in {raw_dir}: {", ".join(bad[:8])}'
                           f'{" ..." if len(bad) > 8 else ""}. Run again with --download.')
    return found


def load_nstdb(directory: Path) -> dict[str, np.ndarray]:
    """NSTDB in mV, shape (650000, 2) per noise type."""
    noise = {}
    for name in ('bw', 'em', 'ma'):
        record = wfdb.rdrecord(str(directory / name))
        if record.fs != FS or record.p_signal.shape != (650_000, 2):
            raise ValueError(f'Unexpected NSTDB record {name}: {record.fs} Hz, {record.p_signal.shape}')
        noise[name] = record.p_signal
    return noise


# ---------------------------------------------------------------- clean signal

def _detrend(segment: np.ndarray) -> np.ndarray:
    h = np.arange(len(segment))
    return segment - np.polyval(np.polyfit(h, segment, 1), h)


def _find_crossing(segment: np.ndarray, start: int, direction: int, level: float) -> int | None:
    """First index, within 40 % of the segment from its end, where it crosses `level`."""
    for i in range(start, start + direction * int(2 * len(segment) / 5), direction):
        if i < 0 or i >= len(segment):
            break
        if segment[i] == level or (segment[i] - level) * (segment[i + direction] - level) < 0:
            return i
    return None


def _join(last: np.ndarray, current: np.ndarray) -> None:
    """Replace the junction of two detrended segments by a cubic Hermite curve, in place."""
    p1 = _find_crossing(last, len(last) - 1, -1, current[0])
    p2 = _find_crossing(current, 0, 1, last[-1])
    if p1 is not None and p2 is not None:
        if len(last) - p1 < p2:
            p2 = 0
        else:
            p1 = len(last) - 1
    elif p1 is not None:
        p2 = 0
    elif p2 is not None:
        p1 = len(last) - 1
    else:
        p1 = len(last) - len(last) // 5
        p2 = len(last) // 5
    slope1 = (last[p1] - last[p1 - 11]) / 10 if p1 > 0 else 0
    slope2 = (current[p2 + 11] - current[p2]) / 10 if p2 < len(current) - 1 else 0
    width = len(last) - p1 + p2
    curve = CubicHermiteSpline([0, width], [last[p1], current[p2]],
                               [0.05 * slope1, 0.05 * slope2])(np.arange(width + 1))
    last[p1:] = curve[:len(last) - p1]
    current[:p2 + 1] = curve[len(last) - p1:]


def correct_baseline(signal: np.ndarray, qrs: np.ndarray) -> np.ndarray:
    """Remove a straight line from each segment between midpoints of consecutive QRS."""
    cuts = [0, *((qrs[:-1] + qrs[1:]) // 2), len(signal)]
    segments = [_detrend(signal[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    for last, current in zip(segments[:-1], segments[1:]):
        _join(last, current)
    return np.concatenate(segments)


def clean_leads(raw_dir: Path, record: str, legacy: bool = False) -> list[np.ndarray]:
    """Both leads of one QTDB record, band-passed and resampled to 360 Hz.

    `legacy` adds the old bundle's moving average and beat-wise baseline correction.
    One sample is dropped at each end after resampling, as in TFCDiff. Index k of
    the result therefore lies at (k + 1) / 360 s from the start of the QTDB record.
    """
    path = str(raw_dir / record)
    signal, fields = wfdb.rdsamp(path)
    if fields['fs'] != 250 or signal.shape[1] != 2 or not np.isfinite(signal).all():
        raise ValueError(f'{record}: unexpected QTDB signal ({fields["fs"]} Hz, {signal.shape})')
    b, a = butter(5, [0.5 / 125, 40 / 125], btype='band')
    leads = []
    for channel in (0, 1):
        x = filtfilt(b, a, signal[:, channel])
        if legacy:
            annotation = wfdb.rdann(path, f'pu{channel}')
            qrs = np.asarray(annotation.sample)[np.asarray(annotation.symbol) == 'N']
            x = correct_baseline(np.convolve(x, np.ones(9) / 9, mode='same'), qrs)
        leads.append(resample_poly(x, 36, 25)[1:-1])
    return leads


# ---------------------------------------------------------------- noise

def balance_noise(nstdb: dict, split: str) -> tuple[dict, dict]:
    """Noise lead of the split, divided by its standard deviation over the split's region.

    One constant per noise type and split. Scaling each 3600-sample cut by its own
    deviation instead would blow up cuts that are almost silent.
    """
    lead, low, high = NOISE_REGION[split]
    deviation = {name: float(signal[low:high, lead].std()) for name, signal in nstdb.items()}
    return {name: signal[:, lead] / deviation[name] for name, signal in nstdb.items()}, deviation


def mix_noise(bw, em, ma, a1: int, a2: int, legacy: bool = False) -> np.ndarray:
    if legacy:  # EM and MA miss one division by 100, so BW nearly vanishes
        return (a1 * bw + (100 - a1) * (a2 * em + (100 - a2) * ma)) / 100
    u, v = a1 / 100, a2 / 100
    return u * bw + (1 - u) * (v * em + (1 - v) * ma)


def add_noise(clean: np.ndarray, noise: np.ndarray, q: float) -> np.ndarray:
    """clean + noise scaled so that ptp(noise) = q * ptp(clean)."""
    clean = clean.astype(np.float64)
    return clean + q * np.ptp(clean) / np.ptp(noise) * noise


# ---------------------------------------------------------------- build

def split_seed(seed: int, split: str) -> int:
    return seed * 10 + SPLIT_CODE[split]


def record_rng(seed: int, split: str, record: str, stream: int) -> np.random.Generator:
    """Independent of which other records are built, so a trial equals part of the full build."""
    code = int.from_bytes(hashlib.sha256(record.encode()).digest()[:8], 'big')
    return np.random.default_rng([split_seed(seed, split), stream, code])


def build_record(raw_dir: Path, noise: dict, split: str, record: str, seed: int):
    """`noise` holds the split's balanced noise lead, see balance_noise."""
    windows = record_rng(seed, split, record, WINDOW_STREAM)
    draws = record_rng(seed, split, record, NOISE_STREAM)
    lead_index, low, high = NOISE_REGION[split]
    clean, noisy, rows = [], [], []
    for channel, signal in enumerate(clean_leads(raw_dir, record)):
        if len(signal) // LENGTH != TILES_PER_LEAD:
            raise ValueError(f'{record}: {len(signal)} samples do not give {TILES_PER_LEAD} windows')
        starts = [(k * LENGTH, 1) for k in range(TILES_PER_LEAD)]
        starts += [(int(s), 0) for s in windows.integers(0, len(signal) - LENGTH + 1, RANDOM_PER_LEAD)]
        for start, is_tile in starts:
            x0 = signal[start:start + LENGTH].astype(np.float32)
            cut = [int(s) for s in draws.integers(low, high - LENGTH + 1, 3)]
            a1, a2 = (int(v) for v in draws.integers(0, 101, 2))
            q = int(draws.integers(20, 200)) / 100
            mixture = mix_noise(*(noise[name][s:s + LENGTH]
                                  for name, s in zip(('bw', 'em', 'ma'), cut)), a1, a2)
            if np.ptp(x0) <= 0 or np.ptp(mixture) <= 0:
                raise ValueError(f'{record}: flat signal or noise at lead {channel}, start {start}')
            clean.append(x0)
            noisy.append(add_noise(x0, mixture, q).astype(np.float32))
            rows.append([record, channel, start, is_tile, lead_index, *cut, a1, a2, q])
    return np.stack(clean), np.stack(noisy), rows


def build(args) -> None:
    requested = args.records or [r for records in SPLITS.values() for r in records]
    unknown = sorted(set(requested) - set(TRAIN + VAL + TEST))
    if unknown:
        raise SystemExit(f'Not in the v2 split (or excluded): {", ".join(unknown)}')
    chosen = {split: [r for r in records if r in set(requested)] for split, records in SPLITS.items()}
    partial = chosen != SPLITS
    out_dir = args.out_dir or ROOT / 'data' / ('v2_trial' if partial else 'v2')
    if (out_dir / NPZ_NAME).exists() and not args.overwrite:
        raise SystemExit(f'{out_dir / NPZ_NAME} already exists; pass --overwrite to replace it')
    out_dir.mkdir(parents=True, exist_ok=True)

    begin = time.perf_counter()
    names = [f'{r}.{ext}' for r in requested for ext in ('hea', 'dat', 'q1c')]
    raw_hashes = ensure_raw(args.raw_dir, names, args.download)
    raw_seconds = time.perf_counter() - begin
    nstdb = load_nstdb(args.nstdb_dir)

    begin = time.perf_counter()
    arrays, deviations = {}, {}
    for split, records in chosen.items():
        noise, deviations[split] = balance_noise(nstdb, split)
        count = len(records) * SEGMENTS_PER_RECORD
        clean = np.empty((count, 1, LENGTH), dtype=np.float32)
        noisy = np.empty_like(clean)
        rows = []
        for i, record in enumerate(records):
            where = slice(i * SEGMENTS_PER_RECORD, (i + 1) * SEGMENTS_PER_RECORD)
            clean[where, 0], noisy[where, 0], part = build_record(args.raw_dir, noise, split, record, args.seed)
            rows += part
            print(f'{split:5s} {i + 1:3d}/{len(records)} {record}', flush=True)
        if not (np.isfinite(clean).all() and np.isfinite(noisy).all()):
            raise ValueError(f'{split}: NaN or Inf in the result')
        column = dict(zip(MANIFEST_FIELDS[1:], zip(*rows))) if rows else {f: [] for f in MANIFEST_FIELDS}
        arrays[f'clean_{split}'] = clean
        arrays[f'noisy_{split}'] = noisy
        arrays[f'record_id_{split}'] = np.asarray(column['record_id'], dtype='<U16')
        arrays[f'q_{split}'] = np.asarray(column['q'], dtype=np.float64)
        arrays[f'channel_{split}'] = np.asarray(column['channel'], dtype=np.int8)
        arrays[f'start_360hz_{split}'] = np.asarray(column['start_360hz'], dtype=np.int32)
        arrays[f'is_tile_{split}'] = np.asarray(column['is_tile'], dtype=bool)
        with open(out_dir / f'manifest_{split}.csv', 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(MANIFEST_FIELDS)
            writer.writerows([i, *row] for i, row in enumerate(rows))
    arrays['sample_id_test'] = np.arange(len(arrays['q_test']), dtype=np.int64)
    arrays['noise_version'] = np.int64(2)
    arrays['sampling_rate'] = np.int64(FS)
    build_seconds = time.perf_counter() - begin

    begin = time.perf_counter()
    temporary = out_dir / f'partial_{NPZ_NAME}'
    np.savez(temporary, **arrays)
    os.replace(temporary, out_dir / NPZ_NAME)
    save_seconds = time.perf_counter() - begin

    write_json(out_dir / 'split_v2.json', {
        'splits': SPLITS, 'excluded': EXCLUDED, 'same_patient_groups': PATIENT_GROUPS,
        'patient_check': 'EDB and MIT-BIH Arrhythmia only; other source databases do not document it',
        'built_records': chosen, 'partial': partial})
    write_json(out_dir / 'build_info.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'partial': partial,
        'counts': {split: len(records) * SEGMENTS_PER_RECORD for split, records in chosen.items()},
        'seed': args.seed,
        'split_seeds': {split: split_seed(args.seed, split) for split in SPLITS},
        'preprocessing': {
            'bandpass': 'Butterworth order 5, 0.5-40 Hz, filtfilt, at 250 Hz',
            'moving_average': None,
            'beat_wise_baseline_correction': None,
            'resample': 'scipy.signal.resample_poly(x, 36, 25), then first and last sample dropped',
            'start_360hz': 'window index in the trimmed signal; time in the QTDB record is '
                           '(start_360hz + k + 1) / 360 s'},
        'windows_per_lead': {'tiles': TILES_PER_LEAD, 'random': RANDOM_PER_LEAD, 'length': LENGTH},
        'noise': {
            'formula': 'n = a1/100*BW/sd_bw + (1-a1/100)*(a2/100*EM/sd_em + (1-a2/100)*MA/sd_ma); '
                       'y = x0 + q*ptp(x0)/ptp(n)*n',
            'balancing': 'sd_* is the standard deviation of that noise over the whole NSTDB region of '
                         'the split (one lead, see region_channel_low_high), not of the single cut',
            'region_sd_mv': deviations,
            'a1_a2': 'integers 0..100', 'q': '0.20..1.99, step 0.01',
            'region_channel_low_high': NOISE_REGION},
        'seconds': {'check_or_download_raw': round(raw_seconds, 1),
                    'process': round(build_seconds, 1), 'save': round(save_seconds, 1)},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': scipy.__version__, 'wfdb': wfdb.__version__, 'pandas': pd.__version__},
        'sha256': {NPZ_NAME: sha256(out_dir / NPZ_NAME), Path(__file__).name: sha256(Path(__file__)),
                   'nstdb': {f'{n}.{e}': sha256(args.nstdb_dir / f'{n}.{e}')
                             for n in ('bw', 'em', 'ma') for e in ('dat', 'hea')},
                   'qtdb': raw_hashes}})
    size = (out_dir / NPZ_NAME).stat().st_size
    print(f'{"Partial" if partial else "Full"} dataset: {out_dir / NPZ_NAME} ({size / 1e6:.1f} MB); '
          f'raw {raw_seconds:.1f} s, process {build_seconds:.1f} s, save {save_seconds:.1f} s')


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- legacy check

def legacy_draws(raw_dir: Path) -> tuple[dict, np.ndarray]:
    """Replay TFCDiff's np.random stream (seed 1234): window starts, then noise parameters."""
    rng = np.random.RandomState(1234)
    starts = {}
    for record in ALL_RECORDS:
        samples = int((raw_dir / f'{record}.hea').read_text().split()[3])
        length = -(-samples * 36 // 25) - 2
        starts[record] = [[rng.randint(0, length - LENGTH + 1) for _ in range(RANDOM_PER_LEAD)]
                          for _ in (0, 1)]

    def draw(size):
        return [rng.randint(0, size - LENGTH + 1) for _ in range(3)] + [rng.randint(0, 101), rng.randint(0, 101)]

    for _ in range((len(ALL_RECORDS) - len(TEST)) * SEGMENTS_PER_RECORD):
        draw(325_000)
    return starts, np.array([draw(324_999) for _ in range(len(TEST) * SEGMENTS_PER_RECORD)])


def legacy_check(args) -> None:
    """Section 6a: with the old steps switched on, the old bundle's test split must come back."""
    records = args.records or TEST
    if set(records) - set(TEST):
        raise SystemExit('--legacy compares with clean_test, so --records must be test records')
    names = [f'{r}.{ext}' for r in records for ext in ('hea', 'dat', 'pu0', 'pu1')]
    ensure_raw(args.raw_dir, names + [f'{r}.hea' for r in ALL_RECORDS], args.download)
    nstdb = load_nstdb(args.nstdb_dir)
    with np.load(args.legacy_bundle, allow_pickle=False) as bundle:
        old_clean = bundle['clean_test'][:, 0].astype(np.float64)
        old_noisy = bundle['noisy_test'][:, 0].astype(np.float64)
        old_record, old_q = bundle['record_id_test'].astype(str), bundle['q_test']
    random_starts, draws = legacy_draws(args.raw_dir)

    report, passed = {}, True
    print('record      tile corr min   tile max err   random corr min  noisy corr min   noisy max err')
    for record in records:
        first = int(np.flatnonzero(old_record == record)[0])
        tile, random, noise = [], [], []
        for channel, signal in enumerate(clean_leads(args.raw_dir, record, legacy=True)):
            starts = [k * LENGTH for k in range(TILES_PER_LEAD)] + random_starts[record][channel]
            for k, start in enumerate(starts):
                row = first + channel * SEGMENTS_PER_RECORD // 2 + k
                x0 = signal[start:start + LENGTH]
                score = (np.corrcoef(x0, old_clean[row])[0, 1], np.abs(x0 - old_clean[row]).max())
                (tile if k < TILES_PER_LEAD else random).append(score)
                *cut, a1, a2 = draws[row]
                mixture = mix_noise(*(nstdb[n][325_000 + s:325_000 + s + LENGTH, 1]
                                      for n, s in zip(('bw', 'em', 'ma'), cut)), a1, a2, legacy=True)
                y = add_noise(x0, mixture, old_q[row])
                noise.append((np.corrcoef(y - x0, old_noisy[row] - old_clean[row])[0, 1],
                              np.abs(y - old_noisy[row]).max()))
        result = {'tile_windows': len(tile),
                  'tile_corr_min': float(min(s[0] for s in tile)),
                  'tile_abs_error_max_mv': float(max(s[1] for s in tile)),
                  'random_corr_min': float(min(s[0] for s in random)),
                  'noise_corr_min': float(min(s[0] for s in noise)),
                  'noisy_abs_error_max_mv': float(max(s[1] for s in noise))}
        report[record] = result
        passed &= result['tile_corr_min'] >= 0.999
        print(f'{record:9s} {result["tile_corr_min"]:.12f} {result["tile_abs_error_max_mv"]:12.2e} '
              f'{result["random_corr_min"]:18.12f} {result["noise_corr_min"]:15.12f} '
              f'{result["noisy_abs_error_max_mv"]:12.2e}', flush=True)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / 'legacy_check.json', {'threshold': 0.999, 'passed': bool(passed),
                                                        'records': report})
    print(f'Legacy check {"PASSED" if passed else "FAILED"}: tile correlation >= 0.999 on '
          f'{sum(r["tile_windows"] for r in report.values())} windows of {len(records)} records')
    if not passed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data' / 'raw' / 'qtdb')
    parser.add_argument('--nstdb-dir', type=Path, default=ROOT / 'data' / 'nstdb')
    parser.add_argument('--out-dir', type=Path,
                        help='default: data/v2, or data/v2_trial when --records leaves records out')
    parser.add_argument('--download', action='store_true', help='fetch missing QTDB files from PhysioNet')
    parser.add_argument('--records', nargs='+', help='build only these records (trial run)')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--legacy', action='store_true',
                        help='compare with the old bundle instead of building a dataset')
    parser.add_argument('--legacy-bundle', type=Path, default=OLD_BUNDLE)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must not be negative')
    legacy_check(args) if args.legacy else build(args)


if __name__ == '__main__':
    sys.exit(main())
