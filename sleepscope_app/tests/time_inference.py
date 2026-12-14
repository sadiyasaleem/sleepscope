"""Time one prediction on this laptop's CPU.

Reports the median of repeated runs (after warm-up runs) for:
  * model only, one 10-epoch window (5 min of EEG)      -> the core "one prediction"
  * full request through Flask for a 5-minute CSV      -> what a user waits for
  * full request for an 8-hour night (960 epochs)      -> worst realistic case
"""
import io
import os
import platform
import statistics
import time

import numpy as np
import torch

from _common import APP_DIR, post, save, scorer
from inference import SleepScorer


def cpu_name():
    try:
        for ln in open('/proc/cpuinfo'):
            if ln.startswith('model name'):
                return ln.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench(fn, n, warm=3):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append(1000 * (time.perf_counter() - t0))
    return statistics.median(t), min(t), max(t)


rng = np.random.default_rng(1)
window = (20 * rng.standard_normal((scorer.L, scorer.epoch_len))).astype(np.float32)
five_min_csv = '\n'.join(f'{v:.4f}' for v in 20 * rng.standard_normal(scorer.L * scorer.epoch_len)).encode()
buf = io.BytesIO(); np.save(buf, (20 * rng.standard_normal(960 * scorer.epoch_len)).astype(np.float32))
night_npy = buf.getvalue()

t0 = time.perf_counter()
SleepScorer(os.environ.get('SLEEPSCOPE_ARTEFACTS', APP_DIR / 'artefacts'))
load_ms = 1000 * (time.perf_counter() - t0)

res = {
    'model only: one 10-epoch window (5 min EEG)': bench(lambda: scorer.predict_proba(window), 50),
    'full request: 5-min CSV via /api/predict': bench(lambda: post(five_min_csv, 'five_min.csv'), 20),
    'full request: 8-hour night .npy (960 epochs)': bench(lambda: post(night_npy, 'night.npy'), 3, warm=1),
}
info = dict(cpu=cpu_name(), cores=os.cpu_count(), torch_threads=torch.get_num_threads(),
            python=platform.python_version(), torch=torch.__version__, os=platform.platform(),
            model_load_ms=round(load_ms, 1))
md = [f'CPU: {info["cpu"]} ({info["cores"]} logical cores, torch threads {info["torch_threads"]}), '
      f'{info["os"]}, Python {info["python"]}, torch {info["torch"]}. No GPU.', '',
      '| What is timed | Median (ms) | Min (ms) | Max (ms) |', '|---|---|---|---|']
for k, (med, lo, hi) in res.items():
    md.append(f'| {k} | {med:.1f} | {lo:.1f} | {hi:.1f} |')
    print(f'{k:<48} median {med:8.1f} ms')
md.append(f'| one-off model load at start-up | {load_ms:.0f} | | |')
save('timing.json', dict(info, results={k: dict(median_ms=v[0], min_ms=v[1], max_ms=v[2]) for k, v in res.items()}))
save('timing.md', '\n'.join(md) + '\n')
print(info)
