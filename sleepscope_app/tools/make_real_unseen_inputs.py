"""Cut the real unseen inputs from a night of sleep that is NOT from Sleep-EDF.

Source: the example night shipped with YASA v0.6.3 (R. Vallat, BSD 3-Clause licence),
https://github.com/raphaelvallat/yasa/tree/v0.6.3/notebooks
  data_full_6hrs_100Hz_9channels.npz      9 EEG channels, 100 Hz
  data_full_6hrs_100Hz_hypno_30s.txt      published sleep stages, one per 30 s (0 W, 1 N1, 2 N2, 3 N3, 4 REM)
Channel Fz is used because it is the closest one to Fpz-Cz.

Rule, fixed before any prediction was looked at: for N2, N3 and REM take the middle 10 epochs
(5 minutes) of the longest unbroken run of that stage.
Usage: python tools/make_real_unseen_inputs.py <folder with the two files>
"""
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

src = Path(sys.argv[1]); out = Path(__file__).resolve().parents[1] / 'unseen_inputs'
d = np.load(src / 'data_full_6hrs_100Hz_9channels.npz')
x = d['data'][list(d['ch_names']).index('Fz')].astype(np.float32)
h = np.loadtxt(src / 'data_full_6hrs_100Hz_hypno_30s.txt').astype(int)
n = len(h); np.save(out / 'real_night_fz_100hz.npy', x[:n * 3000]); np.savetxt(out / 'real_night_hypnogram.txt', h, fmt='%d')

runs, i = [], 0
for stage, g in groupby(h):
    m = len(list(g)); runs.append((m, i, stage)); i += m
meta = [m for m in json.loads((out / 'inputs.json').read_text()) if not m['file'].startswith('real_')]
real = []
for s, name in [(3, 'N3'), (2, 'N2'), (4, 'REM')]:
    m, start, _ = max(r for r in runs if r[2] == s)
    a = start + (m - 10) // 2
    f = f'real_{name.lower()}_fz_100hz.npy'; np.save(out / f, x[a * 3000:(a + 10) * 3000])
    real.append(dict(file=f, source=f'REAL EEG: YASA example night, channel Fz, epochs {a + 1}-{a + 10}', fs=100,
                     channel='', expected=f'{name} (published label)', filtered=False))
    print(f, 'epochs', a + 1, 'to', a + 10)
(out / 'inputs.json').write_text(json.dumps(real + meta, indent=2))
