"""Make four hand-built test recordings that are NOT from Sleep-EDF.

They exercise the parts of the app the parity check cannot: a different sampling
rate (resampling), an EDF with a different channel name, raw unfiltered signal
with drift and mains hum (filtering), and pure noise (out-of-distribution).

They are constructed signals, not real EEG. For the report, ALSO add real
recordings from another database (see README, "Unseen inputs") to
unseen_inputs/ and list them in unseen_inputs/inputs.json.
"""
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parents[1] / 'unseen_inputs'
out.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)
MIN5 = 300                                                # seconds


def t_axis(fs, sec=MIN5):
    return np.arange(int(fs * sec)) / fs


# 1) Eyes-closed alpha at 256 Hz, stored as EDF with channel "EEG Fp1-A2" (in volts, like real EDFs)
fs = 256; t = t_axis(fs)
alpha = 25 * np.sin(2 * np.pi * 10 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.1 * t)) + 6 * rng.standard_normal(len(t))
import mne  # noqa: E402
raw = mne.io.RawArray(alpha[None] * 1e-6, mne.create_info(['EEG Fp1-A2'], fs, 'eeg'), verbose=False)
mne.export.export_raw(out / 'alpha_eyes_closed_256hz.edf', raw, fmt='edf', overwrite=True, verbose=False)

# 2) Deep-sleep-like slow waves at 200 Hz, UNFILTERED: 0.05 Hz drift + 50 Hz mains hum
fs = 200; t = t_axis(fs)
slow = (70 * np.sin(2 * np.pi * 1.0 * t + rng.uniform(0, 6)) + 20 * np.sin(2 * np.pi * 2.2 * t)
        + 40 * np.sin(2 * np.pi * 0.05 * t) + 15 * np.sin(2 * np.pi * 50 * t) + 8 * rng.standard_normal(len(t)))
np.savetxt(out / 'slow_waves_200hz_unfiltered.csv', slow, fmt='%.4f', header='uV', comments='')

# 3) Light-sleep-like: 4-6 Hz theta with 13 Hz spindle bursts every ~10 s, 100 Hz, .npy
fs = 100; t = t_axis(fs)
light = 18 * np.sin(2 * np.pi * 5 * t) + 10 * np.sin(2 * np.pi * 3 * t) + 7 * rng.standard_normal(len(t))
for c in np.arange(5, MIN5, 10) + rng.uniform(-2, 2, len(np.arange(5, MIN5, 10))):
    light += 30 * np.sin(2 * np.pi * 13 * t) * np.exp(-((t - c) ** 2) / 0.2)
np.save(out / 'theta_spindles_100hz.npy', light.astype(np.float32))

# 4) White noise, 100 Hz: no sleep structure at all -> the app should be unsure
fs = 100; t = t_axis(fs)
np.savetxt(out / 'white_noise_100hz.csv', 30 * rng.standard_normal(len(t)), fmt='%.4f', header='uV', comments='')

meta = [
    dict(file='alpha_eyes_closed_256hz.edf', source='Hand-built: 10 Hz alpha, EDF 256 Hz, channel Fp1-A2',
         fs=256, channel='', expected='Wake (relaxed, eyes closed)', filtered=False),
    dict(file='slow_waves_200hz_unfiltered.csv', source='Hand-built: 1 Hz waves + drift + 50 Hz hum, 200 Hz',
         fs=200, channel='', expected='N3 (deep sleep)', filtered=False),
    dict(file='theta_spindles_100hz.npy', source='Hand-built: theta + 13 Hz spindles, 100 Hz',
         fs=100, channel='', expected='N2 (spindles)', filtered=False),
    dict(file='white_noise_100hz.csv', source='Hand-built: white noise, 100 Hz',
         fs=100, channel='', expected='No stage: low confidence', filtered=False),
]
existing = out / 'inputs.json'
if existing.exists():                               # keep any real recordings you already listed
    keep = [m for m in json.loads(existing.read_text()) if m['file'] not in {x['file'] for x in meta}]
    meta = keep + meta
existing.write_text(json.dumps(meta, indent=2))
print('wrote', [m['file'] for m in meta])
