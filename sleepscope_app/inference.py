"""SleepScope inference module.

Everything about the model lives here; nothing here knows about Flask.
    load the exported artefacts  ->  read an uploaded file  ->  repeat the
    notebook's preprocessing  ->  run SleepNet  ->  return plain Python dicts.

The Flask app (app.py) and the test scripts both call `SleepScorer.score_bytes`,
so the tests exercise exactly the code the browser uses.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import time
from math import gcd
from pathlib import Path

import mne  # imported at start-up so the first request is not slowed down
import numpy as np
import torch
import torch.nn.functional as F

from model import SleepNet

ALLOWED_EXTENSIONS = {'.csv', '.txt', '.npy', '.edf'}
MAX_HOURS = 24


class InputError(ValueError):
    """A problem with the user's input. The message is shown to the user as-is."""


def _fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    return f'{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}'


class SleepScorer:
    def __init__(self, artefact_dir: str | os.PathLike):
        d = Path(artefact_dir)
        need = ['model_weights.pt', 'model_config.json', 'labels.json', 'preprocessing.json', 'model_card.json']
        missing = [f for f in need if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f'Missing exported artefacts in {d}: {missing}. '
                                    'Run section 10 of the notebook and unzip sleepscope_export.zip here.')
        self.cfg = json.loads((d / 'model_config.json').read_text())
        self.pre = json.loads((d / 'preprocessing.json').read_text())
        self.card = json.loads((d / 'model_card.json').read_text())
        labels = json.loads((d / 'labels.json').read_text())
        self.labels = [labels[str(i)] for i in range(len(labels))]

        self.fs = int(self.pre['fs'])
        self.epoch_len = int(self.pre['epoch_len'])
        self.L = int(self.cfg['context_L'])
        self.mu = float(self.pre['scaler']['mean'])
        self.sigma = float(self.pre['scaler']['std'])
        self.lo, self.hi = self.pre['clip_z']
        self.rules = self.pre['artefact_rules']
        self.uncertain_below = float(self.pre['uncertain_below'])

        self.model = SleepNet(self.cfg['width'], self.cfg['dropout'], self.cfg['use_lstm'], self.cfg['hidden'])
        state = torch.load(d / 'model_weights.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(state)          # strict: fails loudly if model.py drifted
        self.model.eval()

    # ------------------------------------------------------------------ reading
    def read_signal(self, data: bytes, filename: str, fs: float | None, channel: str | None):
        """Return (signal in microvolts, sampling rate, note about the source)."""
        ext = Path(filename or '').suffix.lower()
        if not filename:
            raise InputError('No file was selected. Choose a .csv, .txt, .npy or .edf file.')
        if ext not in ALLOWED_EXTENSIONS:
            raise InputError(f'"{filename}" is a {ext or "file without an extension"}. '
                             'SleepScope accepts EEG as .csv, .txt, .npy or .edf.')
        if not data or not data.strip():
            raise InputError(f'"{filename}" is empty. Upload at least 30 seconds of EEG.')

        if ext == '.edf':
            return self._read_edf(data, channel)

        if ext == '.npy':
            try:
                x = np.load(io.BytesIO(data), allow_pickle=False)
            except Exception:
                raise InputError(f'"{filename}" could not be read as a NumPy .npy array.')
            if x.ndim == 2 and x.shape[1] == self.epoch_len:
                x = x.reshape(-1)
            if x.ndim != 1:
                raise InputError(f'The .npy array has shape {x.shape}; expected one channel '
                                 f'(n_samples,) or epochs (n_epochs, {self.epoch_len}).')
            if not np.issubdtype(x.dtype, np.number):
                raise InputError('The .npy array does not contain numbers.')
            note = 'NumPy array'
        else:  # .csv / .txt
            try:
                text = data.decode('utf-8-sig')
            except UnicodeDecodeError:
                raise InputError(f'"{filename}" is not a text file. A .csv must contain one number per line.')
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if not lines:
                raise InputError(f'"{filename}" has no data rows.')
            first = lines[0].replace(';', ',').split(',')[0].split()[0] if lines[0] else ''
            try:
                float(first); header = False
            except ValueError:
                header = True
            rows = lines[1:] if header else lines
            if not rows:
                raise InputError(f'"{filename}" has a header line but no data rows.')
            vals = []
            for k, ln in enumerate(rows, start=2 if header else 1):
                tok = ln.replace(';', ',').split(',')[0].split()[0]
                try:
                    vals.append(float(tok))
                except ValueError:
                    raise InputError(f'Line {k} of "{filename}" is "{ln[:40]}", which is not a number. '
                                     'Use one EEG value (microvolts) per line; the first column is used.')
            x = np.asarray(vals)
            note = 'text file, first column'
        if fs is None:
            raise InputError('Enter the sampling rate (Hz) for .csv, .txt and .npy files.')
        return x.astype(np.float64), float(fs), note

    def _read_edf(self, data: bytes, channel: str | None):
        import mne
        mne.set_log_level('ERROR')
        with tempfile.NamedTemporaryFile(suffix='.edf', delete=False) as tmp:
            tmp.write(data); path = tmp.name
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        except Exception:
            raise InputError('The .edf file could not be opened. It may be damaged or not a real EDF file.')
        finally:
            os.unlink(path)
        names = raw.ch_names
        if channel:
            if channel not in names:
                raise InputError(f'Channel "{channel}" is not in this EDF. Available: {", ".join(names[:12])}')
            pick = channel
        elif self.pre['channel'] in names:
            pick = self.pre['channel']
        else:
            eeg = [c for c in names if 'EEG' in c.upper()]
            if not eeg:
                raise InputError(f'No EEG channel found. Type a channel name. Available: {", ".join(names[:12])}')
            pick = eeg[0]
        x = raw.get_data(picks=[pick])[0] * 1e6          # volts -> microvolts (as in the notebook)
        return x, float(raw.info['sfreq']), f'EDF channel "{pick}"'

    # ------------------------------------------------------------ preprocessing
    def preprocess(self, x: np.ndarray, fs: float, already_filtered: bool):
        if not np.isfinite(fs) or not (50 <= fs <= 2000):
            raise InputError(f'Sampling rate {fs:g} Hz is not plausible for EEG. Use a value between 50 and 2000 Hz.')
        n_bad = int((~np.isfinite(x)).sum())
        if n_bad:
            raise InputError(f'The signal contains {n_bad} missing or infinite values (NaN/inf). Fill or remove them first.')
        if len(x) / fs < self.pre['epoch_sec']:
            raise InputError(f'The signal is {len(x) / fs:.1f} s long. SleepScope needs at least one full '
                             f'{self.pre["epoch_sec"]}-second epoch (ideally 5 minutes or more).')
        if len(x) / fs > MAX_HOURS * 3600:
            raise InputError(f'The signal is longer than {MAX_HOURS} hours. Upload one night at a time.')
        if np.ptp(x) == 0:
            raise InputError(f'The signal is flat: every value is {x[0]:g}. The electrode may have been '
                             'disconnected, so there is nothing to score.')
        if np.nanmax(np.abs(x)) < 0.01:
            raise InputError('The values are tiny (all below 0.01). This looks like volts; SleepScope expects '
                             'microvolts. Multiply by 1,000,000 and upload again.')

        steps = []
        if int(round(fs)) != self.fs:
            from scipy.signal import resample_poly
            f = int(round(fs)); g = gcd(self.fs, f)
            x = resample_poly(x, self.fs // g, f // g)
            steps.append(f'resampled {fs:g} Hz -> {self.fs} Hz')
        if not already_filtered:
            import mne
            lo, hi = self.pre['bandpass_hz']
            x = mne.filter.filter_data(x.astype(np.float64), self.fs, lo, hi, fir_design='firwin', verbose=False)
            steps.append(f'band-pass {lo:g}-{hi:g} Hz')

        n = len(x) // self.epoch_len
        dropped_sec = (len(x) - n * self.epoch_len) / self.fs
        X = x[: n * self.epoch_len].reshape(n, self.epoch_len).astype(np.float32)

        keep = ((X.std(1) >= self.rules['min_std_uv']) & (np.ptp(X, axis=1) <= self.rules['max_ptp_uv'])
                & np.isfinite(X).all(1))
        if not keep.any():
            raise InputError('Every epoch is flat or above 400 µV peak-to-peak, so nothing can be scored. '
                             'Check that the file is EEG in microvolts.')
        steps.append(f'{n} epochs of {self.pre["epoch_sec"]} s; {int((~keep).sum())} artefact epochs skipped')
        return X, keep, steps, dropped_sec

    # ---------------------------------------------------------------- the model
    @torch.inference_mode()
    def predict_proba(self, X_uv: np.ndarray) -> np.ndarray:
        """Same algorithm as notebook `predict`: windows of L epochs, overlapping windows averaged."""
        Xs = np.clip((X_uv - self.mu) / self.sigma, self.lo, self.hi).astype(np.float32)
        n, L = len(Xs), self.L
        starts = list(range(0, max(n - L, 0) + 1, L))
        if starts[-1] + L < n:
            starts.append(n - L)
        acc, cnt = np.zeros((n, 5)), np.zeros(n)
        for s in starts:
            x = torch.from_numpy(Xs[s:s + L][None])
            acc[s:s + L] += F.softmax(self.model(x), -1)[0].numpy(); cnt[s:s + L] += 1
        return acc / cnt[:, None]

    # ------------------------------------------------------------- whole request
    def score_bytes(self, data: bytes, filename: str, fs: float | None = 100,
                    channel: str | None = None, already_filtered: bool = False) -> dict:
        t0 = time.perf_counter()
        x, fs_in, source = self.read_signal(data, filename, fs, channel)
        X, keep, steps, dropped_sec = self.preprocess(x, fs_in, already_filtered)
        t1 = time.perf_counter()
        P = self.predict_proba(X[keep])
        t2 = time.perf_counter()

        epochs, k = [], 0
        for i in range(len(X)):
            row = dict(index=i + 1, start=_fmt_time(i * self.pre['epoch_sec']))
            if keep[i]:
                p = P[k]; k += 1; c = int(p.argmax())
                row.update(status='scored', stage=self.labels[c], confidence=float(p[c]),
                           uncertain=bool(p[c] < self.uncertain_below),
                           probs={self.labels[j]: float(p[j]) for j in range(5)})
            else:
                row.update(status='artefact', stage=None, confidence=None, uncertain=None, probs=None)
            epochs.append(row)

        scored = [e for e in epochs if e['status'] == 'scored']
        counts = {s: sum(e['stage'] == s for e in scored) for s in self.labels}
        top = max(counts, key=counts.get)
        top_conf = float(np.mean([e['confidence'] for e in scored if e['stage'] == top]))
        summary = dict(
            filename=filename, source=source, fs_in=fs_in, duration=_fmt_time(len(X) * self.pre['epoch_sec']),
            n_epochs=len(X), n_scored=len(scored), n_artefact=len(X) - len(scored),
            dropped_tail_sec=round(dropped_sec, 1), steps=steps,
            stage_percent={s: round(100 * c / len(scored), 1) for s, c in counts.items()},
            main_stage=top, main_stage_confidence=top_conf,
            mean_confidence=float(np.mean([e['confidence'] for e in scored])),
            uncertain_percent=round(100 * np.mean([e['uncertain'] for e in scored]), 1),
            preprocess_ms=round(1000 * (t1 - t0), 1), model_ms=round(1000 * (t2 - t1), 1),
            short_context=len(scored) < self.L)
        return dict(summary=summary, epochs=epochs)

    def honest_statement(self) -> str:
        c = self.card
        if c['data_source'] == 'synthetic':
            trained = (f'This model was trained on {c["trained_on"].split()[0]} synthetic recordings only, to check that the '
                       'pipeline works, so its labels on real EEG are not reliable.')
        else:
            trained = (f'This model was trained on {c["trained_on"]}, and reached Cohen\'s kappa '
                       f'{c["validation_kappa"]:.2f} on {c["validation_people"]} validation people.')
        return ('SleepScope is a student prototype for learning about automatic sleep staging. ' + trained +
                ' It is not a medical device and must not be used to diagnose a sleep disorder. Epochs with '
                f'confidence below {self.uncertain_below:.1f} are flagged, but a high confidence does not prove '
                'that a label is right, or that the input is sleep EEG at all.')
