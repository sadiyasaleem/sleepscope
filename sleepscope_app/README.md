# SleepScope: sleep-stage scoring app

A Flask web app that runs the SleepScope model (1D-CNN + BiLSTM, trained in the
Colab notebook) on a laptop CPU. Upload single-channel EEG; get a stage
(Wake, N1, N2, N3, REM) and a confidence for every 30-second epoch.

**Not a medical device.** A student prototype for learning about automatic sleep staging.

**The model in this repository was trained on synthetic data**, to check that the pipeline
works. On one real night it reaches a Cohen's kappa of only 0.28 (`evidence/real_night.md`),
so its labels on real EEG are not reliable.

## Folder layout

```
sleepscope_app/
├── app.py                 Flask routes only (/, /predict, /api/predict, /health)
├── inference.py           load artefacts, read files, preprocess, run the model
├── model.py               SleepNet, an exact copy of notebook section 5
├── artefacts/             unzip sleepscope_export.zip here (from notebook section 10)
│   ├── model_weights.pt   state_dict
│   ├── model_config.json  width, dropout, use_lstm, hidden, context L
│   ├── labels.json        0..4 -> Wake, N1, N2, N3, REM
│   ├── preprocessing.json fs, epoch length, band-pass, train-only scaler, artefact rules
│   ├── model_card.json    validation metrics quoted in the honest statement
│   └── parity/            3 CSV inputs + the notebook's probabilities for them
├── templates/, static/    the web pages
├── tests/                 parity, invalid inputs, unseen inputs, CPU timing
├── tools/                 screenshots, hand-built unseen test signals
├── unseen_inputs/         recordings that are not from Sleep-EDF + inputs.json
└── evidence/              test outputs (Markdown tables, JSON, screenshots)
```

## 1. Export from Colab (once)

1. Open `notebook/SleepScope_Notebook.ipynb` in Colab (GPU runtime) and choose Runtime > Run all.
   The last cell (section 10) is the export cell.
2. It writes `sleepscope_export/` and downloads `sleepscope_export.zip`.
3. Unzip it into `sleepscope_app/artefacts/`.

## 2. Install (Python 3.12 or newer)

Windows (PowerShell):

```powershell
cd sleepscope_app
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

macOS / Linux:

```bash
cd sleepscope_app
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Run the app

```bash
python app.py
```

Open <http://127.0.0.1:5000> in a browser. To try it, upload
`artefacts/parity/parity_1_*.csv` (sampling rate 100, tick "already band-pass filtered").

Check that it is up: `curl http://127.0.0.1:5000/health`

JSON API (in Windows PowerShell type `curl.exe` instead of `curl`): `curl -F "eeg_file=@artefacts/parity/parity_1_subject04.csv" -F "fs=100" -F "already_filtered=1" http://127.0.0.1:5000/api/predict`

## 4. Produce the testing evidence

Run from `sleepscope_app/` with the app stopped (the tests start their own copy):

```bash
python tests/parity_check.py                       # notebook vs app, 3 inputs, 3 decimal places
python tools/make_demo_unseen_inputs.py            # 4 hand-built signals (keeps your own entries)
python tests/unseen_inputs.py                      # scores everything listed in unseen_inputs/inputs.json
python tests/real_night.py                         # one real night vs its published hypnogram
python tests/test_invalid_inputs.py                # 16 bad inputs -> message, never a crash
python -m pytest tests/test_invalid_inputs.py -v   # same checks as unit tests
python tests/time_inference.py                     # CPU time for one prediction
python -m playwright install chromium              # once, for screenshots
python tools/take_screenshots.py                   # input, result and error screenshots
```

Every script writes a Markdown table to `evidence/` that can be pasted into the report.

### Real unseen inputs

`real_*` in `unseen_inputs/` come from the example night in YASA v0.6.3 (R. Vallat, BSD 3-Clause,
<https://github.com/raphaelvallat/yasa/tree/v0.6.3/notebooks>), channel Fz, 100 Hz, with its published
hypnogram. `tools/make_real_unseen_inputs.py` shows how the segments were cut.

More recordings can be added from other databases:

* CAP Sleep Database (PhysioNet, `capslpdb`): healthy controls `n1.edf` to `n5.edf`.
  Channel `Fp2-F4` (closest to Fpz-Cz), 512 Hz. Cut a 5-30 minute piece with a known
  hypnogram stage, or upload the whole night.
* DREAMS Subjects Database: EDF files with expert hypnograms; channel `Fp1-A1`.

Copy the file into `unseen_inputs/`, add an entry to `unseen_inputs/inputs.json`:

```json
{"file": "n1.edf", "source": "CAP Sleep Database (PhysioNet), healthy control n1",
 "fs": 512, "channel": "Fp2-F4", "expected": "see hypnogram", "filtered": false}
```

then run `python tests/unseen_inputs.py` again.

## Accepted input

| Format | Sampling rate | Units | Notes |
|---|---|---|---|
| `.edf` | read from file, any rate | volts in file, converted to µV | channel: Fpz-Cz if present, else first EEG channel, or type one |
| `.csv` / `.txt` | type it (default 100 Hz) | microvolts | one value per line, optional header, first column used |
| `.npy` | type it | microvolts | shape `(n_samples,)` or `(n_epochs, 3000)` |

Other rates are resampled to 100 Hz; the signal is band-passed 0.5-35 Hz unless the
"already filtered" box is ticked; epochs that are flat or above 400 µV
peak-to-peak are shown as artefacts and not scored, exactly as in the notebook.
