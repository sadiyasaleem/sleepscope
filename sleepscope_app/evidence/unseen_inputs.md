| Input (not from Sleep-EDF) | Source | Expected | Predicted (main stage) | Confidence | Stage mix | Uncertain |
|---|---|---|---|---|---|---|
| real_n3_fz_100hz.npy | REAL EEG: YASA example night, channel Fz, epochs 209-218 | N3 (published label) | **N3** | 0.74 | N3 100% | 0.0% |
| real_n2_fz_100hz.npy | REAL EEG: YASA example night, channel Fz, epochs 596-605 | N2 (published label) | **REM** | 0.85 | REM 100% | 0.0% |
| real_rem_fz_100hz.npy | REAL EEG: YASA example night, channel Fz, epochs 543-552 | REM (published label) | **REM** | 0.72 | N1 10%, REM 90% | 30.0% |
| alpha_eyes_closed_256hz.edf | Hand-built: 10 Hz alpha, EDF 256 Hz, channel Fp1-A2 | Wake (relaxed, eyes closed) | **Wake** | 0.87 | Wake 100% | 0.0% |
| slow_waves_200hz_unfiltered.csv | Hand-built: 1 Hz waves + drift + 50 Hz hum, 200 Hz | N3 (deep sleep) | **N3** | 0.87 | N3 100% | 0.0% |
| theta_spindles_100hz.npy | Hand-built: theta + 13 Hz spindles, 100 Hz | N2 (spindles) | **REM** | 0.99 | REM 100% | 0.0% |
| white_noise_100hz.csv | Hand-built: white noise, 100 Hz | No stage: low confidence | **REM** | 0.93 | REM 100% | 0.0% |
