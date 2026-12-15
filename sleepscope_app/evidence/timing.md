CPU: Intel64 Family 6 Model 140 Stepping 1 (8 logical cores, torch threads 4), Windows 11 (10.0.26300), Python 3.13.9, torch 2.15.0+cpu. No GPU.

| What is timed | Median (ms) |
|---|---|
| model only: one 10-epoch window (5 min EEG) | 13.0 |
| full request: 5-min CSV via /api/predict | 44.5 |
| full request: 8-hour night .npy (960 epochs) | 1529.7 |
| one-off model load at start-up | 21.3 |
