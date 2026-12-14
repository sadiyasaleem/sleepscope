CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical cores, torch threads 2), Linux-6.18.44-fc-v1607-x86_64-with-glibc2.39, Python 3.13.18, torch 2.15.0+cu132. No GPU.

| What is timed | Median (ms) | Min (ms) | Max (ms) |
|---|---|---|---|
| model only: one 10-epoch window (5 min EEG) | 5.6 | 5.2 | 8.2 |
| full request: 5-min CSV via /api/predict | 15.4 | 14.9 | 22.9 |
| full request: 8-hour night .npy (960 epochs) | 671.2 | 654.7 | 706.0 |
| one-off model load at start-up | 7 | | |
