| # | Invalid input | HTTP status | Message shown to the user |
|---|---|---|---|
| 1 | No file selected | 400 | No file was selected. Choose a .csv, .txt, .npy or .edf file. |
| 2 | Wrong file type (.png) | 400 | "photo.png" is a .png. SleepScope accepts EEG as .csv, .txt, .npy or .edf. |
| 3 | Wrong file type (.docx) | 400 | "report.docx" is a .docx. SleepScope accepts EEG as .csv, .txt, .npy or .edf. |
| 4 | Empty .csv (0 bytes) | 400 | "empty.csv" is empty. Upload at least 30 seconds of EEG. |
| 5 | Blank .csv (only spaces/newlines) | 400 | "blank.csv" is empty. Upload at least 30 seconds of EEG. |
| 6 | Text that is not numbers | 400 | Line 2 of "words.csv" is "hello", which is not a number. Use one EEG value (microvolts) per line; the first column is used. |
| 7 | Too short (10 s) | 400 | The signal is 10.0 s long. SleepScope needs at least one full 30-second epoch (ideally 5 minutes or more). |
| 8 | NaN values in the signal | 400 | The signal contains 3 missing or infinite values (NaN/inf). Fill or remove them first. |
| 9 | Values in volts, not microvolts | 400 | The values are tiny (all below 0.01). This looks like volts; SleepScope expects microvolts. Multiply by 1,000,000 and upload again. |
| 10 | Sampling rate is not a number | 400 | Sampling rate "fast" is not a number. Type a value in Hz, for example 100. |
| 11 | Implausible sampling rate (5 Hz) | 400 | Sampling rate 5 Hz is not plausible for EEG. Use a value between 50 and 2000 Hz. |
| 12 | Fake .edf (text renamed) | 400 | The .edf file could not be opened. It may be damaged or not a real EDF file. |
| 13 | Binary junk saved as .csv | 400 | "junk.csv" is not a text file. A .csv must contain one number per line. |
| 14 | Flat line (all zeros) | 400 | The signal is flat: every value is 0. The electrode may have been disconnected, so there is nothing to score. |
| 15 | Wrong .npy shape (3-D) | 400 | The .npy array has shape (2, 3, 4); expected one channel (n_samples,) or epochs (n_epochs, 3000). |
| 16 | Upload larger than 50 MB | 413 | That file is larger than 50 MB. Upload one night at a time, or save it as .npy or .edf (smaller). |

16 invalid inputs, 0 crashes.
