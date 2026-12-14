# =====================================================================
# 10. Export for deployment  (paste as the LAST cell of the notebook)
# ---------------------------------------------------------------------
# Writes everything the Flask app needs into sleepscope_export/ and zips it.
# Run it after section 8 (best_model / best_cfg exist). It does NOT touch the
# test people: parity inputs are taken from VALIDATION people only.
# =====================================================================
import shutil, platform, sklearn, scipy
EXPORT_DIR = 'sleepscope_export'
EXPORT_RUN = None          # None = best run on validation (section 7). Or a run name, e.g. 'B  CNN+BiLSTM (main)'
if EXPORT_RUN:
    best_name = EXPORT_RUN; best_model, best_cfg = models[best_name]
os.makedirs(f'{EXPORT_DIR}/parity', exist_ok=True)
best_model = best_model.cpu().eval()          # export on CPU so the laptop loads it as-is
DEVICE = 'cpu'                                # predict() below must run on the same device

# 1) Weights: state_dict only (no pickled classes, no optimizer state)
torch.save(best_model.state_dict(), f'{EXPORT_DIR}/model_weights.pt')

# 2) Model configuration: everything needed to rebuild SleepNet exactly
model_config = dict(
    architecture='SleepNet: 1D-CNN epoch encoder' + (' + BiLSTM over neighbouring epochs' if best_cfg['use_lstm'] else ''),
    width=best_cfg['width'], dropout=best_cfg['dropout'], use_lstm=best_cfg['use_lstm'],
    hidden=64, context_L=best_cfg['L'], n_classes=5,
    run_name=best_name, training_cfg=best_cfg,
    n_parameters=int(sum(p.numel() for p in best_model.parameters())),
    torch_version=torch.__version__)
json.dump(model_config, open(f'{EXPORT_DIR}/model_config.json', 'w'), indent=2)

# 3) Labels: index -> stage name, in the order of the model's 5 logits
json.dump({str(i): s for i, s in enumerate(STAGES)}, open(f'{EXPORT_DIR}/labels.json', 'w'), indent=2)

# 4) Preprocessing contract: the app must repeat these steps exactly
preprocessing = dict(
    channel='EEG Fpz-Cz', units='microvolts', fs=FS, epoch_sec=EPOCH_SEC, epoch_len=EPOCH_LEN,
    bandpass_hz=[0.5, 35.0], filter_impl='mne.filter.filter_data(fir_design="firwin"), applied to the whole recording',
    scaler=dict(mean=MU, std=SIGMA, fitted_on='train people only'), clip_z=[-10, 10],
    artefact_rules=dict(min_std_uv=0.5, max_ptp_uv=400.0, finite_only=True),
    uncertain_below=0.6)
json.dump(preprocessing, open(f'{EXPORT_DIR}/preprocessing.json', 'w'), indent=2)

# 5) Model card: the numbers the app quotes in its honest statement
row = results.set_index('run').loc[best_name]
model_card = dict(
    data_source=DATA_SOURCE,
    trained_on=(f'{len(split["train"])} people from Sleep-EDF Expanded (Sleep Cassette), channel Fpz-Cz'
                if DATA_SOURCE != 'synthetic' else f'{len(split["train"])} SYNTHETIC recordings (pipeline check only)'),
    validation_people=len(split['val']), validation_kappa=float(row.val_kappa),
    validation_accuracy=float(row.val_acc), validation_macro_f1=float(row.macro_F1),
    validation_N1_f1=float(row.N1_F1),
    intended_use='Teaching and research demo of automatic sleep staging. Not a medical device.',
    exported_at=time.strftime('%Y-%m-%d %H:%M'),
    environment=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                     sklearn=sklearn.__version__, scipy=scipy.__version__))
json.dump(model_card, open(f'{EXPORT_DIR}/model_card.json', 'w'), indent=2)

# 6) Parity fixtures: three 5-minute segments (10 epochs each) from VALIDATION people.
#    Saved as the app will receive them (CSV, microvolts, already band-passed) together with the
#    probabilities the notebook gives for exactly those numbers.
#    With 3+ validation people each input comes from a different person; otherwise from
#    different parts of the night (middle, first quarter, third quarter).
L, SEG = best_cfg['L'], 10; parity = []
picks = [(r, f) for f in (0.5, 0.25, 0.75) for r in split['val']][:3]
for j, (r, f) in enumerate(picks):
    s = int(len(r['y']) * f)
    seg = r['X'][s:s + SEG].astype(np.float32)             # (10, 3000) in microvolts
    fname = f'parity_{j + 1}_subject{r["subject"]}.csv'
    np.savetxt(f'{EXPORT_DIR}/parity/{fname}', seg.reshape(-1), fmt='%.6f', header='uV', comments='')
    seg = np.loadtxt(f'{EXPORT_DIR}/parity/{fname}', skiprows=1, dtype=np.float32).reshape(SEG, EPOCH_LEN)
    xs = np.clip((seg - MU) / SIGMA, -10, 10).astype(np.float32)
    P, _ = predict(best_model, [dict(Xs=xs, y=r['y'][s:s + SEG])], L)
    parity.append(dict(file=fname, subject=r['subject'], start_epoch=int(s),
                       expert=[STAGES[k] for k in r['y'][s:s + SEG]], notebook_probs=P.round(6).tolist()))
json.dump(parity, open(f'{EXPORT_DIR}/parity/notebook_probs.json', 'w'), indent=1)

# 7) Zip it and (in Colab) download it
shutil.make_archive(EXPORT_DIR, 'zip', EXPORT_DIR)
print('Exported:', sorted(os.listdir(EXPORT_DIR)), '->', EXPORT_DIR + '.zip')
try:
    from google.colab import files; files.download(EXPORT_DIR + '.zip')
except ImportError:
    pass
