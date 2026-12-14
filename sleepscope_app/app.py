"""SleepScope Flask app: routes only. All model logic is in inference.py.

Routes
    GET  /             upload form
    POST /predict      form upload  -> HTML result page
    POST /api/predict  same inputs  -> JSON (used by the parity and unseen-input tests)
    GET  /health       {"status": "ok"} once the model is loaded
"""
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from markupsafe import Markup

from inference import InputError, SleepScorer

HERE = Path(__file__).parent
ARTEFACTS = Path(os.environ.get('SLEEPSCOPE_ARTEFACTS', HERE / 'artefacts'))

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024        # 50 MB: about one night of 100 Hz EEG as CSV
scorer = SleepScorer(ARTEFACTS)                            # loaded once, at start-up


def _form_inputs():
    f = request.files.get('eeg_file')
    data = f.read() if f else b''
    name = f.filename if f else ''
    fs_txt = (request.form.get('fs') or '').strip()
    try:
        fs = float(fs_txt) if fs_txt else None
    except ValueError:
        raise InputError(f'Sampling rate "{fs_txt}" is not a number. Type a value in Hz, for example 100.')
    channel = (request.form.get('channel') or '').strip() or None
    filtered = request.form.get('already_filtered') in ('1', 'on', 'true')
    return data, name, fs, channel, filtered


def _hypnogram_svg(epochs, labels, width=860, height=190):
    """Server-side SVG: expert-style step plot of the predicted stage per epoch."""
    order = ['Wake', 'REM', 'N1', 'N2', 'N3']                # clinical display order, top to bottom
    left, right, top_, bottom = 52, 12, 12, 28
    n = len(epochs); w = (width - left - right) / max(n, 1)
    y = {s: top_ + i * (height - top_ - bottom) / 4 for i, s in enumerate(order)}
    parts = [f'<svg viewBox="0 0 {width} {height}" class="hypno" role="img" aria-label="Predicted hypnogram">']
    for s in order:
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y[s]:.1f}" y2="{y[s]:.1f}" class="grid"/>'
                     f'<text x="{left - 8}" y="{y[s] + 4:.1f}" text-anchor="end" class="axis">{s}</text>')
    for e in epochs:
        x0 = left + (e['index'] - 1) * w
        if e['status'] != 'scored':
            parts.append(f'<rect x="{x0:.1f}" y="{top_}" width="{max(w, 1):.1f}" height="{height - top_ - bottom}" class="art"/>')
            continue
        cls = 'seg unc' if e['uncertain'] else 'seg'
        parts.append(f'<rect x="{x0:.1f}" y="{y[e["stage"]] - 5:.1f}" width="{max(w, 1.2):.1f}" height="10" '
                     f'class="{cls} st-{e["stage"]}"><title>Epoch {e["index"]} ({e["start"]}): {e["stage"]}, '
                     f'confidence {e["confidence"]:.2f}</title></rect>')
    step = max(1, n // 8)
    short = n * 30 < 3600                                 # under an hour: label mm:ss, else hh:mm
    for i in range(0, n, step):
        lab = epochs[i]['start'][3:] if short else epochs[i]['start'][:5]
        parts.append(f'<text x="{left + i * w:.1f}" y="{height - 8}" class="axis">{lab}</text>')
    parts.append('</svg>')
    return Markup(''.join(parts))


@app.get('/')
def index():
    return render_template('index.html', card=scorer.card, statement=scorer.honest_statement())


@app.post('/predict')
def predict():
    try:
        result = scorer.score_bytes(*_form_inputs())
    except InputError as e:
        return render_template('index.html', card=scorer.card, statement=scorer.honest_statement(),
                               error=str(e)), 400
    return render_template('result.html', r=result, s=result['summary'], labels=scorer.labels,
                           card=scorer.card, statement=scorer.honest_statement(),
                           hypnogram=_hypnogram_svg(result['epochs'], scorer.labels))


@app.post('/api/predict')
def api_predict():
    try:
        result = scorer.score_bytes(*_form_inputs())
    except InputError as e:
        return jsonify(error=str(e)), 400
    result['statement'] = scorer.honest_statement()
    return jsonify(result)


@app.get('/health')
def health():
    return jsonify(status='ok', model=scorer.cfg['run_name'], data_source=scorer.card['data_source'])


@app.errorhandler(413)
def too_large(_):
    msg = 'That file is larger than 50 MB. Upload one night at a time, or save it as .npy or .edf (smaller).'
    if request.path.startswith('/api/'):
        return jsonify(error=msg), 413
    return render_template('index.html', card=scorer.card, statement=scorer.honest_statement(), error=msg), 413


@app.errorhandler(500)
def server_error(_):
    msg = 'Something went wrong while scoring this file. Nothing was saved. Please check the file and try again.'
    if request.path.startswith('/api/'):
        return jsonify(error=msg), 500
    return render_template('index.html', card=scorer.card, statement=scorer.honest_statement(), error=msg), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
