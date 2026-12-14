"""Parity check: the same three inputs give the same probabilities in the notebook and in the app.

Inputs : artefacts/parity/*.csv            (written by notebook section 10)
Expected: artefacts/parity/notebook_probs.json (the notebook's probabilities for those exact numbers)
Actual : POST each CSV to /api/predict, exactly as the browser would.
Pass   : every probability agrees to 3 decimal places (|difference| < 0.0005).
"""
import json

import numpy as np

from _common import APP_DIR, post, save, scorer

TOL = 5e-4
par_dir = APP_DIR / 'artefacts' / 'parity'
fixtures = json.loads((par_dir / 'notebook_probs.json').read_text())
labels = scorer.labels

rows, worst, md = [], 0.0, []
md.append('| Input | Epoch | Expert | Notebook P(' + ', '.join(labels) + ') | App P(' + ', '.join(labels) + ') | Max abs diff |')
md.append('|---|---|---|---|---|---|')
for fx in fixtures:
    resp = post(par_dir / fx['file'], filtered=True)          # the CSV is already band-passed, as in the notebook
    assert resp.status_code == 200, resp.get_json()
    app_P = np.array([[e['probs'][s] for s in labels] for e in resp.get_json()['epochs']])
    nb_P = np.array(fx['notebook_probs'])
    diff = np.abs(app_P - nb_P)
    worst = max(worst, float(diff.max()))
    same3 = bool((np.round(app_P, 3) == np.round(nb_P, 3)).all())
    rows.append(dict(file=fx['file'], epochs=len(nb_P), max_abs_diff=float(diff.max()),
                     identical_to_3dp=same3, predicted_app=[labels[i] for i in app_P.argmax(1)],
                     predicted_notebook=[labels[i] for i in nb_P.argmax(1)]))
    for i in sorted({0, len(nb_P) // 2, len(nb_P) - 1}):        # up to three epochs per input in the report table
        md.append(f'| {fx["file"]} | {i + 1} | {fx["expert"][i]} | '
                  + ' '.join(f'{v:.3f}' for v in nb_P[i]) + ' | '
                  + ' '.join(f'{v:.3f}' for v in app_P[i]) + f' | {diff[i].max():.1e} |')

ok = worst < TOL
summary = dict(inputs=len(fixtures), worst_abs_diff=worst, tolerance=TOL, passed=ok, per_input=rows)
save('parity.json', summary)
save('parity.md', '\n'.join(md) + f'\n\nWorst absolute difference over all {sum(r["epochs"] for r in rows)} '
     f'epochs x 5 classes: {worst:.2e} -> {"PASS" if ok else "FAIL"} (tolerance {TOL}).\n')
for r in rows:
    print(f'{r["file"]:<34} max |diff| = {r["max_abs_diff"]:.2e}   identical to 3 dp: {r["identical_to_3dp"]}')
print(f'\nWorst difference {worst:.2e}  ->  {"PASS" if ok else "FAIL"}')
assert ok
