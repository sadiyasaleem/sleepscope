"""Score one whole real night (not from Sleep-EDF) and compare with its published hypnogram.

Writes evidence/real_night.md and evidence/real_night.json.
"""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from _common import APP_DIR, post, save, scorer

folder = APP_DIR / 'unseen_inputs'; labels = scorer.labels
y = np.loadtxt(folder / 'real_night_hypnogram.txt').astype(int)
r = post(folder / 'real_night_fz_100hz.npy'); assert r.status_code == 200, r.get_json()
j = r.get_json(); ep = j['epochs']; assert len(ep) == len(y)
ok = np.array([e['status'] == 'scored' for e in ep])
p = np.array([labels.index(e['stage']) if e['stage'] else -1 for e in ep])
Y, P = y[ok], p[ok]; conf = np.array([e['confidence'] for e in ep if e['status'] == 'scored'])
cm = confusion_matrix(Y, P, labels=range(5))
res = dict(epochs=len(y), scored=int(ok.sum()), artefact=int((~ok).sum()), accuracy=float(accuracy_score(Y, P)),
           kappa=float(cohen_kappa_score(Y, P)), mean_confidence=float(conf.mean()),
           mean_confidence_when_wrong=float(conf[Y != P].mean()), confusion=cm.tolist(), labels=labels)
md = ['| Published label | ' + ' | '.join(f'-> {s}' for s in labels) + ' | Correct |', '|---|' + '---|' * 6]
for i, s in enumerate(labels):
    md.append(f'| {s} | ' + ' | '.join(map(str, cm[i])) + f' | {100 * cm[i, i] / max(cm[i].sum(), 1):.0f}% |')
md.append(f'\n{res["scored"]} of {res["epochs"]} epochs scored ({res["artefact"]} rejected as artefacts). '
          f'Accuracy {res["accuracy"]:.3f}, Cohen\'s kappa {res["kappa"]:.3f}, mean confidence {res["mean_confidence"]:.2f} '
          f'({res["mean_confidence_when_wrong"]:.2f} on wrong epochs).')
save('real_night.json', res); save('real_night.md', '\n'.join(md) + '\n'); print('\n'.join(md))
