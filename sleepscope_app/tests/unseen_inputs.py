"""Unseen inputs: score every file in unseen_inputs/ (recordings that are NOT from Sleep-EDF).

Put each file in sleepscope_app/unseen_inputs/ and describe it in unseen_inputs/inputs.json:
  [{"file": "cap_n2_subject5.edf", "source": "CAP Sleep Database, PhysioNet", "fs": 512,
    "channel": "Fp2-F4", "expected": "N2 (hypnogram)", "filtered": false}, ...]
The script posts each file to /api/predict and writes evidence/unseen_inputs.md.
"""
import json

from _common import APP_DIR, post, save

folder = APP_DIR / 'unseen_inputs'
meta = json.loads((folder / 'inputs.json').read_text())
md = ['| Input (not from Sleep-EDF) | Source | Expected | Predicted (main stage) | Confidence | Stage mix | Uncertain |',
      '|---|---|---|---|---|---|---|']
out = []
for m in meta:
    r = post(folder / m['file'], fs=str(m.get('fs', 100)), channel=m.get('channel', ''), filtered=m.get('filtered', False))
    j = r.get_json()
    if r.status_code != 200:
        md.append(f'| {m["file"]} | {m["source"]} | {m["expected"]} | rejected: {j["error"]} | | | |')
        out.append(dict(m, status=r.status_code, error=j['error'])); continue
    s = j['summary']
    mix = ', '.join(f'{k} {v:.0f}%' for k, v in s['stage_percent'].items() if v > 0)
    md.append(f'| {m["file"]} | {m["source"]} | {m["expected"]} | **{s["main_stage"]}** | '
              f'{s["main_stage_confidence"]:.2f} | {mix} | {s["uncertain_percent"]}% |')
    out.append(dict(m, status=200, main_stage=s['main_stage'], confidence=s['main_stage_confidence'],
                    stage_percent=s['stage_percent'], uncertain_percent=s['uncertain_percent'], steps=s['steps']))
    print(f'{m["file"]:<34} -> {s["main_stage"]:<5} conf {s["main_stage_confidence"]:.2f}  ({mix})')
save('unseen_inputs.json', out)
save('unseen_inputs.md', '\n'.join(md) + '\n')
