"""Invalid inputs must give a clear message (HTTP 400/413), never a crash (500).

Run with pytest:   python -m pytest tests/test_invalid_inputs.py -v
or as a script:    python tests/test_invalid_inputs.py   (also writes evidence/invalid_inputs.md)
"""
import io

import numpy as np
import pytest

from _common import post, save

rng = np.random.default_rng(0)
good = '\n'.join(f'{v:.3f}' for v in 20 * rng.standard_normal(3000 * 2)).encode()

CASES = [
    ('No file selected',                 dict(path_or_bytes=b'', filename=None)),
    ('Wrong file type (.png)',           dict(path_or_bytes=b'\x89PNG\r\n\x1a\n' + bytes(200), filename='photo.png')),
    ('Wrong file type (.docx)',          dict(path_or_bytes=b'PK\x03\x04' + bytes(100), filename='report.docx')),
    ('Empty .csv (0 bytes)',             dict(path_or_bytes=b'', filename='empty.csv')),
    ('Blank .csv (only spaces/newlines)', dict(path_or_bytes=b'   \n\n  \n', filename='blank.csv')),
    ('Text that is not numbers',         dict(path_or_bytes=b'uV\nhello\nworld\n', filename='words.csv')),
    ('Too short (10 s)',                 dict(path_or_bytes='\n'.join(['1.0'] * 1000).encode(), filename='short.csv')),
    ('NaN values in the signal',         dict(path_or_bytes=good.replace(b'\n', b'\nnan\n', 3), filename='nan.csv')),
    ('Values in volts, not microvolts',  dict(path_or_bytes='\n'.join(f'{v:.8f}' for v in 2e-5 * rng.standard_normal(6000)).encode(), filename='volts.csv')),
    ('Sampling rate is not a number',    dict(path_or_bytes=good, filename='ok.csv', fs='fast')),
    ('Implausible sampling rate (5 Hz)', dict(path_or_bytes=good, filename='ok.csv', fs='5')),
    ('Fake .edf (text renamed)',         dict(path_or_bytes=b'this is not an edf file' * 20, filename='fake.edf')),
    ('Binary junk saved as .csv',        dict(path_or_bytes=bytes(range(256)) * 8, filename='junk.csv')),
    ('Flat line (all zeros)',            dict(path_or_bytes='\n'.join(['0'] * 6000).encode(), filename='flat.csv')),
    ('Wrong .npy shape (3-D)',           dict(path_or_bytes=None, filename='cube.npy')),
]


def _npy_cube():
    b = io.BytesIO(); np.save(b, np.zeros((2, 3, 4))); return b.getvalue()


def run_case(kw):
    kw = dict(kw)
    if kw['path_or_bytes'] is None:
        kw['path_or_bytes'] = _npy_cube()
    return post(**kw)


@pytest.mark.parametrize('name,kw', CASES, ids=[c[0] for c in CASES])
def test_invalid_input_gives_message(name, kw):
    r = run_case(kw)
    assert r.status_code in (400, 413), (name, r.status_code)
    assert r.get_json()['error']


def test_html_route_shows_message_not_crash():
    r = post(b'', filename='empty.csv', route='/predict')
    assert r.status_code == 400 and b"couldn't score that file" in r.data


def test_too_large_upload():
    r = post(b'1\n' * (26 * 1024 * 1024), filename='huge.csv')
    assert r.status_code == 413 and 'larger than 50 MB' in r.get_json()['error']


if __name__ == '__main__':
    md = ['| # | Invalid input | HTTP status | Message shown to the user |', '|---|---|---|---|']
    out = []
    for i, (name, kw) in enumerate(CASES + [('Upload larger than 50 MB', dict(path_or_bytes=b'1\n' * (26 * 1024 * 1024), filename='huge.csv'))], 1):
        r = run_case(kw)
        msg = r.get_json().get('error', '')
        out.append(dict(case=name, status=r.status_code, message=msg))
        md.append(f'| {i} | {name} | {r.status_code} | {msg} |')
        print(f'{r.status_code}  {name:<36} {msg[:90]}')
    crashes = [o for o in out if o['status'] >= 500]
    save('invalid_inputs.json', out)
    save('invalid_inputs.md', '\n'.join(md) + f'\n\n{len(out)} invalid inputs, {len(crashes)} crashes.\n')
    assert not crashes
