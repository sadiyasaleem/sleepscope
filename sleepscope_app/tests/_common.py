"""Shared helpers: every test talks to the real Flask app through its test client,
so requests go through the same route -> inference -> model path as the browser."""
import io
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
EVIDENCE = APP_DIR / 'evidence'
EVIDENCE.mkdir(exist_ok=True)

from app import app, scorer  # noqa: E402

client = app.test_client()


def post(path_or_bytes, filename=None, fs='100', channel='', filtered=False, route='/api/predict'):
    """POST a file (path or raw bytes) exactly as the browser form does."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes); data = p.read_bytes(); filename = filename or p.name
    else:
        data = path_or_bytes
    form = {'fs': fs, 'channel': channel}
    if filtered:
        form['already_filtered'] = '1'
    if filename is not None:
        form['eeg_file'] = (io.BytesIO(data), filename)
    return client.post(route, data=form, content_type='multipart/form-data')


def save(name, obj):
    (EVIDENCE / name).write_text(json.dumps(obj, indent=2) if not isinstance(obj, str) else obj)
