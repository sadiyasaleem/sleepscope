"""Screenshots for the report: input page, result page, and an invalid-input message.

Needs:  pip install playwright && python -m playwright install chromium
Run:    python tools/take_screenshots.py [file_to_score]   (default: first parity CSV)
Writes: evidence/screenshot_input.png, screenshot_result.png, screenshot_error.png
"""
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
from app import app  # noqa: E402

ev = APP_DIR / 'evidence'; ev.mkdir(exist_ok=True)
target = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((APP_DIR / 'artefacts' / 'parity').glob('*.csv'))[0]
fs = sys.argv[2] if len(sys.argv) > 2 else '100'

srv = make_server('127.0.0.1', 5055, app); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = 'http://127.0.0.1:5055/'
with sync_playwright() as p:
    try:
        browser = p.chromium.launch()
    except Exception:
        browser = p.chromium.launch(channel='chrome')       # fall back to installed Google Chrome
    page = browser.new_page(viewport={'width': 1100, 'height': 900}, device_scale_factor=2)

    page.goto(url)
    page.set_input_files('input[name=eeg_file]', str(target))
    page.fill('input[name=fs]', fs)
    if target.parent.name == 'parity':                     # parity CSVs are already band-passed in the notebook
        page.check('input[name=already_filtered]')
    page.screenshot(path=str(ev / 'screenshot_input.png'), full_page=True)

    page.click('button[type=submit]'); page.wait_for_selector('.headline')
    page.screenshot(path=str(ev / 'screenshot_result.png'), full_page=True)

    page.goto(url)
    bad = ev / 'holiday_photo.png'; bad.write_bytes(b'\x89PNG\r\n\x1a\n' + bytes(64))
    page.set_input_files('input[name=eeg_file]', str(bad))
    page.click('button[type=submit]'); page.wait_for_selector('.error')
    page.screenshot(path=str(ev / 'screenshot_error.png'), full_page=False)
    bad.unlink()
    browser.close()
srv.shutdown()
print('saved screenshots to', ev)
