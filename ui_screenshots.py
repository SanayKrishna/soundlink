"""Capture a screenshot of every UI state into outputs/ui/ (development tool).

Starts `app.py --demo`, drives it with Playwright using the installed Microsoft
Edge, and checks the page makes no requests outside localhost (offline use).

    pip install playwright        # not needed to run SoundLink itself
    python ui_screenshots.py
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
OUT = ROOT / "outputs" / "ui"
PORT = 5057
BASE = f"http://127.0.0.1:{PORT}"
SIZES = [(1366, 768), (1920, 1080)]


def wait_idle(page, timeout=60000):
    page.wait_for_function("() => !document.getElementById('tab-send').disabled", timeout=timeout)


def run(browser, w, h, external):
    ctx = browser.new_context(viewport={"width": w, "height": h})
    page = ctx.new_page()
    page.on("request", lambda r: external.append(r.url) if not r.url.startswith(BASE) and not r.url.startswith("data:") else None)
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    shot = lambda name: page.screenshot(path=str(OUT / f"{name}_{w}x{h}.png"))

    page.goto(BASE + "/?demo_text=Meet%20at%205pm")
    page.wait_for_timeout(600)
    shot("1_idle")

    page.fill("#msg", "Hello")
    page.wait_for_timeout(400)
    shot("2_typed")
    page.click("#send")
    page.wait_for_timeout(3500)
    shot("3_sending")
    wait_idle(page)
    page.wait_for_timeout(300)

    page.click("#tab-listen")
    page.wait_for_timeout(400)
    shot("4_listen_idle")
    page.keyboard.press("Space")                       # Space toggles Listen
    page.wait_for_timeout(1500)
    shot("5_listening")
    page.wait_for_function("() => document.getElementById('status').textContent.startsWith('Receiving')", timeout=30000)
    page.wait_for_timeout(1500)
    shot("6_receiving")
    wait_idle(page)
    page.wait_for_timeout(1500)
    shot("7_success")
    page.click("#details-btn")
    page.wait_for_timeout(600)
    page.screenshot(path=str(OUT / f"8_details_{w}x{h}.png"), full_page=True)

    # CRC failure: load the page with ?demo_corrupt=1 so /api/listen is called with it
    page.goto(BASE + "/?demo_corrupt=1&demo_text=Secret%20words%20here")
    page.click("#tab-listen")
    page.click("#listen")
    wait_idle(page)
    page.wait_for_timeout(800)
    shot("9_crc_fail")
    ctx.close()
    return errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app.py"), "--demo", "--port", str(PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(BASE + "/api/config", timeout=1)
                break
            except Exception:
                time.sleep(0.2)
        external, errors = [], []
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            for w, h in SIZES:
                errors += run(browser, w, h, external)
            browser.close()
        print("external requests:", external or "none")
        print("console errors   :", errors or "none")
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
