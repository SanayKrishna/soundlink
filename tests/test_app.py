"""Flask API tests, using the simulated speaker/microphone (demo_audio)."""
import time

import pytest

import app as appmod
import config
import demo_audio


@pytest.fixture()
def client(monkeypatch):
    import audio_io
    for name in ("Recorder", "play", "stop_playback"):          # restore real functions afterwards
        monkeypatch.setattr(audio_io, name, getattr(audio_io, name))
    demo_audio.install()
    monkeypatch.setattr(appmod, "DEMO", True)
    appmod.S.update(state="idle", result=None, message="")
    return appmod.app.test_client()


def _wait_done(client, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get("/api/status").get_json()
        if s["state"] not in ("sending", "listening", "receiving"):
            return s
        time.sleep(0.1)
    raise TimeoutError


def test_page_is_self_contained(client):
    html = client.get("/").get_data(as_text=True)
    assert "SoundLink" in html
    assert "http://" not in html and "https://" not in html      # nothing fetched from the internet


def test_config_and_estimate(client):
    assert client.get("/api/config").get_json()["max_payload"] == config.MAX_PAYLOAD
    a = client.get("/api/estimate?n=5").get_json()["seconds"]
    b = client.get("/api/estimate?n=50").get_json()["seconds"]
    assert 0 < a < b


def test_send_validation(client):
    assert client.post("/api/send", json={"text": ""}).status_code == 400
    assert client.post("/api/send", json={"text": "x" * 300}).status_code == 400


def test_busy_returns_409(client):
    assert appmod.audio_lock.acquire(blocking=False)
    try:
        assert client.post("/api/send", json={"text": "hi"}).status_code == 409
        assert client.post("/api/listen").status_code == 409
    finally:
        appmod.audio_lock.release()


def test_no_result_yet(client):
    assert client.get("/api/result").status_code == 404


def test_listen_then_receive_demo_message(client):
    demo_audio.set_text("Hello")
    assert client.post("/api/listen").status_code == 200
    seen = set()
    t0 = time.time()
    while time.time() - t0 < 60:
        s = client.get("/api/status").get_json()
        seen.add(s["state"])
        if s["state"] not in ("listening", "receiving"):
            break
        time.sleep(0.1)
    assert "receiving" in seen                                    # preamble_found flipped the state
    r = client.get("/api/result").get_json()
    assert r["ok"] and r["text"] == "Hello" and r["status"] == "OK"
    assert r["corrections"] >= 0 and r["bitrate"] > 0
    assert client.get("/spectrogram.png").status_code == 200


def test_corrupted_result_never_contains_text(client):
    demo_audio.set_text("Secret words here")
    assert client.post("/api/listen?demo_corrupt=1").status_code == 200
    _wait_done(client)
    r = client.get("/api/result").get_json()
    assert r["status"] == "CRC_FAIL" and r["text"] is None and not r["ok"]
    assert "Corrupted" in r["message"]


def test_send_demo_runs_and_finishes(client):
    assert client.post("/api/send", json={"text": "Hi"}).status_code == 200
    assert client.post("/api/send", json={"text": "Hi"}).status_code == 409   # busy while playing
    s = _wait_done(client)
    assert s["state"] == "sent"


def test_config_has_fingerprint_and_summary(client):
    c = client.get("/api/config").get_json()
    assert len(c["fingerprint"]) == 6 and "1800" in c["summary"] and "2400" in c["summary"]
    assert c["fingerprint"] == client.get("/api/config").get_json()["fingerprint"]      # stable


def test_status_reports_tone_levels(client):
    s = client.get("/api/status").get_json()
    assert len(s["tones"]) == 2 and all(0.0 <= v <= 1.0 for v in s["tones"])


def test_tone_levels_pick_the_right_lane():
    import numpy as np
    t = np.arange(2205) / config.SAMPLE_RATE
    lo = appmod._tone_levels(0.1 * np.sin(2 * np.pi * config.F0 * t))
    hi = appmod._tone_levels(0.1 * np.sin(2 * np.pi * config.F1 * t))
    assert lo[0] > 0.5 > lo[1] and hi[1] > 0.5 > hi[0]
    assert appmod._tone_levels(np.zeros(2205)) == [0.0, 0.0]
