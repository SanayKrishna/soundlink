"""SoundLink web UI (Flask).  Open the same page on both laptops.

    python app.py              # http://localhost:5000
    python app.py --demo       # simulated speaker/mic, for trying the UI alone

Order of use: press Listen on the receiving laptop FIRST, then Send on the other.
The page polls /api/status every 50 ms while an operation is running.
"""
from __future__ import annotations

import argparse
import hashlib
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

import audio_io
import config
import decoder
from analysis import save_spectrogram
from audio_io import AudioError
from encoder import encode_message, frame_duration_s
from framing import build_body_bits, effective_depth
from receive import listen

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
app = Flask(__name__)

DEMO = False
audio_lock = threading.Lock()            # only one audio operation at a time
_stop_listening = threading.Event()
S = {"state": "idle", "level": 0.0, "progress": 0.0, "preamble_found": False,
     "tones": [0.0, 0.0], "message": "", "result": None}      # shared with the worker threads


def _set(**kw) -> None:
    S.update(kw)


def _busy():
    return jsonify(error="Busy"), 409


# --- pages & static info -------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


def _fingerprint() -> str:
    """Short hash of every protocol setting in config.py.  Both laptops must show the same one."""
    items = sorted((k, repr(v)) for k, v in vars(config).items()
                   if k.isupper() and isinstance(v, (int, float, str, bool)))
    return hashlib.sha1(repr(items).encode()).hexdigest()[:6]


def _summary() -> str:
    coding = "no coding"
    if config.USE_HAMMING:
        coding = "Hamming(7,4)" + (f" + interleave {config.INTERLEAVE_DEPTH}" if config.INTERLEAVE_DEPTH > 1 else "")
    return f"{config.F0} / {config.F1} Hz \u00b7 {config.SYMBOL_MS} ms \u00b7 {coding}"


def _tone_levels(x: np.ndarray) -> list[float]:
    """Loudness at F0 and F1 in the last ~50 ms, each scaled to 0..1 (-75 dBFS -> 0, -30 dBFS -> 1)."""
    if len(x) < 512:
        return [0.0, 0.0]
    w = np.hanning(len(x))
    out = []
    for f in (config.F0, config.F1):
        amp = np.sqrt(decoder.goertzel_energy(x * w, f)) / (np.sum(w) / 2)
        out.append(float(np.clip((audio_io.dbfs(amp) + 75.0) / 45.0, 0.0, 1.0)))
    return out


@app.get("/api/config")
def api_config():
    return jsonify(max_payload=config.MAX_PAYLOAD, record_seconds=config.RECORD_SECONDS,
                   demo=DEMO, fingerprint=_fingerprint(), summary=_summary(),
                   f0=config.F0, f1=config.F1)


@app.get("/api/estimate")
def api_estimate():
    n = max(0, min(request.args.get("n", 0, type=int), config.MAX_PAYLOAD))
    return jsonify(seconds=frame_duration_s(n))


@app.get("/spectrogram.png")
def spectrogram():
    path = OUT / "spectrogram.png"
    if not path.exists():
        return ("", 404)
    resp = send_file(path, mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


# --- send ------------------------------------------------------------------------

def _send_worker(samples, duration) -> None:
    t0 = time.time()
    done = threading.Event()

    def tick():
        while not done.is_set():
            _set(progress=min(1.0, (time.time() - t0) / duration))
            time.sleep(0.05)

    threading.Thread(target=tick, daemon=True).start()
    try:
        audio_io.play(samples)
        _set(state="sent", progress=1.0, message="Sent")
    except AudioError as exc:
        _set(state="error", message=str(exc))
    finally:
        done.set()
        audio_lock.release()


@app.post("/api/send")
def api_send():
    text = (request.get_json(silent=True) or {}).get("text", "")
    payload = text.encode("utf-8")
    if not payload:
        return jsonify(error="Type a message first"), 400
    if len(payload) > config.MAX_PAYLOAD:
        return jsonify(error=f"Message too long ({len(payload)} / {config.MAX_PAYLOAD} bytes)"), 400
    if not audio_lock.acquire(blocking=False):
        return _busy()
    if DEMO:
        import demo_audio
        demo_audio.set_text(text)
    samples = encode_message(text, pad_silence=True)
    duration = frame_duration_s(len(payload), pad_silence=True)
    _set(state="sending", progress=0.0, level=0.0, preamble_found=False,
         message="Sending…", result=None)
    threading.Thread(target=_send_worker, args=(samples, duration), daemon=True).start()
    return jsonify(duration_s=duration,
                   lead_s=config.LEAD_SILENCE_MS / 1000, preamble_s=config.PREAMBLE_MS / 1000,
                   slot_s=(config.SYMBOL_MS + config.GUARD_MS) / 1000,
                   symbol_s=config.SYMBOL_MS / 1000,
                   bits=build_body_bits(payload, config.USE_HAMMING,
                                        effective_depth(config.USE_HAMMING)).tolist())


# --- listen ----------------------------------------------------------------------

def _result_json(res: decoder.DecodeResult) -> dict:
    messages = {
        decoder.OK: "",
        decoder.CRC_FAIL: "Corrupted — try again closer to the speaker",
        decoder.NO_PREAMBLE: "No signal heard — is the sender playing?",
        decoder.INCOMPLETE: "Signal cut off — try again",
        decoder.BAD_TEXT: "Corrupted — try again closer to the speaker",
    }
    return dict(
        status=res.status, ok=res.ok, text=res.text if res.ok else None,   # never text unless CRC passed
        crc_ok=res.crc_ok, bitrate=round(res.effective_bitrate, 1), corrections=res.corrections,
        duration_s=round(res.duration_s, 2), start_time_s=res.start_time_s,
        score=round(res.score, 3), hamming=config.USE_HAMMING, f0=config.F0, f1=config.F1,
        message=messages.get(res.status, ""), spectrogram_url="/spectrogram.png")


def _listen_worker() -> None:
    def on_tick(rec, found):
        _set(level=rec.level, preamble_found=found, tones=_tone_levels(rec.tail(2205)),
             progress=min(1.0, rec.elapsed / config.RECORD_SECONDS),
             state="receiving" if found else "listening",
             message="Receiving…" if found else
             "Listening… press Send on the other device")

    try:
        x, res = listen(config.RECORD_SECONDS, on_tick=on_tick,
                        should_stop=_stop_listening.is_set)
        if _stop_listening.is_set() and res.status == decoder.NO_PREAMBLE:
            _set(state="idle", message="Stopped", level=0.0, progress=0.0)
            return
        audio_io.write_wav(OUT / "received.wav", x)
        save_spectrogram(x, OUT / "spectrogram.png", start_time=res.start_time_s)
        r = _result_json(res)
        _set(state="done" if res.ok else "error", result=r, message=r["message"], level=0.0)
    except AudioError as exc:
        _set(state="error", message=str(exc), result=None, level=0.0)
    except Exception as exc:                                   # never leave the UI stuck
        _set(state="error", message=f"Unexpected error: {exc}", result=None, level=0.0)
    finally:
        audio_lock.release()


@app.post("/api/listen")
def api_listen():
    if not audio_lock.acquire(blocking=False):
        return _busy()
    if DEMO:
        import demo_audio
        demo_audio.state["corrupt"] = request.args.get("demo_corrupt") == "1"
        if request.args.get("demo_text"):
            demo_audio.set_text(request.args["demo_text"])
    _stop_listening.clear()
    _set(state="listening", level=0.0, progress=0.0, preamble_found=False, tones=[0.0, 0.0], result=None,
         message="Listening… press Send on the other device")
    threading.Thread(target=_listen_worker, daemon=True).start()
    return jsonify(ok=True, max_seconds=config.RECORD_SECONDS)


@app.post("/api/stop")
def api_stop():
    _stop_listening.set()
    return jsonify(ok=True)


# --- status / result -------------------------------------------------------------

@app.get("/api/status")
def api_status():
    return jsonify({k: S[k] for k in ("state", "level", "progress", "preamble_found", "tones", "message")})


@app.get("/api/result")
def api_result():
    if S["result"] is None:
        return jsonify(error="No result yet"), 404
    return jsonify(S["result"])


def main() -> None:
    global DEMO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--demo", action="store_true", help="simulated speaker and microphone")
    args = ap.parse_args()
    if args.demo:
        import demo_audio
        demo_audio.install()
        DEMO = True
        print("DEMO MODE: no real audio is played or recorded.")
    print(f"SoundLink UI: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
