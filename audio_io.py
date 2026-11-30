"""Audio I/O: WAV files, and live speaker / microphone access via sounddevice.

sounddevice is imported lazily so that offline tools (tests, sweep, decoding a
WAV) work on a machine without a working PortAudio / sound card.
"""
from __future__ import annotations

import threading
import time
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

import config


# --- WAV files ----------------------------------------------------------------

def to_int16(samples: np.ndarray) -> np.ndarray:
    """Float samples in [-1, 1] -> 16-bit integers (clipped, never wrapped)."""
    return np.clip(np.round(samples * 32767.0), -32768, 32767).astype(np.int16)


def write_wav(path, samples: np.ndarray, fs: int = config.SAMPLE_RATE) -> None:
    """Save mono float samples as a 16-bit PCM WAV file."""
    wavfile.write(str(path), fs, to_int16(np.asarray(samples, dtype=np.float64)))


def read_wav(path, target_fs: int = config.SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load a WAV as mono float64 in [-1, 1], resampled to target_fs if needed.

    Returns (samples, original_sample_rate).  Stereo is averaged to mono, so a
    phone recording or a laptop recording can be decoded directly.
    """
    fs, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:                                   # float32 / float64 WAVs are already in [-1, 1]
        x = data.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if fs != target_fs:
        g = gcd(int(fs), int(target_fs))
        x = resample_poly(x, target_fs // g, fs // g)
    return x, int(fs)


# --- level helpers --------------------------------------------------------------

def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def dbfs(value: float) -> float:
    """Linear level (1.0 = full scale) -> dB relative to full scale."""
    return 20.0 * np.log10(max(value, 1e-9))


# --- device selection -------------------------------------------------------------

class AudioError(RuntimeError):
    """Raised for missing / unusable audio hardware (message is user-presentable)."""


def _sd():
    try:
        import sounddevice as sd
        return sd
    except (ImportError, OSError) as exc:      # OSError: PortAudio library missing
        raise AudioError(f"Audio library not available: {exc}") from exc


def list_devices() -> str:
    """Printable table of audio devices (for --list-devices)."""
    sd = _sd()
    apis = sd.query_hostapis()
    lines = []
    for i, d in enumerate(sd.query_devices()):
        io = ("in " if d["max_input_channels"] else "   ") + ("out" if d["max_output_channels"] else "   ")
        lines.append(f"{i:>3}  {io}  {apis[d['hostapi']]['name']:<22} {d['name']}")
    return "\n".join(lines)


def candidate_devices(kind: str, device: int | str | None = None) -> list:
    """Return ordered list of candidate devices to try, completely avoiding WDM-KS.

    Preference order:
      1. Explicitly requested device (if provided)
      2. Windows WASAPI (modern, auto-converted)
      3. Windows DirectSound (standard shared mode, never exclusive-locks)
      4. MME (legacy shared fallback)
    """
    sd = _sd()
    if device is not None:
        return [device]

    candidates = []
    seen = set()

    def add(idx):
        if idx is not None and idx >= 0 and idx not in seen:
            try:
                d = sd.query_devices(idx)
                api = sd.query_hostapis(d["hostapi"])["name"]
                if "WDM-KS" not in api:
                    candidates.append(idx)
                    seen.add(idx)
            except Exception:
                pass

    try:
        # 1. Preferred host APIs in priority order
        for target in ("WASAPI", "DirectSound", "MME"):
            for api in sd.query_hostapis():
                if target.lower() in api["name"].lower():
                    add(api["default_input_device" if kind == "input" else "default_output_device"])

        # 2. Global sounddevice default (if not WDM-KS)
        def_idx = sd.default.device[0 if kind == "input" else 1]
        add(def_idx)

        # 3. Any available non-WDM-KS device with appropriate channels
        for i, d in enumerate(sd.query_devices()):
            ch = d["max_input_channels" if kind == "input" else "max_output_channels"]
            if ch > 0:
                add(i)
    except Exception:
        pass

    return candidates if candidates else [sd.query_devices(kind=kind)["index"]]


def default_device(kind: str, device: int | str | None = None):
    """Pick an input/output device.  kind is 'input' or 'output'.

    An explicit `device` wins.  Otherwise, on Windows, prefer WASAPI,
    DirectSound, or MME, completely avoiding WDM-KS.
    Raises AudioError when there is no such device (e.g. no microphone).
    """
    devs = candidate_devices(kind, device)
    if devs:
        return devs[0]
    what = "Microphone" if kind == "input" else "Speaker"
    raise AudioError(f"{what} not found")


def _stream_kwargs(device) -> dict:
    """Extra sounddevice arguments: WASAPI needs auto_convert to accept 44.1 kHz mono."""
    sd = _sd()
    kw = {"device": device}
    try:
        api = sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
        if "WASAPI" in api:
            kw["extra_settings"] = sd.WasapiSettings(auto_convert=True)
    except Exception:
        pass
    return kw


def play(samples, device=None, blocking: bool = True) -> None:
    """Play mono float samples through the speaker at config.SAMPLE_RATE.

    Automatically closes the stream when finished, and falls back to
    DirectSound / MME if WASAPI is busy or raises a driver error.
    """
    sd = _sd()
    candidates = candidate_devices("output", device)
    last_err = None
    data = np.asarray(samples, dtype=np.float32)

    for dev in candidates:
        try:
            sd.play(data, config.SAMPLE_RATE, **_stream_kwargs(dev))
            if blocking:
                sd.wait()
            return
        except sd.PortAudioError as exc:
            last_err = exc
            try:
                sd.stop()
            except Exception:
                pass
            continue
        finally:
            if blocking:
                try:
                    sd.stop()
                except Exception:
                    pass

    raise AudioError(f"Could not play audio: {last_err}") from last_err


def stop_playback() -> None:
    try:
        _sd().stop()
    except Exception:
        pass


class Recorder:
    """Background microphone recording with a live level readout.

    start() returns immediately; samples() returns everything recorded so far
    (mono float); level is the RMS of the most recent block (0..1).
    """

    def __init__(self, device=None):
        self._sd = _sd()
        self._dev = device
        self._blocks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.level = 0.0
        self.t0 = 0.0
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        block = indata[:, 0].astype(np.float64).copy()
        with self._lock:
            self._blocks.append(block)
        self.level = rms(block)

    def start(self) -> None:
        last_err = None
        for dev in candidate_devices("input", self._dev):
            try:
                self._stream = self._sd.InputStream(
                    samplerate=config.SAMPLE_RATE, channels=1, dtype="float32",
                    blocksize=int(config.SAMPLE_RATE * 0.05), callback=self._callback,
                    **_stream_kwargs(dev))
                self._stream.start()
                self._dev = dev
                self.t0 = time.time()
                return
            except self._sd.PortAudioError as exc:
                last_err = exc
                if self._stream is not None:
                    try:
                        self._stream.stop()
                        self._stream.close()
                    except Exception:
                        pass
                    self._stream = None
                continue

        raise AudioError(f"Could not open the microphone: {last_err}") from last_err

    def samples(self) -> np.ndarray:
        with self._lock:
            return np.concatenate(self._blocks) if self._blocks else np.zeros(0)

    def tail(self, n: int) -> np.ndarray:
        """The most recent n samples (cheap: only the last few blocks are copied)."""
        with self._lock:
            got, total = [], 0
            for block in reversed(self._blocks):
                got.append(block)
                total += len(block)
                if total >= n:
                    break
        return np.concatenate(got[::-1])[-n:] if got else np.zeros(0)

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        time.sleep(0.05)
        return self.samples()


def record(seconds: float, device=None) -> np.ndarray:
    """Blocking convenience: record `seconds` and return the samples."""
    rec = Recorder(device)
    rec.start()
    time.sleep(seconds)
    return rec.stop()
