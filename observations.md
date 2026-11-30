# Observations

One block per stage: **Predict** (what I expected before running), **Run** (actual output), **Interpret**
(why), **Limitation**. Numbers come from the commands shown. Cells marked **TO FILL (your run)** need the two
laptops, which I could not test; I have not invented values for them.

---

## Stage 1 - Offline BFSK encoder/decoder (WAV only)

**Predict.** A clean WAV decodes exactly: the only possible errors are timing/rounding mistakes. Two tones
1800/2400 Hz should show as two bands in a spectrogram; the faded edges should leave no clicks.

**Run.**
```
> python encoder.py "Hello SoundLink" -o message.wav --raw
wrote message.wav: 7.20 s            (15 bytes = 120 bits x 60 ms)
> python decoder.py message.wav --raw
Hello SoundLink
> pytest tests/test_bits.py tests/test_roundtrip.py      -> 29 passed
```
Round trip is exact for 20/50/100 ms symbols, ASCII, unicode (`héllo ✓ 日本`), 1 and 200+ characters. The WAV is
44100 Hz, mono, 16-bit, peak below full scale. The first beep's strongest FFT bin is within 5 Hz of 1800 Hz, the
second within 5 Hz of 2400 Hz.

**Interpret.** A clean channel has no noise, so a two-way energy comparison is never close. Because each tone
starts and ends at amplitude 0 and the guard gap is exactly silent, the decoder's windows contain only one tone
each. The test that adds noise to the outer 15% of each window and still decodes shows the "central 70%" rule
really does ignore the edges.

**Limitation.** With no preamble the decoder must be told that the signal starts at sample 0, and it cannot tell
a message from silence (it decodes silence as arbitrary bits). Stage 2 fixes the first part.

---

## Stage 2 - Framing, preamble and CRC

**Predict.** Cross-correlating with the chirp finds the start to within a few samples even after random
silence; the correlation score is about 1.0 on a clean file and falls as noise rises; pure noise or the FSK
tones alone should not trigger detection. Any corrupted frame must give a CRC FAIL, never wrong text.

**Run.**
```
> python decoder.py message.wav            (message.wav now has 0.5 s silence before and after)
Detected start : 0.500 s (preamble score 1.00)
Bitrate        : 7.8 bps effective (15 payload bytes in 15.42 s)
Corrections    : 0
CRC            : PASS
Message        : Hello SoundLink
```
Tests (`test_crc.py`, `test_sync.py`): start found within 3 samples after 0 / 0.37 / 1.5 / 3 s of silence with noise;
no detection in white noise, in silence, or in a recording that only contains FSK tones; CRC-16 check value
`crc16("123456789") = 0x29B1`; every single-bit flip is detected; wiping 12 symbols produces `CRC FAIL` with
`CORRUPTED — REVIEW` and no text in the output; a truncated recording reports `INCOMPLETE`; a recording 50 times
quieter still decodes.

**Interpret.** Dividing the correlation by the local energy makes the score volume-independent (1.0 = perfect
match), so a single threshold (0.25) works for loud and quiet recordings. The chirp's autocorrelation is sharp
because it covers 2 kHz of bandwidth: peak width about 1/2000 s. A 16-bit CRC misses a random corruption with
probability 1/65536, so a "PASS" is trustworthy.

**Limitation.** A length byte that gets corrupted may announce a frame that never ends ("INCOMPLETE"), or the wrong
size; the receiver then waits (capped at 120 s in `receive.py`). The first version of the frame has no protection
for that byte except the CRC.

---

## Stage 3 - Simulated noisy channel

**Predict.** Averaging a 35 ms window concentrates a tone's energy into one DFT bin about 1/28 Hz wide while white
noise spreads across 22 kHz. That is roughly 27 dB of processing gain, so I expected errors only at about -15 dB
or lower, **not** in the requested 20 -> 0 dB range. Longer symbols should be more robust (more energy per bit).

**Run.** `python sweep.py` (23 SNR points from 20 to -24 dB, 3 symbol lengths, 30 messages of 20 characters each).
BER is measured with the frame start taken from the simulator, so it isolates the demodulator from
synchronisation; `sync_rate` and `crc_pass_rate` use the real preamble search.

| SNR | 20 ms BER | 50 ms BER | 100 ms BER | CRC pass (all) |
|----:|---------:|---------:|----------:|---------------:|
| 20 .. -10 dB | 0 | 0 | 0 | 100% |
| -14 dB | 0.0004 | 0 | 0 | 93% / 0% / 0% (20/50/100 ms; preamble not detected) |
| -16 dB | 0.0027 | 0.0002 | 0 | 0% |
| -20 dB | 0.057 | 0.015 | 0.0009 | 0% |
| -24 dB | 0.203 | 0.123 | 0.046 | 0% |

`outputs/ber_curve.png` (20 -> 0 dB) is a flat zero line, as predicted; `outputs/ber_curve_extended.png` shows the knee.

**Interpret.** The knee sits near -14 dB (20 ms), -16 dB (50 ms), -20 dB (100 ms): a 5x longer symbol gains
about 6-7 dB, as expected from 10·log10(100/20) = 7 dB. The CRC pass rate falls off earlier than the BER because
**the preamble search is the bottleneck**: with the 0.25 threshold the chirp is no longer detected at about
-13 dB. The simulator is the best case: white noise only.

**Limitation.** No echo, no frequency-dependent loss, no clock offset, and the SNR is defined over the whole transmitted
frame. Real rooms have non-white noise and bursts, which hurt much more. The 20 -> 0 dB range requested is not
informative here, which is why I added the extended range.

---

## Stage 4 - Hamming(7,4) error correction

**Predict.** Every single-bit error per 7-bit block is repaired, so at BER around 1e-3 to 1e-2 the corrected BER
should drop clearly; at BER around 0.1-0.2 two errors per block become common and Hamming stops helping. The price
is 7/4 more airtime (payload bitrate x 4/7).

**Run.** `python sweep.py --hamming both`; unit tests: all 16 nibbles x 7 error positions are corrected and counted,
a double error is not silently reported as clean, one flip per block survives end to end.

| SNR | 20 ms off -> on | 50 ms off -> on | 100 ms off -> on |
|----:|----------------:|----------------:|-----------------:|
| -16 dB | 0.0027 -> 0 | 0.0002 -> 0 | 0 -> 0 |
| -18 dB | 0.0172 -> 0.0034 | 0.0022 -> 0 | 0 -> 0 |
| -20 dB | 0.0572 -> 0.0255 | 0.0150 -> 0.0024 | 0.0009 -> 0 |
| -22 dB | 0.128 -> 0.099 | 0.051 -> 0.020 | 0.013 -> 0.0018 |
| -24 dB | 0.203 -> 0.206 | 0.123 -> 0.087 | 0.046 -> 0.016 |

Throughput cost (20-byte message, `outputs/throughput.csv`): 20 ms 27.5 -> 16.1 bps, 50 ms 14.1 -> 8.2 bps,
100 ms 7.8 -> 4.5 bps (x 0.58). See `outputs/ber_hamming.png`.

**Interpret.** Hamming turns "one error" into "no error" but needs errors to be rare *and spread out*. At -20 dB and 50 ms
the raw BER of 1.5% becomes 0.24%; at -24 dB and 20 ms the raw BER is 20%, blocks contain several errors and the code
does nothing. Remember that none of this extends the range in which the *preamble* is detected (about -13 dB), so in the
simulation Hamming does not change the CRC pass rate; it would matter where the preamble is strong but individual
symbols are damaged - e.g. a click or echo - which is the situation in a real room.

**Limitation.** Noise in a room arrives in bursts, and adjacent errors fall in the same block, which Hamming cannot fix
(see Stage 5: this happened). An interleaver would spread bursts across blocks; it is implemented and measured in Stage 5b.

---

## Stage 5 - Live over the air

**Predict.** A speaker 20-30 cm from the microphone of the same laptop is a very good channel (high SNR), so I expected
a PASS, perhaps with the odd Hamming correction caused by room echo; the spectrogram should show the chirp followed
by two rows of bursts at 1800 and 2400 Hz.

**Run (one laptop: own speaker -> own microphone, Realtek, WASAPI).**
```
> python mictest.py
  RMS -38.1 dBFS, peak -22.5 dBFS (background)
  tone at 2000 Hz -27.5 dBFS vs background -90.9 dBFS -> 63.4 dB   PASS
> python receive.py        (then, in another terminal)  python send.py "Hello SoundLink"
 run 1:  start 1.979 s, preamble score 0.63, peak -0.3 dBFS, Corrections 1, CRC PASS, 7.8 bps  (see below)
 run 2 ("Test two"):  start 2.227 s, score 0.58, peak -6.1 dBFS, Corrections 0, CRC PASS, 6.7 bps
```
An earlier run of the same message **failed**: preamble found (score 0.64) but `CRC FAIL`, `Corrections: 1`, and
`CORRUPTED — REVIEW` was printed with no text. Analysis of the saved recording: only **2 of 252** transmitted bits were
wrong, and they were two *adjacent* bits (positions 123 and 124, at t = 9.79 s and 9.85 s) in the **same** Hamming block,
so the code could not repair them. At that moment a long simulation sweep was using the CPU; I did not verify whether that
caused the glitch. The two later runs, with an idle CPU, passed (the first one needed one correction).

Two-laptop results: **TO FILL (your run)** - distance, volume, start time, score, corrections, CRC, bitrate, spectrogram.

**Interpret.** The microphone hears pure tones fine (63 dB above background), so no audio-enhancement problem on this
machine. Peak -0.3 dBFS in run 1 means the mic input was almost clipping: the speaker was too close/too loud, which
also explains the preamble score of only 0.6 instead of about 1.0 (distortion and echo). The failure is the burst
effect predicted in Stage 4.

**Limitation.** A single laptop is not a real test: speaker and microphone are a few centimetres apart and share a
clock. Over a real distance the SNR is lower and echo is stronger.

---

## Stage 5b - Burst errors: block interleaver, echo and burst channel

**Predict.** The failed live run (Stage 5) was two adjacent wrong bits inside one Hamming block, so a block
interleaver should fix exactly that case. With depth 7, *any* burst of up to 7 adjacent damaged symbols puts at
most one error in each codeword, so I expected 100% CRC pass for N = 1..7 and a collapse beyond 7. Plain Hamming should
survive only N = 1 (and N = 2 only if the two bits happen to straddle a block boundary, about 1 in 7). No coding should
fail for every N >= 1. A single -10 dB echo should not matter, because the right tone is 10 dB stronger than the echo of
the previous one.

**Run.** `python burst_sweep.py` (40 messages of 20 characters per point, 20 dB white noise, random delay and volume, one
echo of 20-80 ms at -10 dB, one burst at a random position; same messages and bursts for the three schemes).
CRC pass rate; see `outputs/burst_comparison.png` and `outputs/burst_results.csv`:

| burst N | inverted symbols: none / Hamming / Hamming+interleaver | loud-noise bursts: none / Hamming / Hamming+interleaver |
|--------:|:------------------------------------------------------:|:--------------------------------------------------------:|
| 0 | 100% / 100% / 100% | 100% / 100% / 100% |
| 1 | 0% / 100% / 100% | 33% / 90% / 100% |
| 2 | 0% / 7% / 100% | 33% / 68% / 100% |
| 4 | 0% / 0% / 100% | 5% / 38% / 100% |
| 7 | 0% / 0% / 100% | 3% / 12% / 97% |
| 8 | 0% / 0% / 35% | 0% / 10% / 72% |
| 11 | 0% / 0% / 30% | 0% / 3% / 42% |
| 14 | 0% / 0% / 7% | 0% / 0% / 15% |

Echo only (60 ms delay, no burst): echoes of -10, -6 and -3 dB: 100% for all three schemes; **0 dB: 0% for all three**.

Regression test (`tests/test_interleave.py`): the logged failure (on-air bits 123 and 124 of "Hello SoundLink" with Hamming) is
re-created with `flip_symbols`. Without the interleaver it gives `CRC_FAIL` and no text, as observed; with the default depth 7 it decodes
the exact text with `corrections == 2` (one in each of two blocks). Unit tests also show that for every start position and every burst length
1..7, all data comes back and the corrections equal the burst length. The whole suite (294 tests) passes.

**Interpret.** Hamming + interleaver reaches the predicted 100% up to N = 7 for inverted symbols and 97-100% for noise bursts, then
falls: beyond 7, a burst puts two bits into some codeword and Hamming cannot repair that. The 25-35% that still pass at N = 8-11 are not luck.
This 20-byte message has 46 codewords, so its last interleaver group is 11 codewords instead of 7, and a burst that lies entirely in that group
is still safe (about a quarter of the positions). Plain Hamming passed N = 2 in 3 of 40 runs (7%), close to the 1/7 expected from the boundary straddle.

The echo shows up in one place. The noise bursts are louder than the signal, so their own -10 dB echo is also louder than the signal and damages the
*next* symbol: the single-symbol noise burst that defeated plain Hamming in 4 of 40 runs produced two wrong adjacent bits each time (checked in the
recording). So an echo widens a loud burst by a symbol or two. An inverted-symbol burst is not widened, because the echo of a normal tone is 10 dB below the
right one. The 0 dB echo kills everything because the echo of the previous symbol is as strong as the current one, so the decision is a coin flip whenever two
neighbouring bits differ. That is a different failure from a burst and no coding scheme here helps.

The price of the interleaver is no extra airtime for normal messages (same number of bits, only reordered). The receiver needs the first 7 codewords before it
can read the length byte; an empty payload is padded by one codeword.

**Limitation.** Bursts longer than the depth are still lost, and a payload under 4 bytes ends in a shorter group that guards only against shorter bursts.
A larger depth in `config.py` would help against longer bursts but must be the same on both laptops. The simulated burst is a model: a real cough or door slam is not a clean
run of N damaged symbols, and I have not re-measured the real over-the-air failure rate with the interleaver on. **TO FILL (your run)**: repeat the Stage 5 test over the air.

---

## Stage 6 - Flask UI

**Predict.** The page works without a network; the busy lock stops two operations at the same time; a CRC failure never
shows text. After the rework: the signal display should show the same two lanes the spectrogram shows (1800 Hz and 2400 Hz), so a
viewer can see what the modem does.

**Run.** `python app.py --demo` (simulated speaker/mic) driven with Playwright in Microsoft Edge at 1366x768 and 1920x1080:
- `ui_screenshots.py` made every state in `outputs/ui/` (idle, typed, sending, listen idle, listening, receiving,
  success, details open, CRC fail), at both sizes;
- external requests: none; console errors: none;
- Lighthouse 12 (Edge headless, idle page only): **Accessibility 100**, Best practices 0.96. Its only finding was text below 12 px (the footer at
  11 px); I raised it to 12 px but did not re-run Lighthouse;
- API tests (`tests/test_app.py`, 11 tests): 409 "Busy" when the audio lock is taken, validation, listen -> `receiving` state ->
  `Hello` decoded, corrupted -> `CRC_FAIL` with `text: null`, tone levels per lane, a stable config fingerprint.
The whole suite (294 tests) passes.

**What the rework changed.** My critique of the first version: an empty, uninformative signal display; status text only; unclear what to do first;
a muddy disabled button; a focus ring that boxed the whole text field.
- The signal display is two lanes, 2400 Hz above 1800 Hz. Sending shows the real symbol sequence scrolling past a playhead (a tick on the upper
  lane is a 1, on the lower lane a 0; the diagonal is the chirp). Listening shows the loudness at the two frequencies measured by the server (new `tones` field in
  `/api/status`), drawn above each lane's own noise floor, so the chirp appears as a rising diagonal and the message as alternating ticks.
- The footer shows the protocol summary and a 6-character fingerprint of `config.py` (`/api/config`). If the two laptops show different fingerprints they will not
  understand each other, which was the main way a two-laptop test could fail without a visible reason.
- The status line says what to do first ("Start Listen on the other device first").
- transitions.dev patterns: tabs sliding (mode toggle), text states swap (status line), accordion (Details), success check (CRC mark); the decoded text
  resolves character by character out of a soft blur; the microphone level drives a thin echo ring around the Listen button.
- The disabled Send button is an outline instead of a dimmed accent fill; the focus indicator on the text field is a 2 px accent underline.

**Interpret.** The page is one HTML file with inline CSS/JS and system fonts, so it cannot fetch anything. The server
returns `text` only when `status == OK`, so the UI cannot show a corrupted message even by accident.

**Limitation.** I could not test the UI with two real laptops, and Lighthouse was run on the idle state only (the other
states use the same stylesheet, but I did not audit them). Chrome is not installed here, so only Edge was tested. The tone display in demo mode is much
noisier than a real microphone in a quiet room, so how the listening lanes really look is **TO FILL (your run)**.
Pressing Send and Listen on the same machine makes the microphone hear its own speaker, so use two devices for a real test.
