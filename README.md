# SoundLink

Send a short text message from one laptop to another using only audible sound
(speaker -> microphone): a hand-written acoustic modem for the Multimedia Data
Analytics course. Only `numpy`, `scipy`, `sounddevice`, `matplotlib` and `Flask`
are used; there is no modem library and no machine learning.

## Install

Python 3.10-3.12.

```bash
python -m venv venv            # tip: keep the venv OUTSIDE OneDrive, it contains thousands of files
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m pytest tests -q      # 291 tests, ~1 min
```

## Quick start (one laptop, no microphone needed)

```bash
python encoder.py "Hello SoundLink" -o message.wav   # text -> audio file
python receive.py --file message.wav                 # audio file -> text
python app.py --demo                                 # web UI with a simulated speaker/mic
```

## Running on two laptops

**Both laptops must have an identical `config.py`.** It holds every protocol
setting (sample rate, the two frequencies, symbol length, guard gap, preamble,
frame format, Hamming on/off). If a single value differs the receiver finds no
preamble or decodes garbage.

1. Copy the whole project folder to both laptops and install the requirements on each.
2. **Mic test on each laptop:** `python mictest.py`
   - records 3 s and shows the volume level (RMS and peak in dBFS, with a bar);
   - then plays a 2000 Hz tone for 2 s and reports how much louder it is than the background.
     Aim for more than 10 dB. If it is weak you will get a hint about audio enhancements
     (see Troubleshooting).
3. Put the laptops 30-100 cm apart, speaker of the sender facing the microphone of the receiver,
   in a reasonably quiet room. Set the sender volume to about 50-70%.
4. **Order matters: the receiver presses Listen BEFORE the sender presses Send.**
   - Receiver: `python receive.py`  (it stops by itself when the frame has been received)
   - Sender: `python send.py "Hello"`
   - Or use the web page on both: `python app.py`, open <http://localhost:5000>, receiver
     opens the **Listen** tab and presses Listen ("Listening... press Send on the other
     device"), then the sender types a message on the **Send** tab and presses Send.
5. The receiver prints the detected start time, effective bitrate, CRC result and number of
   Hamming corrections, and saves `outputs/received.wav` and `outputs/spectrogram.png`.

### Single-laptop / phone test
`python receive.py --file message.wav` decodes a WAV directly. To test through the air with a
phone, play `message.wav` from the phone close to the laptop microphone while
`python receive.py` is listening, or record the phone's playback to a WAV file and decode it with
`--file` (stereo and other sample rates are converted automatically).

## How FSK works (plain English)

Binary Frequency-Shift Keying: the sender plays a short beep for every bit. A **0** is a
beep at **1800 Hz**, a **1** is a beep at **2400 Hz**. The receiver cuts the recording into
time slots and, in each slot, measures how much energy there is at 1800 Hz and at 2400 Hz.
The louder frequency wins. Energy at one frequency is measured with the Goertzel idea: multiply the
slot by a sine/cosine at that frequency and add everything up. That is exactly one bin of the
DFT/FFT, without computing the others.

Details that make it work in a room:
- every beep fades in and out with a raised cosine (no clicks);
- a 10 ms silent **guard gap** follows each beep, so the echo of one beep dies away before the next;
- the decoder analyses only the **central 70%** of each beep, ignoring the edges (fades and echo);
- before the message a 300 ms **chirp** sweeps 1000 -> 3000 Hz. The decoder slides this known
  chirp along the recording (normalised cross-correlation); where the match is strongest the message starts.
  A chirp is easy to recognise even in noise, and the correlation peak is sharp (about 0.5 ms).
- the frame ends with a **CRC-16**; if it does not match the decoder prints `CORRUPTED -- REVIEW`
  and never shows the text.
- optional **Hamming(7,4)** adds 3 parity bits to every 4 data bits so any single flipped bit per
  7-bit block is repaired;
- a **block interleaver** reorders the Hamming bits before they are sent, so that a short burst of
  damaged symbols (a click, a cough, an echo) is spread over different 7-bit blocks, one error each.

## Frame format

```
 time ->
 +-----------------+----------+------------------+-------------+
 | preamble chirp  | length   | payload          | CRC-16      |
 | 1000->3000 Hz   | 1 byte   | N bytes (UTF-8)  | 2 bytes     |
 | 300 ms          | N=0..255 |                  | of len+data |
 +-----------------+----------+------------------+-------------+
                   \_______ body: one bit per slot _______/
 one slot = [ tone 50 ms: 1800 Hz = 0, 2400 Hz = 1 ][ silence 10 ms ]

 How the body bits are produced (sender)      The receiver does the steps in reverse order:
   length + payload + CRC   (bytes -> bits)     demodulate -> DE-INTERLEAVE -> Hamming decode -> CRC check
     -> Hamming(7,4): every 4 bits -> 7-bit codeword
     -> block interleaver (depth 7): see below
     -> one tone per bit

 Interleaver, depth 7: 7 codewords (rows) are written as a 7 x 7 table and sent column by column.

   codewords (rows)            order on the air:  a0 b0 c0 d0 e0 f0 g0 | a1 b1 c1 ... | a6 ... g6
     A: a0 a1 a2 a3 a4 a5 a6
     B: b0 b1 b2 b3 b4 b5 b6   neighbouring bits on the air belong to different codewords, so a burst
     ...                       of up to 7 damaged symbols leaves at most ONE error in each codeword,
     G: g0 g1 g2 g3 g4 g5 g6   which Hamming repairs.
```

With Hamming on (the default) the body bits are sent as 7-bit codewords (every 4 bits -> 7), i.e. the
**length, payload and CRC are all protected**, not only the payload.
The CRC is calculated on the uncoded bytes and checked after correction.
The interleaver (`INTERLEAVE_DEPTH` in `config.py`, default 7, 0 = off) adds **no airtime** for normal
messages. The first group is always exactly `depth` codewords, because the receiver needs it to read the
length byte; a payload shorter than 4 bytes ends in a shorter group that guards against shorter bursts only,
and an empty payload is padded by one codeword. It only works together with Hamming.
**`INTERLEAVE_DEPTH` must be identical on both laptops**, like every other `config.py` value. A file such as
`message.wav` made before the interleaver was added must be re-created with `encoder.py`.

## Measured bitrate

Bitrate = payload bits / airtime of the whole frame (preamble included). From
`python sweep.py --hamming both` for a 20-byte message (`outputs/throughput.csv`):

| symbol | channel rate | no Hamming: airtime -> payload bps | Hamming: airtime -> payload bps |
|-------:|-------------:|-----------------------------------:|--------------------------------:|
| 20 ms  | 33.3 bit/s   | 5.8 s -> 27.5                      | 10.0 s -> 16.1                  |
| 50 ms (default) | 16.7 bit/s | 11.3 s -> 14.1                 | 19.6 s -> 8.2                   |
| 100 ms | 9.1 bit/s    | 20.5 s -> 7.8                      | 35.7 s -> 4.5                   |

Live over the air on one laptop (its own speaker -> its own microphone), default settings with Hamming:
15 bytes in 15.4 s = **7.8 bps**, 8 bytes in 9.5 s = **6.7 bps**. Short messages are slower because the
300 ms preamble, the length byte and the CRC are fixed overhead. Two-laptop figures: see `observations.md`.

## Simulation results

`python sweep.py --hamming both` (30 random 20-char messages per point, white noise, random delay, random volume):

- `outputs/ber_curve.png` - BER vs SNR, 20 -> 0 dB, one line per symbol duration. **All zero**: on a pure white-noise
  channel the receiver makes no errors down to 0 dB.
- `outputs/ber_curve_extended.png` - the same down to -24 dB, where the errors begin (about -14 dB for 20 ms,
  -16 dB for 50 ms, -20 dB for 100 ms). Below about -13 dB the preamble search itself starts to fail.
- `outputs/ber_hamming.png` - with and without Hamming on one graph; Hamming moves the knee about 2 dB to the right (it tolerates 2 dB more noise), at the price of 7/4 more airtime. At -24 dB and 20 ms it no longer helps.
- `outputs/crc_pass_rate.png`, `outputs/sweep_results.csv`, `outputs/throughput.csv` - raw numbers.

The simulator contains noise, delay and volume (plus an optional single echo and burst damage, see below). It has no speaker/microphone
frequency response, so it is far kinder than a real room (see below).

`python burst_sweep.py` compares no coding / Hamming / Hamming + interleaver when N consecutive symbols are damaged
(`outputs/burst_comparison.png`, with a -10 dB echo of 20-80 ms in the channel). Hamming + interleaver (depth 7) keeps 100% of the messages for
every burst up to 7 symbols; plain Hamming fails already at 2 adjacent damaged symbols; no coding fails at 1. Details in `observations.md`, Stage 5b.

## Web UI

`python app.py` then open <http://localhost:5000> (works offline, a single HTML file with no external
resources). If another program already uses port 5000, start it on another port with `python app.py --port 5100`
(some browsers refuse ports such as 5060). `python app.py --demo` replaces only the speaker and microphone calls by a simulation so
the UI can be tried or screenshotted on one machine. Screenshots of every state are in `outputs/ui/`
(`python ui_screenshots.py`, needs `pip install playwright` and Microsoft Edge).

The signal display has two lanes, 2400 Hz above 1800 Hz: while sending it shows the bits being played, while listening it shows how loud each of the two
tones is. The footer shows the protocol settings and a short **config fingerprint**; both laptops must show the same one.

Error lines shown by the UI: "Microphone not found", "No signal heard - is the sender playing?",
"Corrupted - try again closer to the speaker", "Busy".

## Troubleshooting

- **"No signal heard" / NO PREAMBLE FOUND**: start Listen *before* Send; raise the sender volume; move the
  laptops closer; run `python mictest.py`.
- **Windows audio enhancements / noise suppression** (Realtek, Dolby, Intel SST, MaxxAudio) often remove steady
  pure tones, which is all SoundLink sends. If the tone test in `mictest.py` reports a weak tone:
  *Settings -> System -> Sound -> [your microphone] -> Audio enhancements: Off*. Also switch off any
  vendor "noise suppression" or "voice clarity" software.
- **Host API**: on Windows the code prefers WASAPI (with automatic sample-rate conversion). Use
  `python mictest.py --list-devices` and `--device N` to pick another device.
- **Clipping** (peak near 0 dBFS in the receive printout): lower the *sender* volume. A speaker very close to the
  microphone is overdriven.
- **CRC FAIL but few errors**: the decoder printed `Corrections` > 0 and still failed -> a burst of errors was
  longer than the interleaver depth, or hit one Hamming block twice. Move closer, reduce echo, or increase `SYMBOL_MS` / `GUARD_MS` in `config.py` on both laptops.
- **Different config on the two laptops** always ends in "no preamble" or CRC FAIL. Compare `config.py` files.
- Microphone permission denied: Windows Settings -> Privacy -> Microphone.

## Known limitations

- **Room echo / reverberation** smears one beep into the next. The guard gap and the central-70% window help;
  a very reverberant room still causes bursts of errors, and Hamming(7,4) is weak against bursts (two wrong
  bits in one block cannot be corrected - the CRC then reports the damage).
- **Background noise**: steady noise is tolerated well, but loud speech, music or keyboard clicks around
  1.8-2.4 kHz cause errors.
- **Speaker and microphone frequency response**: laptop speakers are poor and uneven; one of the two tones may arrive
  quieter than the other. Enhancement / noise-suppression software can delete the tones altogether.
- **Distance and angle**: the signal falls off with distance; the simulations say nothing about how far works in a
  given room. Expect tens of centimetres to a few metres.
- **Clock drift**: the two sound cards run at slightly different true sample rates. The timing is fixed once at the
  preamble, so very long messages could drift; with the 10 ms guard and the central window the ~255-byte maximum is
  not expected to be a problem, but it has not been tested.
- **Slow**: about 7-8 bps with Hamming at the default settings. 255 bytes takes several minutes.
- **One message at a time**, no acknowledgement, no retransmission, no encryption.
- Hamming on/off and every other setting must match on both laptops; they are not announced in the frame.
