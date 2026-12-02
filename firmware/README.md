# Firmware

Step 1 (now): `mic_test/` checks that the board and the INMP441 microphone work.
Next: the detector (mel features + DSP detectors + wake gate + int8 network).

## Wiring (INMP441 -> ESP32-S3 CAM board)

| INMP441 pin | ESP32-S3 | classic ESP32 DevKit |
|---|---|---|
| VDD | 3V3 (never 5V) | 3V3 |
| GND | GND | GND |
| L/R | GND (left channel) | GND |
| SCK | GPIO 41 | GPIO 14 |
| WS  | GPIO 42 | GPIO 15 |
| SD  | GPIO 2  | GPIO 32 |

These GPIOs are not used by the camera, PSRAM or SD-card slot on the common ESP32-S3 CAM
layout. If your board has no pin labelled 41, 42 or 2, pick other free pins and change
`PIN_SCK`, `PIN_WS`, `PIN_SD` at the top of `mic_test.ino`. Avoid 4-18 (camera),
35-37 (PSRAM), 38-40 (SD card), 0/3/45/46 (boot pins), 19/20 (USB).

## Run

```sh
firmware/flash.sh                 # ESP32-S3; or: firmware/flash.sh esp32
```
Use the USB-C port marked COM/UART if the board has two. If upload fails, hold BOOT,
tap RESET, release BOOT, and run it again.

Expected: lines like `-58.3  125  ###############...` ten times a second (quiet room about -55 to -62 dBFS, voices -40 to -50); clapping makes the
level jump to around -20 dBFS, whistling shows a steady peak frequency. A level stuck at
-180 or the "only zeros" warning means a wiring fault.

Record 5 s to a WAV (close the monitor first with Ctrl+C):
```sh
.venv/bin/python firmware/tools/record.py /dev/ttyUSB0 rec.wav
```
then listen to it, or open it in MATLAB: `safesound_demo('rec.wav')`.

## Detector (step 2, current)

`detector/` runs the DS-CNN M student (float weights, 20 k parameters) on the board in real
time: log-mel every 20 ms, network on the last 2 s (327 ms per run), alert when a class passes
its 1-false-alarm-per-hour threshold. `tools/export_model.py M` regenerates `detector/model.h`
from the checkpoint; `tools/check_core.c` checks the C code against PyTorch (identical scores).
The L student is better but takes 1.2 s per window on the board.
Demo sounds and playback test: `demo_sounds/` and `tools/playback_test.py`.

**G2 wake gate** (`detector/ss_gate.h`): all classical DSP detectors of `safesound/dsp.py`,
streaming (1024-point frames every 10 ms). Every 0.5 s the gate decides whether the network runs:
largest DSP score >= 0.3, then open for 4 more windows (paper, phase 5b). `tools/check_gate.py`
checks it against Python: identical scores (to 4 decimals) and gate decisions on all demo sounds.
On the board the noise floors start at the first frame instead of a whole-clip percentile.

```sh
firmware/flash.sh detector        # build, upload, open the serial monitor (921600 baud)
.venv/bin/python firmware/tools/check_gate.py     # PC check of the gate against Python
```

Serial keys: `a` no gate (network every 0.5 s, 240 MHz), `g` gate at 240 MHz (default),
`l` gate + 80 MHz while closed; `v` gate scores of every window; `o` LEDs off (for power
measurements); `z` reset stats; `r` record 5 s (`tools/record.py`); `p` profile the audio path;
`+`/`-` gain; `0`-`5` test alert; `n` / `N` idle at 80 / 240 MHz (mic read, no processing: the
power floor); `i` + 16-bit PCM streams audio into the input, mixed with the mic (`I` replaces the
mic) until 300 ms without data (`tools/power/power_audio.py`). FFTs use esp-dsp on the board
(checked against the C FFT at boot).
Every 10 s a `[stats]` line: gate duty, network runs, skipped windows, CPU time per 20 ms audio
block (budget 20000 us), audio lag (must stay flat), share of time at 80 MHz.

Board test for the gate and the low clock:
1. `g`, quiet room for 30 s: on-board LED dim blue, gate open near 0%, no network lines.
   Clap or play a demo sound: LED white, network lines for ~2.5 s after it, alerts as before.
2. `l`, same again: `[stats]` shows most of the time at 80 MHz, `skipped 0`, audio block max
   well under 20000 us, audio lag flat; an alert still fires for a demo sound.
3. In `l`, run `tools/record.py` and listen: the recording must sound clean.
4. Power: see [tools/power/README.md](tools/power/README.md) (FNB58 read over USB, the same audio
   streamed into every mode, idle floor with `n`).

## Alert outputs (detector)

| Part | Pin | ESP32-S3 |
|---|---|---|
| Servo SG90 (vibration) | brown / red / orange | GND / 5V / GPIO 14 |
| RGB LED, common cathode | R / G / B via 220 ohm each | GPIO 21 / GPIO 47 / GPIO 1 |
| RGB LED | long leg (cathode) | GND |
| On-board RGB LED (GPIO 48) | wake indicator | built in |

Colours: alarm red, siren blue, doorbell green, knock yellow, baby cry pink, car horn cyan.
Rhythms: alarm 3 x 0.4 s, siren 1 x 1.5 s, doorbell 2 short, knock 3 quick, baby cry 2 long, horn 4 fast.
Serial '0'..'5' tests one class's alert without sound.
