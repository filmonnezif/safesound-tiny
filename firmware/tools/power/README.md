# Power measurements (FNIRSI FNB58 over USB)

Board power at the 5 V USB input (ESP32-S3 + INMP441, LEDs off with `o`, servo unplugged), meter in line
between laptop and board, its micro-USB "PC" port to the laptop (udev rule: `ATTRS{idVendor}=="2e3c",
ATTRS{idProduct}=="5558", MODE="0666"`). 100 samples/s, energy summed on the laptop.

- `fnb58.py` reader (protocol from baryluk/fnirsi-usb-power-data-logger; touches only the HID interface).
- `meterd.py` keeps ONE connection open and writes `meter_now.json`. The meter's data channel locks up if a
  connection is closed and reopened (replug its micro-USB to recover), so start it once and leave it running.
- `power_audio.py RUN LEVEL_DB quiet|demo [modes]`: per mode, sends the key, then streams audio into the board
  over USB with `I` (replaces the mic; firmware `detector.ino`), and logs mean power + the board's [stats].
  `quiet` = -85 dBFS noise floor; `demo` = demo_sounds/all_demo.wav looped at LEVEL_DB (-26 dB ~ a loud alarm).

Results 2026-12-02 (5 min per run): `power_runs_2026-12-02.jsonl`.

Floor: keys `n` / `N` = idle at 80 / 240 MHz (mic + I2S + USB input run, no DSP, no network).
Processing power = mode power - `n` floor (308.9 mW with the USB audio stream running).
