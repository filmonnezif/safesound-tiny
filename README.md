<div align="center">

# SafeSound Tiny

**A tiny, DSP-assisted detector of safety sounds for deaf and hard-of-hearing people, running on a $5 microcontroller.**

Fire alarm · siren · doorbell · knock · baby cry · car horn → a vibration and a colour on the wrist.

[![tests](https://github.com/filmonnezif/safesound-tiny/actions/workflows/tests.yml/badge.svg)](https://github.com/filmonnezif/safesound-tiny/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![ESP32-S3](https://img.shields.io/badge/ESP32--S3-firmware-E7352C?logo=espressif&logoColor=white)
![MATLAB](https://img.shields.io/badge/MATLAB-demo-0076A8)
[![Paper](https://img.shields.io/badge/paper-PDF-07224C)](paper/main.pdf)

</div>

<p align="center">
  <img src="docs/img/prototype.jpg" width="330" alt="ESP32-S3 prototype on a breadboard: INMP441 microphone, RGB LED, servo and inline USB power meter">
</p>

Sound-awareness devices are usually judged by clip-level accuracy, but on rare sounds a detector
that **never** fires is 98.5% accurate. What a user actually lives with is two numbers: how many
alarms it misses, and how often it buzzes for nothing. This project measures exactly that, event
recall at a fixed number of false alerts per hour of real home audio, and builds the smallest
system that does well on it.

## Highlights

| | Result |
|---|---|
| **Livable alerts** | **75.2%** of all events and **92%** of fire alarms detected at **1.0 false alert per hour** in a real home |
| **Small model** | AudioSet-pretrained MobileNetV3 (716 k parameters, 23 M MAC per window, int8) beats a from-scratch CNN with 4× the compute |
| **DSP wake gate** | the classifier sleeps **63%** of the time in a real home for **0.6 points** of recall; a plain energy gate loses 12 |
| **On the chip** | the gate runs in C on an ESP32-S3, identical to the Python reference; measured processing power **162 → 18 mW** in a quiet room (≈ −56% in a home) |

## How it works

<p align="center"><img src="docs/img/architecture.jpg" width="900" alt="Pipeline: microphone, STFT, seven DSP detectors, wake gate, MobileNetV3, fusion and k-of-n persistence"></p>

1. **Classical DSP finds the physics of each sound.** One STFT feeds seven detectors: a fire alarm
   is a stable 2–5 kHz tone switching on and off (ISO 8201), a siren sweeps smoothly in 0.5–1.8 kHz,
   a doorbell keeps ringing after its onset, a knock is a few regular broadband onsets, a baby cry
   is a voiced 300–650 Hz pitch with harmonics, a car horn is a loud steady tone.
2. **The DSP evidence is a wake gate.** The network runs only when some detector sees its sound,
   so in a quiet room the processor sleeps at 80 MHz.
3. **A small student network classifies.** A CNN14 teacher fine-tuned on AudioSet strong labels is
   distilled into int8 students: depthwise-separable CNNs (7–239 KB) and AudioSet-pretrained
   MobileNetV3s.
4. **Fusion and persistence make it livable.** Network and DSP scores are fused per class, and an
   alert needs *k* of the last *n* windows; thresholds are budgeted on home audio for the whole
   device, not per class.

<p align="center"><img src="docs/img/dsp_signatures.jpg" width="900" alt="Time-frequency signature of each target sound"></p>

## Results

All numbers are on a **locked** test set of real recordings (910 event clips from AudioSet and
FSD50K, 37 h of negative audio from AudioSet and the SINS home dataset), with thresholds chosen on
separate tuning data. Details: [docs/results.md](docs/results.md) and the [paper](paper/main.pdf).

| Model | Params | MAC / 2 s | Recall @ 0.1 FA/h | Recall @ 1 FA/h |
|---|---:|---:|---:|---:|
| YAMNet, zero-shot | 3.7 M | | 13.9 | 55.5 |
| CNN14 teacher, fine-tuned | 80 M | ≈ 2 G | 35.8 | 66.8 |
| DS-CNN XL, int8 (from scratch) | 239 k | 89 M | 28.6 | 59.5 |
| **MobileNetV3 MN04, int8 (pretrained)** | 716 k | **23 M** | **32.3** | **62.5** |

<p align="center">
  <img src="docs/img/wake_gate.jpg" width="440" alt="Wake gate comparison">
  <img src="docs/img/home_results.jpg" width="440" alt="Device-level results in a real home">
</p>

### Measured power on the ESP32-S3

<p align="center"><img src="docs/img/power.svg" width="720" alt="Processing power: quiet room 162, 94, 18 mW; typical home 162, 119, 70 mW"></p>

Logged at 100 samples/s with an FNIRSI FNB58 read over USB, 5 minutes per run, with the same audio
streamed into the firmware for every mode. The idle board (USB interface, regulator, microphone)
draws 309 mW on its own, so the whole board saves 31% in a quiet room. Method and raw runs:
[firmware/tools/power](firmware/tools/power).

## Hardware

<p align="center"><img src="docs/img/wiring.png" width="820" alt="Wiring: INMP441 to ESP32-S3 over I2S, servo on GPIO14, RGB LED on GPIO21/47/1"></p>

ESP32-S3 (N16R8) · INMP441 I²S MEMS microphone · SG90 servo as the vibration motor · RGB LED for
the colour of each sound. The firmware computes the log-mel front end every 20 ms, runs the DS-CNN
M student in 326 ms per window and the G2 gate on a 1,024-point FFT every 10 ms (worst audio block
11 ms of its 20 ms budget at 80 MHz). See [firmware/README.md](firmware/README.md).

## Quick start

```sh
# Python package and tests
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train]" pytest
pytest -q

# ESP32-S3 firmware (arduino-cli with the esp32 core)
firmware/flash.sh detector          # build, upload, open the serial monitor
python firmware/tools/check_gate.py # C gate vs Python reference

# MATLAB demo (base MATLAB, no toolboxes)
cd matlab && safesound_demo         # quiet room, smoke alarm, door slam
```

Training and evaluation run on Google Colab, each step resuming from Google Drive:
`safesound.data` → `safesound.phase1` → `safesound.phases 2|3|4` → `safesound.phase5` →
`safesound.export`. The notebooks in [notebooks/](notebooks) are generated by `notebooks/make.py`.

<p align="center"><img src="docs/img/matlab_demo.jpg" width="820" alt="MATLAB demo: the DSP alarm detector catches a quiet alarm that a loudness detector misses"></p>

## Repository

```
safesound/        Python package: data stores, simulation, front ends, models, DSP, evaluation
tests/            unit tests (event metric, pipeline, benchmark)
notebooks/        Colab notebooks (all heavy compute)
firmware/         ESP32-S3 firmware: detector, G2 gate in C, mic test, export and power tools
matlab/           DSP demo, filter design, false-alert budget comparison
demo_sounds/      list of the demo sounds, their sources and licences
paper/            IEEE conference paper (LaTeX + PDF)
docs/             protocol, methods, results, review
```

Audio, datasets and checkpoints are not in git. All data are public: AudioSet strong labels,
FSD50K and SINS.

## Authors

**Filmon Nezif\***, **Blen Assefa\***, **Nafyad Dagim\***, and Imdad Rizvi (supervisor).
Faculty of Engineering, Higher Colleges of Technology, Sharjah, UAE.
<br><sub>\* co-first authors, equal contribution.</sub>

```bibtex
@misc{nezif2026recallfirst,
  title  = {Recall First: A Tiny, DSP-Assisted Detector of Safety Sounds for Deaf and Hard-of-Hearing People},
  author = {Nezif, Filmon and Assefa, Blen and Dagim, Nafyad and Rizvi, Imdad},
  year   = {2026},
  note   = {Higher Colleges of Technology, ELE 4653 Digital Signal Processing},
  url    = {https://github.com/filmonnezif/safesound-tiny}
}
```
