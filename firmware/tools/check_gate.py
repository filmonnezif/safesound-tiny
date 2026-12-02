"""Check the firmware G2 gate (detector/ss_gate.h) against the Python reference (safesound/dsp.py).

    .venv/bin/python firmware/tools/check_gate.py [wav ...]      (default: demo_sounds/*.wav)

For each WAV: builds tools/gate_check.c, runs it with Python's starting noise floors, and compares
the 7 window scores and the gate decision (G2, tau 0.3, hold 4 windows) with dsp.window_scores().
Also runs it with the board's start (floors from the first frame) and reports how often the gate
decision differs because of that.
"""
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from safesound import dsp  # noqa: E402

TAU, HOLD = 0.3, 4


def gate(scores):
    trig = scores.max(1) >= TAU
    out = np.zeros(len(trig), bool)
    for i in np.flatnonzero(trig):
        out[i:i + HOLD + 1] = True
    return out


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0


def run_c(exe, wav, floor=None):
    args = [str(exe), str(wav)] + ([str(floor)] if floor else [])
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = np.array([[float(v) for v in line.split()] for line in r.stdout.splitlines()])
    return rows[:, :7], rows[:, 7].astype(bool), r.stderr.strip()


def main():
    wavs = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "demo_sounds").glob("*.wav"))
    tmp = Path(tempfile.mkdtemp())
    exe = tmp / "gate_check"
    subprocess.run(["cc", "-O2", "-I", str(ROOT / "firmware/detector"), str(ROOT / "firmware/tools/gate_check.c"),
                    "-lm", "-o", str(exe)], check=True)
    worst = np.zeros(7)
    bad = 0
    for wav in wavs:
        x = read_wav(wav)
        ref = dsp.window_scores(x)
        P = dsp.stft_power(x)
        floor = tmp / "floor.bin"
        np.concatenate([np.percentile(P, 10, axis=1), [np.percentile(P.sum(0), 10)]]).astype(np.float32).tofile(floor)
        c, c_open, speed = run_c(exe, wav, floor)
        n = min(len(ref), len(c))
        diff = np.abs(c[:n] - ref[:n]).max(0)
        worst = np.maximum(worst, diff)
        g_ref = gate(ref[:n])
        mism = int((g_ref != c_open[:n]).sum())
        bad += mism
        b, b_open, _ = run_c(exe, wav)
        dev = int((gate(ref[:n]) != b_open[:n]).sum())
        print(f"{wav.name:24s} windows {n:4d} (python {len(ref)})  max |C - Python| "
              + " ".join(f"{d:.4f}" for d in diff)
              + f"  gate differs {mism}  | board start: gate differs {dev}, duty {b_open[:n].mean():.0%} vs {g_ref.mean():.0%}"
              f"  [{speed}]")
    print("\nworst per score (" + ", ".join(dsp.OUT) + "):", " ".join(f"{d:.4f}" for d in worst))
    print("gate decisions that differ with Python's floors:", bad)
    return 0 if bad == 0 and worst.max() < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
