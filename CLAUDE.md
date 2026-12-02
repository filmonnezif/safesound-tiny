# SafeSound Tiny

Research project (DSP course, Dr. Imdad; aimed at a paper, venue undecided): highest
recall of safety sounds for deaf and hard-of-hearing people at a strict false-alarm
budget, with a tiny int8 model on an ESP32-S3. A fresh start: do not reuse or cite the
earlier WristEcho / wristecho-dsp-frontend experiments.

Constraints from the user:
- Public datasets only; the user cannot record their own audio.
- Heavy compute on Google Colab only (the laptop is weak). Local code stays light.
- Classical DSP must play a visible, credible role.
- The ESP32-S3 board is on hand: label deployment numbers "estimated" unless measured on it
  (power: firmware/tools/power).
- Follow [docs/protocol.md](docs/protocol.md): the real test set is locked; tune on
  the tuning set only.
- Authors: Filmon Nezif, Blen Assefa, Nafyad Dagim (co-first), Imdad Rizvi (supervisor).

Pipeline on Colab (all resumable from Drive): `safesound.data` (stores) -> `safesound.phase1`
-> `safesound.phases 2|3|4` -> `safesound.phase5` -> `safesound.export`; `safesound.report` and
`safesound.cliplevel` print results. On 12-CPU runtimes run jobs with nohup (log on Drive);
read logs from Colab's terminal, since a busy cell blocks the notebook.
