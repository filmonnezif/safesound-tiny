// PC check of the firmware G2 gate (detector/ss_gate.h) against safesound/dsp.py.
// Prints the 7 window scores of a 16 kHz mono 16-bit WAV, one line per 0.5 s window, then the
// average time per 10 ms frame. With a floor file (513 + 1 float32: per-bin floor, level floor),
// the floors start where Python's do; without it they start at the first frame, as on the board.
//   cc -O2 -I firmware/detector firmware/tools/gate_check.c -lm -o /tmp/gate_check
//   /tmp/gate_check in.wav [floor.bin]          (run by tools/check_gate.py)
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include "ss_gate.h"

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: gate_check in.wav [floor.bin]\n"); return 1; }
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror("open"); return 1; }
  char id[4]; uint32_t sz; int16_t *pcm = NULL; long n = 0;
  fseek(f, 12, SEEK_SET);
  while (fread(id, 1, 4, f) == 4 && fread(&sz, 4, 1, f) == 1) {
    if (!memcmp(id, "data", 4)) { n = sz / 2; pcm = malloc(sz); if (fread(pcm, 2, n, f) != (size_t)n) return 1; break; }
    fseek(f, sz + (sz & 1), SEEK_CUR);
  }
  fclose(f);
  if (!pcm) { fprintf(stderr, "no data chunk\n"); return 1; }
  ss_init();
  sg_init();
  if (argc > 2) {
    float fl[SG_BINS + 1];
    FILE *g = fopen(argv[2], "rb");
    if (!g || fread(fl, sizeof(float), SG_BINS + 1, g) != SG_BINS + 1) { fprintf(stderr, "bad floor file\n"); return 1; }
    fclose(g);
    sg_set_floor(fl, fl[SG_BINS]);
  }
  float hop[SG_HOP], out[SG_NOUT];
  int open;
  clock_t t0 = clock();
  for (long i = 0; i + SG_HOP <= n; i += SG_HOP) {
    for (int j = 0; j < SG_HOP; j++) hop[j] = pcm[i + j] / 32768.0f;
    if (sg_push(hop, out, &open)) {
      for (int c = 0; c < SG_NOUT; c++) printf("%.6f ", out[c]);
      printf("%d\n", open);
    }
  }
  double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
  fprintf(stderr, "%.1f us per 10 ms frame on this PC\n", 1e6 * s / (n / SG_HOP));
  return 0;
}
