// SafeSound G2 wake gate: the classical DSP detectors of safesound/dsp.py, streaming, in C.
//
// Every 10 ms a 1024-point frame (64 ms Hann) gives per-frame evidence: alarm tone, siren sweep,
// doorbell chime, knock onsets, baby-cry voicing, car-horn tone and a broadband level jump, each
// against a per-bin noise floor (minimum follower, +6 dB per 2 s). Every 0.5 s, the last 2 s of
// evidence give the 7 window scores of dsp.window_scores(); the gate opens when the largest is
// >= SG_TAU and stays open for SG_HOLD more windows (paper, phase 5b: G2, tau 0.3, H 4).
//
// The only intended difference from the Python reference: Python starts each clip's noise floor
// at the 10th percentile of the whole clip (a stand-in for a detector already running in the
// room); here it starts at the first frame, unless sg_set_floor() gives it (tools/gate_check.c
// does, to check this file against Python).
//
// Plain C; runs on the ESP32-S3 and on a PC. Needs ss_core.h (its 512-point FFT) and ss_init().
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "ss_core.h"

#define SG_SR 16000
#define SG_NFFT 1024
#define SG_HOP 160                    // 10 ms
#define SG_BINS (SG_NFFT / 2 + 1)
#define SG_W 200                      // frames in a 2 s window
#define SG_STEP 8000                  // a window every 0.5 s
#define SG_RING 256                   // per-frame evidence kept (>= SG_W)
#define SG_BUF (SG_NFFT + SG_HOP)
#define SG_NOUT 7
#define SG_TAU 0.3f
#define SG_HOLD 4
#define SG_NCRY 36                    // f0 candidates 300..650 Hz

static const char *SG_NAMES[SG_NOUT] = {"alarm", "siren", "doorbell", "knock", "baby_cry", "car_horn", "loud"};

typedef struct {
  float alarm, alarm_f, siren, siren_f, bell, bell_on, knock, cry, cry_f0, horn, horn_f, horn_db, loud;
} sg_feat;

typedef struct { int lo, hi; } sg_band;   // bins lo..hi-1

static float sg_hann[SG_NFFT], sg_wc[SG_BINS], sg_ws[SG_BINS];
static sg_band SG_ALARM, SG_LOW, SG_SIREN, SG_BELL, SG_HORN, SG_KNOCK, SG_VOICE, SG_USED;
static int sg_cry_bin[3][SG_NCRY], sg_cry_b0[SG_NCRY], sg_cry_b2[SG_NCRY], sg_cry_b3[SG_NCRY];

static float sg_buf[SG_BUF];          // the last SG_BUF samples
static int64_t sg_samples;            // samples pushed so far
static int32_t sg_frames;             // frames computed so far
static float sg_ndb[SG_BINS], sg_prev[SG_BINS], sg_lvl_floor;
static int sg_have_floor;
static float sg_bell_hist[16];        // bell of the last 16 frames (zeros before the start)
static sg_feat sg_ring[SG_RING];
static int32_t sg_win_index = -1, sg_hold_until = -1000;

static inline float sg_ramp(float x, float lo, float hi) {
  float v = (x - lo) / (hi - lo);
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}

// log10 for normal x > 0, max error ~3e-7 (1e-6 dB): exponent bits + a degree-7 polynomial of the
// mantissa (no division: division is slow on the S3's FPU)
static inline float sg_log10(float x) {
  union { float f; uint32_t i; } u = {x};
  int e = (int)((u.i >> 23) & 255) - 127;
  u.i = (u.i & 0x007FFFFFu) | 0x3F800000u;
  float m = u.f;
  if (m > 1.41421356f) { m *= 0.5f; e++; }
  float t = m - 1.0f;
  float p = 5.033344850e-02f;
  p = p * t - 8.187603462e-02f; p = p * t + 8.970516199e-02f; p = p * t - 1.080800699e-01f;
  p = p * t + 1.446182952e-01f; p = p * t - 2.171558991e-01f; p = p * t + 4.342962586e-01f;
  p = p * t + 2.794495884e-08f;
  return p + (float)e * 0.30102999566f;
}

static sg_band sg_band_of(double lo, double hi) {
  sg_band b = {-1, -1};
  for (int k = 0; k < SG_BINS; k++) {
    double f = k * (double)SG_SR / SG_NFFT;
    if (f >= lo && f < hi) { if (b.lo < 0) b.lo = k; b.hi = k + 1; }
  }
  return b;
}

static int sg_round_bin(double f) {
  long r = lround(f / ((double)SG_SR / SG_NFFT));      // never exactly .5 for these f0 (checked)
  return r < 0 ? 0 : (r > SG_BINS - 1 ? SG_BINS - 1 : (int)r);
}

static void sg_reset(void) {
  memset(sg_buf, 0, sizeof(sg_buf));
  memset(sg_bell_hist, 0, sizeof(sg_bell_hist));
  sg_samples = 0; sg_frames = 0; sg_have_floor = 0;
  sg_win_index = -1; sg_hold_until = -1000;
}

static void sg_init(void) {                            // call after ss_init()
  for (int i = 0; i < SG_NFFT; i++) sg_hann[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / (SG_NFFT - 1)));
  for (int k = 0; k < SG_BINS; k++) {
    sg_wc[k] = (float)cos(2 * M_PI * k / SG_NFFT);
    sg_ws[k] = (float)-sin(2 * M_PI * k / SG_NFFT);
  }
  SG_ALARM = sg_band_of(2000, 5000); SG_LOW = sg_band_of(100, 1500);
  SG_SIREN = sg_band_of(500, 1800); SG_BELL = sg_band_of(500, 3000); SG_HORN = sg_band_of(250, 1500);
  SG_KNOCK = sg_band_of(200, 4000); SG_VOICE = sg_band_of(250, 4000);
  SG_USED.lo = SG_LOW.lo; SG_USED.hi = SG_ALARM.hi;    // every band above lies in 100-5000 Hz
  for (int j = 0; j < SG_NCRY; j++) {
    double f0 = 300 + 10 * j;
    for (int h = 1; h <= 3; h++) sg_cry_bin[h - 1][j] = sg_round_bin(f0 * h);
    sg_cry_b0[j] = sg_round_bin(f0);
    sg_cry_b2[j] = sg_round_bin(f0 / 2);
    sg_cry_b3[j] = sg_round_bin(f0 / 3);
  }
  sg_reset();
}

// optional: start the floors from known values (linear power per bin, and the summed level)
static void sg_set_floor(const float *n0, float lvl0) {
  for (int k = SG_USED.lo; k < SG_USED.hi; k++) sg_ndb[k] = 10.0f * sg_log10(n0[k]);
  sg_lvl_floor = lvl0;
  sg_have_floor = 1;
}

// k-th smallest of a[0..n-1] (reorders a)
static float sg_select(float *a, int n, int k) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    float p = a[(lo + hi) / 2];
    int i = lo, j = hi;
    while (i <= j) {
      while (a[i] < p) i++;
      while (a[j] > p) j--;
      if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
  }
  return a[k];
}

static float sg_median(float *a, int n) {              // numpy median (mean of the middle two)
  if (n <= 0) return 0;
  float hi = sg_select(a, n, n / 2);
  if (n & 1) return hi;
  float lo = a[0];
  for (int i = 1; i < n / 2; i++) if (a[i] > lo) lo = a[i];
  return 0.5f * (lo + hi);
}

// tonal_peak(): frequency, peak dB, prominence over the band median, SNR over the floor
static void sg_tonal(const float *pdb, sg_band b, float *f, float *peak, float *prom, float *snr) {
  static float tmp[SG_BINS];
  int n = b.hi - b.lo, kb = b.lo;
  for (int k = b.lo; k < b.hi; k++) { tmp[k - b.lo] = pdb[k]; if (pdb[k] > pdb[kb]) kb = k; }
  *f = kb * (float)SG_SR / SG_NFFT;
  *peak = pdb[kb];
  *prom = pdb[kb] - sg_median(tmp, n);
  *snr = pdb[kb] - sg_ndb[kb];
}

static void sg_frame(const float *x) {                 // x = SG_NFFT samples
  static float re[SG_NFFT / 2], im[SG_NFFT / 2], P[SG_BINS], pdb[SG_BINS];
  // real FFT of 1024 via a 512-point complex FFT of the even/odd samples
  for (int n = 0; n < SG_NFFT / 2; n++) {
    re[n] = x[2 * n] * sg_hann[2 * n];
    im[n] = x[2 * n + 1] * sg_hann[2 * n + 1];
  }
  ss_fft(re, im);
  float lvl = 0;
  for (int k = 0; k < SG_BINS; k++) {
    int a = k & (SG_NFFT / 2 - 1), b = (SG_NFFT / 2 - k) & (SG_NFFT / 2 - 1);
    float Ar = re[a], Ai = im[a], Br = re[b], Bi = im[b];
    float Er = 0.5f * (Ar + Br), Ei = 0.5f * (Ai - Bi), Or = 0.5f * (Ai + Bi), Oi = -0.5f * (Ar - Br);
    float Xr = Er + Or * sg_wc[k] - Oi * sg_ws[k], Xi = Ei + Or * sg_ws[k] + Oi * sg_wc[k];
    P[k] = Xr * Xr + Xi * Xi + 1e-10f;
    lvl += P[k];
  }
  for (int k = SG_USED.lo; k < SG_USED.hi; k++) pdb[k] = 10.0f * sg_log10(P[k]);
  // noise floors: drop at once, rise 6 dB per 2 s (0.03 dB per frame)
  if (!sg_have_floor) {
    for (int k = SG_USED.lo; k < SG_USED.hi; k++) sg_ndb[k] = pdb[k];
    sg_lvl_floor = lvl;
    sg_have_floor = 1;
  }
  const float up_db = 0.03f, up = 1.00693167f;          // 10^(0.003)
  for (int k = SG_USED.lo; k < SG_USED.hi; k++) { float v = sg_ndb[k] + up_db; sg_ndb[k] = v < pdb[k] ? v : pdb[k]; }
  { float v = sg_lvl_floor * up; sg_lvl_floor = v < lvl ? v : lvl; }

  sg_feat F;
  float f, peak, prom, snr;

  sg_tonal(pdb, SG_ALARM, &f, &peak, &prom, &snr);
  float lowmax = pdb[SG_LOW.lo];
  for (int k = SG_LOW.lo; k < SG_LOW.hi; k++) if (pdb[k] > lowmax) lowmax = pdb[k];
  F.alarm = sg_ramp(prom, 10, 25) * sg_ramp(snr, 6, 20) * sg_ramp(peak - lowmax, -6, 6);
  F.alarm_f = f;

  sg_tonal(pdb, SG_SIREN, &f, &peak, &prom, &snr);
  F.siren = sg_ramp(prom, 8, 22) * sg_ramp(snr, 6, 20);
  F.siren_f = f;

  sg_tonal(pdb, SG_BELL, &f, &peak, &prom, &snr);
  F.bell = sg_ramp(prom, 10, 25) * sg_ramp(snr, 10, 25);
  float pm = 0;                                         // max of bell over frames t-15 .. t-6
  for (int i = 1; i <= 10; i++) if (sg_bell_hist[i] > pm) pm = sg_bell_hist[i];   // [i] = frame t-16+i
  F.bell_on = F.bell - pm > 0 ? F.bell - pm : 0;
  memmove(sg_bell_hist, sg_bell_hist + 1, 15 * sizeof(float));   // now [0] = t-15 ... [15] = t
  sg_bell_hist[15] = F.bell;

  float flux = 0, kl = 0;
  for (int k = SG_KNOCK.lo; k < SG_KNOCK.hi; k++) {
    if (sg_frames > 0) { float d = pdb[k] - sg_prev[k]; if (d > 0) flux += d; }
    kl += pdb[k] - sg_ndb[k];
  }
  int nk = SG_KNOCK.hi - SG_KNOCK.lo;
  F.knock = sg_ramp(flux / nk, 3, 12) * sg_ramp(kl / nk, 6, 18);
  memcpy(sg_prev + SG_KNOCK.lo, pdb + SG_KNOCK.lo, (SG_KNOCK.hi - SG_KNOCK.lo) * sizeof(float));

  // baby cry: harmonics 1-3 of f0 all present, no subharmonic energy, voiced band above the floor
  float vm = 0, vl = 0;
  for (int k = SG_VOICE.lo; k < SG_VOICE.hi; k++) { vm += sqrtf(P[k]); vl += pdb[k] - sg_ndb[k]; }
  int nv = SG_VOICE.hi - SG_VOICE.lo;
  vm /= nv; vl /= nv;
  int best = 0;
  float hbest = -1;
  for (int j = 0; j < SG_NCRY; j++) {
    float h = INFINITY;                                 // min of power = (min of magnitude)^2
    for (int q = 0; q < 3; q++) { float m = P[sg_cry_bin[q][j]]; if (m < h) h = m; }
    if (h > hbest) { hbest = h; best = j; }
  }
  hbest = sqrtf(hbest);
  float harm = 20.0f * sg_log10(hbest / (vm + 1e-9f) + 1e-9f);
  float m0 = sqrtf(P[sg_cry_b0[best]]);
  float s2 = sqrtf(P[sg_cry_b2[best]]), s3 = sqrtf(P[sg_cry_b3[best]]);
  float sub = s2 > s3 ? s2 : s3;
  float true_f0 = sg_ramp(20.0f * sg_log10(m0 / (sub + 1e-9f) + 1e-9f), 3, 12);
  F.cry = sg_ramp(harm, 4, 14) * sg_ramp(vl, 3, 15) * true_f0;
  F.cry_f0 = 300.0f + 10.0f * best;

  sg_tonal(pdb, SG_HORN, &f, &peak, &prom, &snr);
  F.horn = sg_ramp(prom, 10, 25) * sg_ramp(snr, 12, 30);
  F.horn_f = f;
  F.horn_db = peak;

  F.loud = sg_ramp(10.0f * sg_log10(lvl / sg_lvl_floor), 10, 30);

  sg_ring[sg_frames % SG_RING] = F;
  sg_frames++;
}

// ---------------- window scores (every 0.5 s, on the last 2 s of evidence) ----------------

static float sg_pctl(const float *v, int n, float q) {      // numpy percentile, linear
  static float s[SG_W];
  memcpy(s, v, n * sizeof(float));
  for (int i = 1; i < n; i++) { float t = s[i]; int j = i - 1; while (j >= 0 && s[j] > t) { s[j + 1] = s[j]; j--; } s[j + 1] = t; }
  float pos = q / 100.0f * (n - 1);
  int i = (int)pos;
  if (i >= n - 1) return s[n - 1];
  return s[i] + (pos - i) * (s[i + 1] - s[i]);
}

// std of f where w > 0.3, or -1 when 3 or fewer such frames (Python: inf)
static float sg_fstd(const float *f, const float *w, int n) {
  float sum = 0, sq = 0;
  int c = 0;
  for (int i = 0; i < n; i++) if (w[i] > 0.3f) { sum += f[i]; c++; }
  if (c <= 3) return -1;
  float mean = sum / c;
  for (int i = 0; i < n; i++) if (w[i] > 0.3f) sq += (f[i] - mean) * (f[i] - mean);
  return sqrtf(sq / c);
}

static int sg_reflect(int j, int n) {                       // scipy.ndimage mode 'reflect'
  int p = 2 * n;
  j %= p; if (j < 0) j += p;
  return j < n ? j : p - 1 - j;
}

static void sg_window_scores(float *out) {
  static float a[SG_W], af[SG_W], sv[SG_W], sf[SG_W], on[SG_W], bt[SG_W], kn[SG_W], v[SG_W], cf[SG_W],
      h[SG_W], hf[SG_W], hdb[SG_W], tmp[SG_W];
  static int idx[SG_W];
  for (int c = 0; c < SG_NOUT; c++) out[c] = 0;
  int end = sg_frames, n = end < SG_W ? end : SG_W;
  if (n <= 0) return;
  float loud = 0;
  for (int i = 0; i < n; i++) {
    const sg_feat *F = &sg_ring[(end - n + i) % SG_RING];
    a[i] = F->alarm; af[i] = F->alarm_f; sv[i] = F->siren; sf[i] = F->siren_f; on[i] = F->bell_on;
    bt[i] = F->bell; kn[i] = F->knock; v[i] = F->cry; cf[i] = F->cry_f0; h[i] = F->horn; hf[i] = F->horn_f;
    hdb[i] = F->horn_db;
    if (F->loud > loud) loud = F->loud;
  }

  {  // alarm: steady tone, ideally beeping
    int edges = 0;
    for (int i = 1; i < n; i++) if (a[i] > 0.3f && !(a[i - 1] > 0.3f)) edges++;
    float sd = sg_fstd(af, a, n);
    float steady = sd < 0 ? 0 : sg_ramp(-sd, -60, -15);
    out[0] = sg_pctl(a, n, 90) * steady * (0.6f + 0.4f * (edges < 3 ? edges : 3) / 3.0f);
  }
  {  // siren: a smooth sweep, most of the window
    int m = 0;
    float mean = 0;
    for (int i = 0; i < n; i++) { mean += sv[i]; if (sv[i] > 0.3f) idx[m++] = i; }
    mean /= n;
    if (m > 0.3f * SG_W) {
      float lo = sf[idx[0]], hi = sf[idx[0]];
      for (int j = 0; j < m; j++) { float x = sf[idx[j]]; if (x < lo) lo = x; if (x > hi) hi = x; }
      for (int j = 1; j < m; j++) tmp[j - 1] = fabsf(sf[idx[j]] - sf[idx[j - 1]]);
      float smooth = sg_ramp(-sg_median(tmp, m - 1), -40, -5);
      float cont = sg_ramp((float)m / n, 0.5f, 0.9f);
      out[1] = mean * sg_ramp(hi - lo, 150, 500) * smooth * cont;
    }
  }
  {  // doorbell: a tonal onset that keeps ringing and decays
    int i = 0;
    for (int j = 1; j < n; j++) if (on[j] > on[i]) i = j;
    if (on[i] > 0) {
      float later = bt[i + 25 < n - 1 ? i + 25 : n - 1];
      float rings = sg_ramp(later, 0.05f, 0.3f) * sg_ramp(-later / (bt[i] + 1e-6f), -0.95f, -0.4f);
      out[2] = on[i] * (0.4f + 0.6f * rings);
    }
  }
  {  // knock: regular broadband onsets
    int m = 0;
    for (int i = 0; i < n; i++) {
      if (!(kn[i] > 0.3f)) continue;
      float mx = kn[i];
      for (int j = i - 4; j <= i + 4; j++) if (j >= 0 && j < n && kn[j] > mx) mx = kn[j];
      if (kn[i] >= mx) idx[m++] = i;
    }
    if (m >= 2) {
      float s = 0, ss = 0, ok = 0, pk = 0;
      for (int j = 1; j < m; j++) {
        float d = (idx[j] - idx[j - 1]) / 100.0f;
        s += d; ok += (d > 0.08f && d < 0.7f);
      }
      float mean = s / (m - 1);
      for (int j = 1; j < m; j++) { float d = (idx[j] - idx[j - 1]) / 100.0f - mean; ss += d * d; }
      float sd = sqrtf(ss / (m - 1));
      for (int j = 0; j < m; j++) pk += kn[idx[j]];
      out[3] = (m < 4 ? m : 4) / 4.0f * (ok / (m - 1)) * sg_ramp(-sd / (mean + 1e-6f), -0.6f, -0.1f) * (pk / m);
    }
  }
  {  // baby cry: >= 0.4 s voiced, wobbling pitch
    float mean = 0;
    for (int i = 0; i < n; i++) mean += v[i];
    mean /= n;
    // uniform_filter1d(size=40) then max: the count of voiced frames in j = i-20 .. i+19 (reflected
    // at the edges), as a running sum
    static uint8_t vo[SG_W + 40];
    for (int j = -20; j < n + 20; j++) vo[j + 20] = v[sg_reflect(j, n)] > 0.4f;
    int c = 0, best = 0;
    for (int j = 0; j < 40; j++) c += vo[j];
    best = c;
    for (int i = 1; i < n; i++) { c += vo[i + 39] - vo[i - 1]; if (c > best) best = c; }
    float sd = sg_fstd(cf, v, n);
    float wobble = sd < 0 ? 0 : sg_ramp(sd, 5, 25);
    out[4] = mean * sg_ramp(best / 40.0f, 0.4f, 0.9f) * wobble;
  }
  {  // car horn: loud steady tone that does not decay
    int m = 0;
    for (int i = 0; i < n; i++) if (h[i] > 0.3f) idx[m++] = i;
    if (m > 5) {
      int pk = 0;
      for (int j = 1; j < m; j++) if (hdb[idx[j]] > hdb[idx[pk]]) pk = j;
      int np = m - pk;                                      // active frames from the level peak on
      float slope = -8.0f;
      if (np > 5) {                                         // least-squares slope, centred
        float mx = 0, my = 0, sxx = 0, sxy = 0;
        for (int j = pk; j < m; j++) { mx += idx[j] / 100.0f; my += hdb[idx[j]]; }
        mx /= np; my /= np;
        for (int j = pk; j < m; j++) { float x = idx[j] / 100.0f - mx; sxx += x * x; sxy += x * (hdb[idx[j]] - my); }
        slope = sxy / sxx;
      }
      float sd = sg_fstd(hf, h, n);
      out[5] = sg_pctl(h, n, 80) * sg_ramp((float)m / n, 0.05f, 0.25f) * (sd < 0 ? 0 : sg_ramp(-sd, -30, -8)) *
               sg_ramp(slope, -12, -4);
    }
  }
  out[6] = loud;
}

// Feed SG_HOP new samples (in [-1, 1]). Returns 1 when a 0.5 s window is due: then out[] holds
// its 7 scores and *open the gate decision (score >= tau now or within the last SG_HOLD windows).
static int sg_push(const float *x, float *out, int *open) {
  memmove(sg_buf, sg_buf + SG_HOP, (SG_BUF - SG_HOP) * sizeof(float));
  memcpy(sg_buf + SG_BUF - SG_HOP, x, SG_HOP * sizeof(float));
  sg_samples += SG_HOP;
  if (sg_samples >= SG_NFFT) {
    int64_t j = (sg_samples - SG_NFFT) / SG_HOP;            // newest complete frame
    if (j >= sg_frames) sg_frame(sg_buf + (j * SG_HOP - (sg_samples - SG_BUF)));
  }
  if (sg_samples % SG_STEP) return 0;
  sg_window_scores(out);
  sg_win_index++;
  float mx = 0;
  for (int c = 0; c < SG_NOUT; c++) if (out[c] > mx) mx = out[c];
  if (mx >= SG_TAU) sg_hold_until = sg_win_index + SG_HOLD;
  *open = sg_win_index <= sg_hold_until;
  return 1;
}

// windows the gate will stay open after the current one (0 = this is the last open window)
static int sg_open_left(void) { return sg_hold_until - sg_win_index; }
