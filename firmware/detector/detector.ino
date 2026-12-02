// SafeSound detector on the ESP32-S3 (N16R8) + INMP441, with alert outputs and the G2 wake gate.
//
// Audio task (core 1): reads the mic, high-passes at 30 Hz, makes a log-mel frame every 20 ms for
//   the network, and runs the G2 wake gate (ss_gate.h = safesound/dsp.py: all classical DSP
//   detectors, 1024-point frames every 10 ms; every 0.5 s it decides whether something is
//   happening; tau 0.3, open for 4 more windows after a trigger, as in the paper, phase 5b).
// Network task (core 0): runs the DS-CNN on the last 2 s (100 frames) when the audio task asks;
//   a class alerts when its probability passes its threshold (1 false alarm per hour on tuning).
// Alert task: servo "vibration" rhythm + RGB colour per class. The on-board LED shows the gate:
//   white = open (network running), dim blue = closed.
//
// Modes (serial keys):
//   a  ALWAYS   network every 0.5 s, 240 MHz (no gate; the baseline)
//   g  GATE     network only while the gate is open, 240 MHz all the time      (default)
//   l  GATE+80  as GATE, and the CPU drops to 80 MHz while the gate is closed
// 'i' then 16-bit PCM: inject audio (mixed with the mic; 'I' replaces the mic) until 300 ms without data (tools/inject.py).
// Other keys: '+' / '-' input gain +-6 dB; '0'..'5' test one class's alert (0 alarm, 1 siren,
//   2 doorbell, 3 knock, 4 baby cry, 5 car horn); 'v' print every window's gate scores;
//   'o' all LEDs off / on (for power measurements: the gate LED would add current while open);
//   'z' reset the statistics; 'r' record 5 s in the current mode (tools/record.py saves the WAV);
//   'p' time the pieces of the audio path (FFT, log-mel, gate frame, gate window) at the current clock.
// Every 10 s a [stats] line: gate duty, network runs, CPU time per 20 ms audio block (must stay well
//   under 20000 us), worst case, audio lag (must stay flat: growing = audio lost), time at 80 MHz.
//
// Serial 921600 baud.
// Wiring
//   INMP441: VDD 3V3, GND, L/R GND, SCK GPIO41, WS GPIO42, SD GPIO2
//   Servo (SG90): brown GND, red 5V, orange signal GPIO14
//   RGB LED (common cathode): R -> 220 ohm -> GPIO21, G -> 220 ohm -> GPIO47,
//                             B -> 220 ohm -> GPIO1, long leg (cathode) -> GND

#include <Arduino.h>
#include <ESP_I2S.h>
#include "esp_heap_caps.h"
#define SS_ALLOC(n) heap_caps_malloc((n), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
#include "ss_core.h"
#include "ss_gate.h"

// ---------------- pins ----------------
const int PIN_SCK = 41, PIN_WS = 42, PIN_SD = 2;      // microphone
const int PIN_SERVO = 14;                              // servo signal
const int PIN_R = 21, PIN_G = 47, PIN_B = 1;           // external RGB LED
const int PIN_ONBOARD = 48;                            // on-board RGB LED (WS2812) = gate indicator
const bool RGB_COMMON_ANODE = false;                   // set true for a common-anode LED (long leg to 3V3)

// ---------------- per-class alert look ----------------
// colours: alarm red, siren blue, doorbell green, knock yellow, baby cry pink, car horn cyan
const uint8_t COLOR[SS_CLASSES][3] = {{255, 0, 0}, {0, 0, 255}, {0, 255, 0},
                                      {255, 160, 0}, {255, 0, 120}, {0, 255, 255}};
// vibration rhythms: {on ms, off ms, repeats}
//   alarm 3 x long-ish, siren 1 long, doorbell 2 short, knock 3 quick, baby 2 long, horn 4 fast
const uint16_t RHYTHM[SS_CLASSES][3] = {{400, 200, 3}, {1500, 0, 1}, {150, 150, 2},
                                        {100, 100, 3}, {700, 300, 2}, {100, 80, 4}};
const uint32_t COOLDOWN_MS = 6000;                     // same class alerts at most every 6 s
const uint32_t COLOR_HOLD_MS = 4000;                   // RGB LED stays on this long after an alert

// ---------------- modes and clock ----------------
enum Mode { ALWAYS = 0, GATE = 1, GATE_LOW = 2, IDLE_LOW = 3, IDLE_HIGH = 4 };  // idle: mic read, no processing (power floor)
static const char *MODE_NAME[] = {"ALWAYS (no gate, 240 MHz)", "GATE (240 MHz)", "GATE+80MHz", "IDLE 80 MHz (mic only)", "IDLE 240 MHz (mic only)"};
static volatile int mode = GATE;
const uint32_t MHZ_HIGH = 240, MHZ_LOW = 80;           // never below 80: the I2S/UART bus clock would drop
static SemaphoreHandle_t clockLock;
static volatile uint32_t lowSince = 0, lowAccumMs = 0; // time spent at 80 MHz (statistics)

static void setClock(uint32_t mhz) {
  xSemaphoreTake(clockLock, portMAX_DELAY);
  uint32_t now = millis(), cur = getCpuFrequencyMhz();
  if (cur != mhz) {
    if (cur == MHZ_LOW) lowAccumMs += now - lowSince;
    setCpuFrequencyMhz(mhz);
    if (mhz == MHZ_LOW) lowSince = now;
  }
  xSemaphoreGive(clockLock);
}

static uint32_t lowMsNow() {
  uint32_t ms = lowAccumMs;
  if (getCpuFrequencyMhz() == MHZ_LOW) ms += millis() - lowSince;
  return ms;
}

I2SClass i2s;
static float gainDb = 0.0f;

// ring of log-mel frames; the network copies the last 100 when a window is due
static float ring[SS_FRAMES][SS_MELS];
static volatile int ringPos = 0;
static volatile uint32_t frameCount = 0;
static float window_[SS_MELS * SS_FRAMES];
static TaskHandle_t netTask;
static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
static volatile bool netBusy = false;
static QueueHandle_t alertQueue;                       // class indices to act on
static volatile bool gateOpen = false;                 // current gate decision (LED)
static volatile int netOpenLeft = 0;                   // gate windows left after the one being classified
static volatile bool ledsOff = false, verbose = false, dumping = false;

// last window's gate scores, for the verbose print (written by the audio task, read by loop)
static float lastScores[SG_NOUT];
static volatile uint32_t lastWin = 0, printedWin = 0;
static volatile bool lastOpen = false;

// statistics since the last reset
static uint32_t stWindows, stOpen, stRuns, stSkipped, stBlocks, stBlockMax, stNetMsSum, stStart, stLow0;  // display only
static uint64_t stBlockSum;
static int64_t samplesIn = 0;                 // samples read since boot
static uint32_t audioT0 = 0;                           // micros() of the first block

// 5 s recording ('r'), filled by the audio task, sent by loop()
static int16_t *recBuf = nullptr;
static const int REC_N = SS_SR * 5;
static volatile int recPos = -1;

// 'i' + 16-bit PCM over USB: audio injected into the input (added to the microphone, so room noise stays).
// Ends after 300 ms without data. tools/inject.py sends a WAV at real-time pace.
static const int INJ_N = SS_SR * 2;                     // 2 s ring
static int16_t *injBuf = nullptr;
static volatile uint32_t injW = 0, injR = 0;            // sample counters (write by loop, read by audio task)
static volatile bool injecting = false, injReplace = false;  // 'I': injected audio replaces the mic
static uint32_t injLastMs = 0, injSamples = 0, injUnder = 0;
static uint8_t injOdd = 0; static bool injHaveOdd = false;

// USB-CDC can drop output when no PC reads it; a plain UART has no such setting
#if ARDUINO_USB_CDC_ON_BOOT
#define TX_TIMEOUT(ms) Serial.setTxTimeoutMs(ms)
#else
#define TX_TIMEOUT(ms)
#endif                       // -1 idle, 0..REC_N-1 recording, REC_N done

static void resetStats() {
  stWindows = stOpen = stRuns = stSkipped = stBlocks = stBlockMax = stNetMsSum = 0;
  stBlockSum = 0;
  stStart = millis();
  stLow0 = lowMsNow();
}

struct HP {                                             // 2nd-order Butterworth high-pass, 30 Hz
  float b0, b1, b2, a1, a2, z1 = 0, z2 = 0;
  HP(float fc, float fs) {
    float w = 2 * PI * fc / fs, c = cosf(w), al = sinf(w) / (2 * 0.7071f), a0 = 1 + al;
    b0 = (1 + c) / 2 / a0; b1 = -(1 + c) / a0; b2 = b0; a1 = -2 * c / a0; a2 = (1 - al) / a0;
  }
  float step(float x) { float y = b0 * x + z1; z1 = b1 * x - a1 * y + z2; z2 = b2 * x - a2 * y; return y; }
} hp(30.0f, SS_SR);

// ---------------- outputs ----------------
static void rgb(uint8_t r, uint8_t g, uint8_t b) {
  if (RGB_COMMON_ANODE) { r = 255 - r; g = 255 - g; b = 255 - b; }
  ledcWrite(PIN_R, r); ledcWrite(PIN_G, g); ledcWrite(PIN_B, b);
}

static void servoAngle(int deg) {                       // 50 Hz, 0.5-2.4 ms pulse, 14-bit duty
  uint32_t us = 500 + (uint32_t)deg * 1900 / 180;
  ledcWrite(PIN_SERVO, us * 16384 / 20000);
}

static void buzz(uint16_t ms) {                         // "vibrate": swing the servo back and forth
  uint32_t end = millis() + ms;
  bool side = false;
  while ((int32_t)(end - millis()) > 0) {
    servoAngle(side ? 70 : 110);
    side = !side;
    vTaskDelay(pdMS_TO_TICKS(70));                      // SG90 needs ~60-80 ms for a 40 deg swing
  }
  servoAngle(90);
}

static void alertTask(void *) {
  int k;
  uint32_t colorUntil = 0;
  int shown = -1;
  for (;;) {
    if (xQueueReceive(alertQueue, &k, pdMS_TO_TICKS(100)) == pdTRUE) {
      if (!ledsOff) rgb(COLOR[k][0], COLOR[k][1], COLOR[k][2]);
      for (int r = 0; r < RHYTHM[k][2]; r++) {
        buzz(RHYTHM[k][0]);
        if (RHYTHM[k][1]) vTaskDelay(pdMS_TO_TICKS(RHYTHM[k][1]));
      }
      colorUntil = millis() + COLOR_HOLD_MS;
      xQueueReset(alertQueue);                          // drop alerts that queued while buzzing
    }
    if (colorUntil && (int32_t)(millis() - colorUntil) > 0) { rgb(0, 0, 0); colorUntil = 0; }
    int want = ledsOff ? 0 : (gateOpen ? 2 : 1);        // gate indicator on the on-board LED
    if (want != shown) {
      if (want == 0) rgbLedWrite(PIN_ONBOARD, 0, 0, 0);
      else if (want == 1) rgbLedWrite(PIN_ONBOARD, 0, 0, 4);
      else rgbLedWrite(PIN_ONBOARD, 60, 60, 60);
      shown = want;
    }
  }
}

static void trigger(int k) {
  static uint32_t last[SS_CLASSES] = {0};
  uint32_t now = millis();
  if (last[k] && now - last[k] < COOLDOWN_MS) return;
  last[k] = now;
  xQueueSend(alertQueue, &k, 0);
}

// 'p': time the pieces of the audio path on fixed data at the current clock (diagnostic). Runs
// inside the audio task (the gate's buffers are not shared); feeds the gate 50 fake frames, so
// its scores are meaningless for the next 2 s, and ~1 s of audio is lost (audio lag jumps once).
static volatile bool profileReq = false;
static void profile() {
  static float xx[SG_NFFT], re[SS_NFFT], im[SS_NFFT], mel[SS_MELS], o[SG_NOUT];
  for (int i = 0; i < SG_NFFT; i++) xx[i] = 0.05f * sinf(i * 0.37f) + 0.01f * ((i * 7919) % 101) / 101.0f;
  const int N = 50;
  uint32_t t;
  volatile float sink = 0;
  t = micros(); for (int i = 0; i < N; i++) { memcpy(re, xx, sizeof(re)); memset(im, 0, sizeof(im)); ss_fft(re, im); } uint32_t tFft = (micros() - t) / N;
  t = micros(); for (int i = 0; i < N; i++) ss_frame(xx, mel); uint32_t tMel = (micros() - t) / N;
  t = micros(); for (int i = 0; i < N; i++) for (int k = 0; k < SG_BINS; k++) sink = sink + sg_log10(xx[k] * xx[k] + 1e-10f); uint32_t tLog = (micros() - t) / N;
  t = micros(); for (int i = 0; i < N; i++) for (int k = 0; k < SG_BINS; k++) sink = sink + sqrtf(xx[k] * xx[k] + 1e-10f); uint32_t tSqrt = (micros() - t) / N;
  t = micros(); for (int i = 0; i < N; i++) sg_frame(xx); uint32_t tGate = (micros() - t) / N;
  t = micros(); for (int i = 0; i < 10; i++) sg_window_scores(o); uint32_t tWin = (micros() - t) / 10;
  Serial.printf("[profile] %u MHz: fft512 %u us, log-mel frame %u us, 513 log10 %u us, 513 sqrtf %u us, "
                "gate frame %u us, gate window %u us\n", getCpuFrequencyMhz(), tFft, tMel, tLog, tSqrt, tGate, tWin);
}

// ---------------- audio ----------------
static void audioTask(void *) {
  static int32_t raw[SS_HOP];
  static float buf[SS_NFFT];                            // last 512 samples (log-mel)
  static float x[SS_HOP];                               // this block, filtered, in [-1, 1]
  float mel[SS_MELS], sc[SG_NOUT];
  int filled = 0;
  for (;;) {
    size_t want = sizeof(raw), got = 0;
    while (got < want) got += i2s.readBytes((char *)raw + got, want - got);
    if (profileReq) { profile(); profileReq = false; }
    uint32_t t0 = micros();
    if (!audioT0) audioT0 = t0;
    samplesIn += SS_HOP;
    if (mode >= IDLE_LOW) { injR = injW; continue; }   // power floor: mic and I2S (and USB input) run, nothing else
    float g = powf(10.0f, gainDb / 20.0f);
    bool inj = injecting && injW - injR >= SS_HOP;
    if (injecting && !inj) injUnder++;
    for (int i = 0; i < SS_HOP; i++) {
      float v = (raw[i] >> 8) / 8388608.0f;
      if (inj) { float u = injBuf[(injR + i) % INJ_N] / 32768.0f; v = injReplace ? u : v + u; }
      x[i] = hp.step(v) * g;
    }
    if (inj) injR = injR + SS_HOP;
    if (recPos >= 0 && recPos < REC_N) {                // 'r': keep 5 s (+12 dB, as the mic test)
      int p = recPos;
      for (int i = 0; i < SS_HOP && p < REC_N; i++, p++)
        recBuf[p] = (int16_t)constrain(x[i] * 4.0f * 32767.0f, -32768.0f, 32767.0f);
      recPos = p;
    }

    // wake gate: two 10 ms hops per 20 ms block; a window is due every 0.5 s
    bool due = false;
    int open = 0;
    for (int h = 0; h < SS_HOP; h += SG_HOP) {
      int o;
      if (sg_push(x + h, sc, &o)) { due = true; open = o; }
    }

    // log-mel for the network
    memmove(buf, buf + SS_HOP, (SS_NFFT - SS_HOP) * sizeof(float));
    memcpy(buf + SS_NFFT - SS_HOP, x, SS_HOP * sizeof(float));
    if (filled < SS_NFFT) filled += SS_HOP;
    if (filled >= SS_NFFT) {
      ss_frame(buf, mel);
      portENTER_CRITICAL(&mux);
      memcpy(ring[ringPos], mel, sizeof(mel));
      ringPos = (ringPos + 1) % SS_FRAMES;
      frameCount = frameCount + 1;
      portEXIT_CRITICAL(&mux);
    }

    if (due) {
      gateOpen = open;
      memcpy(lastScores, sc, sizeof(sc));
      lastOpen = open;
      lastWin = lastWin + 1;
      stWindows++;
      if (open) stOpen++;
      bool run = mode == ALWAYS || open;
      if (run && frameCount >= SS_FRAMES) {
        if (netBusy) stSkipped++;
        else { netOpenLeft = mode == ALWAYS ? 1 : sg_open_left(); xTaskNotifyGive(netTask); }
      }
    }
    uint32_t dt = micros() - t0;
    stBlocks++;
    stBlockSum += dt;
    if (dt > stBlockMax) stBlockMax = dt;
  }
}

// ---------------- network ----------------
static void networkTask(void *) {
  float prob[SS_CLASSES];
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    netBusy = true;
    if (mode == GATE_LOW) setClock(MHZ_HIGH);
    portENTER_CRITICAL(&mux);
    int start = ringPos;
    for (int t = 0; t < SS_FRAMES; t++)
      for (int m = 0; m < SS_MELS; m++) window_[m * SS_FRAMES + t] = ring[(start + t) % SS_FRAMES][m];
    uint32_t fc = frameCount;
    portEXIT_CRITICAL(&mux);

    uint32_t t0 = micros();
    ss_net(window_, prob);
    uint32_t ms = (micros() - t0) / 1000;
    stRuns++;
    stNetMsSum += ms;

    // the most confident class above its threshold alerts (one alert per window)
    int best = -1;
    for (int k = 0; k < SS_CLASSES; k++)
      if (prob[k] >= SS_THRESH[k] && (best < 0 || prob[k] / SS_THRESH[k] > prob[best] / SS_THRESH[best])) best = k;
    if (best >= 0) trigger(best);

    if (!dumping) {
      Serial.printf("t=%7.1f net=%4ums |", fc * 0.02f, ms);
      for (int k = 0; k < SS_CLASSES; k++) Serial.printf(" %s %.2f", SS_NAMES[k], prob[k]);
      if (best >= 0) Serial.printf("  >>> ALERT %s", SS_NAMES[best]);
      Serial.println();
    }
    // last open window classified: back to the low clock until the gate opens again
    if (mode == GATE_LOW && netOpenLeft <= 0) setClock(MHZ_LOW);
    netBusy = false;
  }
}

static void setMode(int m) {
  mode = m;
  if (m == IDLE_LOW) setClock(MHZ_LOW);
  else if (m != GATE_LOW) setClock(MHZ_HIGH);
  else if (!netBusy && !gateOpen) setClock(MHZ_LOW);
  resetStats();
  Serial.printf("mode: %s\n", MODE_NAME[m]);
}

static void printStats() {
  uint32_t el = millis() - stStart;
  if (!el || !stBlocks) return;
  float lagMs = (micros() - audioT0) / 1000.0f - samplesIn / 16.0f;
  Serial.printf("[stats] %s  %4.0fs  clock now %u MHz, %.0f%% of the time at 80  gate open %u/%u windows (%.0f%%)  "
                "net runs %u (avg %u ms) skipped %u  audio block avg %llu us max %u us (budget 20000)  audio lag %.0f ms\n",
                MODE_NAME[mode], el / 1000.0f, getCpuFrequencyMhz(), 100.0f * (lowMsNow() - stLow0) / el, stOpen,
                stWindows, stWindows ? 100.0f * stOpen / stWindows : 0.0f, stRuns, stRuns ? stNetMsSum / stRuns : 0,
                stSkipped, stBlockSum / stBlocks, stBlockMax, lagMs);
}

void setup() {
  Serial.setRxBufferSize(16384);                       // room for injected audio
  Serial.begin(921600);
  TX_TIMEOUT(0);                                       // never block when no PC is reading the USB port
  delay(1500);
  Serial.println("\nSafeSound detector + G2 wake gate + servo + RGB");
  Serial.printf("model: width %d, blocks %d; PSRAM %u bytes; CPU %u MHz\n", SS_WIDTH, SS_BLOCKS, ESP.getPsramSize(),
                getCpuFrequencyMhz());
  clockLock = xSemaphoreCreateMutex();

  ledcAttach(PIN_SERVO, 50, 14);
  servoAngle(90);
  ledcAttach(PIN_R, 5000, 8); ledcAttach(PIN_G, 5000, 8); ledcAttach(PIN_B, 5000, 8);
  rgb(0, 0, 0);
  pinMode(PIN_ONBOARD, OUTPUT);
  rgbLedWrite(PIN_ONBOARD, 0, 0, 4);

  if (!ss_init()) { Serial.println("ERROR: no PSRAM for the network buffers"); while (true) delay(1000); }
  sg_init();
  {  // self-test: esp-dsp FFT == plain C FFT (the one checked against PyTorch and Python)
    static float r1[SS_NFFT], i1[SS_NFFT], r2[SS_NFFT], i2[SS_NFFT];
    for (int i = 0; i < SS_NFFT; i++) { r1[i] = r2[i] = sinf(i * 0.37f) + 0.3f * cosf(i * 1.9f); i1[i] = i2[i] = 0.1f * sinf(i * 0.05f); }
    ss_fft(r1, i1);
    ss_fft_c(r2, i2);
    float d = 0, mx = 0;
    for (int i = 0; i < SS_NFFT; i++) {
      d = fmaxf(d, fmaxf(fabsf(r1[i] - r2[i]), fabsf(i1[i] - i2[i])));
      mx = fmaxf(mx, fmaxf(fabsf(r2[i]), fabsf(i2[i])));
    }
    Serial.printf("FFT self-test (esp-dsp vs C): max difference %.2e of peak %.1f -> %s\n", d, mx,
                  d < 1e-4f * mx ? "OK" : "MISMATCH");
  }
  recBuf = (int16_t *)SS_ALLOC(REC_N * sizeof(int16_t));
  injBuf = (int16_t *)SS_ALLOC(INJ_N * sizeof(int16_t));
  i2s.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  if (!i2s.begin(I2S_MODE_STD, SS_SR, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.println("ERROR: I2S did not start"); while (true) delay(1000);
  }
  alertQueue = xQueueCreate(4, sizeof(int));
  xTaskCreatePinnedToCore(alertTask, "alert", 4096, nullptr, 2, nullptr, 0);
  xTaskCreatePinnedToCore(networkTask, "net", 16384, nullptr, 1, &netTask, 0);
  xTaskCreatePinnedToCore(audioTask, "audio", 16384, nullptr, 5, nullptr, 1);

  // short start-up check of the outputs: each colour + a tiny buzz
  for (int k = 0; k < SS_CLASSES; k++) { rgb(COLOR[k][0], COLOR[k][1], COLOR[k][2]); delay(150); }
  rgb(0, 0, 0);
  buzz(200);
  setMode(GATE);
  Serial.println("keys: a/g/l mode, v window scores, o LEDs, z reset stats, r record 5 s, p profile, +/- gain, 0-5 test alert");
}

static void sendRecording() {                           // header + 16-bit PCM, as mic_test does
  dumping = true;
  delay(50);
  Serial.printf("\nREC %d %d\n", SS_SR, REC_N);
  TX_TIMEOUT(1000);                          // a PC is reading now: let the data through
  for (int i = 0; i < REC_N; i += 512) Serial.write((uint8_t *)(recBuf + i), min(512, REC_N - i) * 2);
  Serial.flush();
  TX_TIMEOUT(0);
  dumping = false;
  recPos = -1;
}

void loop() {
  static uint32_t lastStats = millis();
  if (injecting) {
    uint8_t b[512];
    int n;
    while ((n = Serial.available()) > 0) {
      n = Serial.read(b, min(n, (int)sizeof(b)));
      injLastMs = millis();
      for (int k = 0; k < n; k++) {
        if (!injHaveOdd) { injOdd = b[k]; injHaveOdd = true; continue; }
        injHaveOdd = false;
        if (injW - injR < (uint32_t)INJ_N) { injBuf[injW % INJ_N] = (int16_t)(injOdd | (b[k] << 8)); injW = injW + 1; injSamples++; }
      }
    }
    if (millis() - injLastMs > 300 && injW - injR < (uint32_t)SS_HOP) {
      injecting = false;
      Serial.printf("inject end: %u samples (%.1f s), %u blocks without data\n", injSamples, injSamples / (float)SS_SR, injUnder);
    }
    if (millis() - lastStats >= 10000) { lastStats = millis(); printStats(); }
    delay(2);
    return;
  }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '+') gainDb += 6;
    if (c == '-') gainDb -= 6;
    if (c == '+' || c == '-') Serial.printf("gain %+.0f dB\n", gainDb);
    if (c >= '0' && c <= '5') {
      int k = c - '0';
      Serial.printf("test alert: %s\n", SS_NAMES[k]);
      xQueueSend(alertQueue, &k, 0);
    }
    if (c == 'a') setMode(ALWAYS);
    if (c == 'g') setMode(GATE);
    if (c == 'l') setMode(GATE_LOW);
    if (c == 'n') setMode(IDLE_LOW);
    if (c == 'N') setMode(IDLE_HIGH);
    if (c == 'v') { verbose = !verbose; Serial.printf("window scores %s\n", verbose ? "on" : "off"); }
    if (c == 'o') { ledsOff = !ledsOff; if (ledsOff) rgb(0, 0, 0); Serial.printf("LEDs %s\n", ledsOff ? "off" : "on"); }
    if (c == 'z') { resetStats(); Serial.println("stats reset"); }
    if (c == 'p') profileReq = true;
    if ((c == 'i' || c == 'I') && injBuf) {
      injReplace = c == 'I';
      injR = injW = 0; injSamples = injUnder = 0; injHaveOdd = false; injLastMs = millis(); injecting = true;
      Serial.println(injReplace ? "inject start (replacing the mic)" : "inject start (mixed with the mic)");
      break;                                            // the rest of the input is audio
    }
    if (c == 'r' && recBuf && recPos < 0) {
      Serial.printf("recording 5 s at %u MHz ...\n", getCpuFrequencyMhz());
      recPos = 0;
    }
  }
  if (recPos >= REC_N) sendRecording();
  if (verbose && lastWin != printedWin && !dumping) {
    printedWin = lastWin;
    float mx = 0;
    Serial.printf("gate %s |", lastOpen ? "OPEN  " : "closed");
    for (int c = 0; c < SG_NOUT; c++) { Serial.printf(" %s %.2f", SG_NAMES[c], lastScores[c]); if (lastScores[c] > mx) mx = lastScores[c]; }
    Serial.printf("  (max %.2f, tau %.1f)\n", mx, SG_TAU);
  }
  if (millis() - lastStats >= 10000 && !dumping) { lastStats = millis(); printStats(); }
  delay(20);
}
