#pragma once
// Project constants. The swing-window values must match common/windowing.py.
#include <Arduino.h>

namespace TT {
// ---- Sampling --------------------------------------------------------------
constexpr uint32_t SAMPLE_PERIOD_MS = 5;    // 200 samples/s
constexpr uint32_t SAMPLE_QUEUE_LEN = 128;  // 0.64 s of slack between sampler and loop

// ---- Swing detector (Play mode, and swing counting in Record mode) ---------
constexpr float ONSET_DPS = 400.0f;         // rotation magnitude threshold, tuned on the first recording
constexpr int ONSET_COUNT = 3;              // samples in a row above threshold (15 ms)
constexpr int PRE_SAMPLES = 40;             // 0.2 s before onset at 200 Hz
constexpr int POST_SAMPLES = 60;            // 0.3 s from onset (onset included)
constexpr int WINDOW_RAW = PRE_SAMPLES + POST_SAMPLES; // 100 samples = ring size
constexpr int REFRACTORY_SAMPLES = 60;      // ignore onsets for 300 ms after a window
constexpr int WINDOW_LEN = WINDOW_RAW / 2;  // 50 steps at 100 Hz (pairs averaged)
constexpr int CHANNELS = 6;                 // ax ay az gx gy gz
constexpr float ACC_SCALE = 16.0f;          // g      -> -1..1
constexpr float GYRO_SCALE = 1024.0f;       // dps    -> -1..1

// ---- Link ------------------------------------------------------------------
constexpr const char *AP_PREFIX = "TTPaddle-";   // + last 4 hex digits of the MAC
constexpr const char *AP_PASSWORD = "pingpong428";
constexpr uint16_t UDP_PORT = 4210;              // board listens and sends from here
constexpr int RAW_PER_PACKET = 5;                // 40 packets/s: 25 ms batches keep play responsive
constexpr uint32_t STATUS_PERIOD_MS = 1000;
constexpr uint32_t PEER_TIMEOUT_MS = 5000;       // forget the PC after silence

// ---- UI ----------------------------------------------------------------------
constexpr int BOOT_PIN = 0;                      // BOOT button, active low
constexpr uint32_t DEBOUNCE_MS = 40;
constexpr uint32_t OLED_PERIOD_MS = 500;
constexpr float MIN_CONFIDENCE = 0.60f;          // game treats lower as "no hit"

enum Mode : uint8_t { MODE_RECORD = 0, MODE_PLAY = 1, MODE_TEST = 2, MODE_COUNT = 3 };

constexpr int NUM_CLASSES = 6;
static const char *const CLASS_NAMES[NUM_CLASSES] = {
    "None", "FH drive", "BH drive", "FH topspin", "BH slice", "Smash"};
}
