// Table Tennis Motion Game: the board is the paddle.
// One sketch, three modes, BOOT button cycles them:
//   Record - streams raw 200 Hz samples to the PC logger and counts swings.
//   Play   - detects each swing, classifies it, sends one swing message.
//   Test   - Play plus the live-test screen (expected / predicted / count).
#include <Arduino.h>
#include <Lab3Support.h>
#include "config.h"
#include "protocol.h"
#include "sampler.h"
#include "swing_detector.h"
#include "classifier.h"
#include "link.h"

using namespace TT;

static Sampler sampler;
static SwingDetector detector;
static Classifier classifier;
static Link radio;

static Mode mode = MODE_RECORD;
static bool imuReady = false, modelReady = false;

// Raw stream
static RawPacket rawPkt;
static uint32_t rawPackets = 0;

// Record screen state
static uint8_t recPerson = 0, recClass = 0, recSet = 0;
static uint32_t recSwings = 0;

// Play / Test screen state
static uint32_t swingSeq = 0;
static Prediction lastPred;
static float lastPower = 0;
static bool haveSwing = false;
static uint8_t scoreYou = 0, scoreOpp = 0;
static uint8_t testExpected = 255;
static uint16_t testCorrect = 0, testTotal = 0;

static uint32_t lastOled = 0, lastStatus = 0, lastBattery = 0;
static int battery = -1;
static bool screenDirty = true;

// ---- Helpers ---------------------------------------------------------------
static int16_t toFixed(float v, float lsb) {
    float r = roundf(v * lsb);
    if (r > 32767) r = 32767;
    if (r < -32768) r = -32768;
    return static_cast<int16_t>(r);
}

static void setMode(Mode m) {
    mode = m;
    rawPkt.count = 0;
    screenDirty = true;
    Serial.printf("Mode -> %s\n", m == MODE_RECORD ? "RECORD" : m == MODE_PLAY ? "PLAY" : "TEST");
}

static void pollButton(uint32_t now) {
    static bool lastLevel = HIGH, stable = HIGH;
    static uint32_t changedAt = 0;
    const bool level = digitalRead(BOOT_PIN);
    if (level != lastLevel) { lastLevel = level; changedAt = now; }
    if (now - changedAt > DEBOUNCE_MS && level != stable) {
        stable = level;
        if (stable == LOW) setMode(static_cast<Mode>((mode + 1) % MODE_COUNT));
    }
}

static void handlePacket(const uint8_t *buf, int len) {
    if (len < 1) return;
    switch (buf[0]) {
    case 'H':
        if (len >= (int)sizeof(HelloPacket)) {
            const auto *p = reinterpret_cast<const HelloPacket *>(buf);
            if (p->mode < MODE_COUNT && p->mode != mode) setMode(static_cast<Mode>(p->mode));
        }
        break;
    case 'L':
        if (len >= (int)sizeof(LabelPacket)) {
            const auto *p = reinterpret_cast<const LabelPacket *>(buf);
            if (p->cls != recClass || p->set != recSet || p->person != recPerson) recSwings = 0;
            recPerson = p->person; recClass = p->cls; recSet = p->set;
            screenDirty = true;
        }
        break;
    case 'C':
        if (len >= (int)sizeof(ScorePacket)) {
            const auto *p = reinterpret_cast<const ScorePacket *>(buf);
            scoreYou = p->you; scoreOpp = p->opp;
            screenDirty = true;
        }
        break;
    case 'T':
        if (len >= (int)sizeof(TestPacket)) {
            const auto *p = reinterpret_cast<const TestPacket *>(buf);
            testExpected = p->expected; testCorrect = p->correct; testTotal = p->total;
            screenDirty = true;
        }
        break;
    }
}

static void sendSwing(const SwingWindow &w, const Prediction &p, uint32_t now) {
    SwingPacket s = {};
    s.type = 'S';
    s.seq = swingSeq++;
    const uint32_t age = now - w.onsetMs;
    s.ageMs = age > 65535 ? 65535 : age;
    s.cls = static_cast<uint8_t>(p.cls);
    s.confidence = static_cast<uint8_t>(roundf(p.confidence * 255));
    s.power = static_cast<uint8_t>(roundf(w.power * 255));
    for (int i = 0; i < NUM_CLASSES; ++i) s.probs[i] = static_cast<uint8_t>(roundf(p.probs[i] * 255));
    radio.send(&s, sizeof(s), now);
}

static void sendStatus(uint32_t now) {
    StatusPacket st = {};
    st.type = 'B';
    st.mode = mode;
    st.battery = static_cast<int8_t>(battery);
    st.sampleIndex = sampler.sampleIndex();
    st.readFailures = sampler.readFailures();
    st.queueDrops = sampler.queueDrops();
    st.swings = detector.count();
    radio.send(&st, sizeof(st), now);
}

// ---- USB model test (tools/board_check.py) ---------------------------------
// "W v0 v1 ... v299\n": a 50 x 6 window as the model sees it (scaled floats,
// time-major). Reply "P cls confidence inference_us p0 .. p5\n".
static void handleTestLine(char *s) {
    if (s[0] == 'T') {                    // per-operator timing of the last inference
        classifier.printProfile();
        return;
    }
    if (s[0] != 'W') return;
    static SwingWindow w;
    char *p = s + 1;
    int got = 0;
    for (; got < WINDOW_LEN * CHANNELS; ++got) {
        char *end;
        const float v = strtof(p, &end);
        if (end == p) break;              // fewer numbers than a window: part of the line was lost
        w.x[got / CHANNELS][got % CHANNELS] = v;
        p = end;
    }
    while (*p == ' ' || *p == '\r') ++p;
    if (got != WINDOW_LEN * CHANNELS || *p != 0) {
        Serial.printf("E %d\n", got);     // incomplete or garbled window: the PC resends it
        return;
    }
    const Prediction r = classifier.predict(w);
    Serial.printf("P %d %.4f %lu", r.cls, r.confidence, (unsigned long)r.inferenceUs);
    for (int i = 0; i < NUM_CLASSES; ++i) Serial.printf(" %.4f", r.probs[i]);
    Serial.print("\n");
}

static void pollSerialTest() {
    static char line[4096];
    static size_t n = 0;
    while (Serial.available()) {
        const char c = (char)Serial.read();
        if (c == '\n') {
            line[n] = 0;
            handleTestLine(line);
            n = 0;
        } else if (n < sizeof(line) - 1) {
            line[n++] = c;
        }
    }
}

// ---- OLED (5 lines of about 21 characters) ---------------------------------
static void powerBar(char *out, float power) {
    const int n = static_cast<int>(roundf(power * 12));
    int i = 0;
    out[i++] = 'P'; out[i++] = ' '; out[i++] = '[';
    for (int k = 0; k < 12; ++k) out[i++] = k < n ? '#' : ' ';
    out[i++] = ']';
    snprintf(out + i, 6, " %d", static_cast<int>(roundf(power * 100)));
}

static const char *className(int c) {
    if (c >= 0 && c < NUM_CLASSES) return CLASS_NAMES[c];
    return c == 255 ? "(no model)" : "?";
}

static void drawScreen(uint32_t now) {
    char l[5][24];
    char linkTxt[12];
    if (radio.hasPeer(now)) snprintf(linkTxt, sizeof(linkTxt), "%s ok", radio.kind());
    else snprintf(linkTxt, sizeof(linkTxt), "no PC");
    switch (mode) {
    case MODE_RECORD:
        snprintf(l[0], 24, "REC  S%u  set %u", recPerson, recSet);
        if (recPerson) snprintf(l[1], 24, "%s", className(recClass));
        else snprintf(l[1], 24, "%s", radio.hasPeer(now) ? radio.networkName() : radio.ipText().c_str());
        snprintf(l[2], 24, "Swings %lu", (unsigned long)recSwings);
        snprintf(l[3], 24, "Pkts %lu %s", (unsigned long)rawPackets, linkTxt);
        snprintf(l[4], 24, "Batt %d%%", battery);
        break;
    case MODE_PLAY:
        snprintf(l[0], 24, "YOU %u - %u BOT", scoreYou, scoreOpp);
        snprintf(l[1], 24, "%s", haveSwing ? className(lastPred.cls) : "Swing to serve");
        snprintf(l[2], 24, "Conf %d%%", static_cast<int>(roundf(lastPred.confidence * 100)));
        powerBar(l[3], lastPower);
        snprintf(l[4], 24, "%s  Batt %d%%", linkTxt, battery);
        break;
    default:
        snprintf(l[0], 24, "LIVE TEST");
        snprintf(l[1], 24, "Exp  %s", testExpected == 255 ? "-" : className(testExpected));
        snprintf(l[2], 24, "Pred %s", haveSwing ? className(lastPred.cls) : "-");
        snprintf(l[3], 24, "%u / %u correct", testCorrect, testTotal);
        snprintf(l[4], 24, "Inf %.1f ms", lastPred.inferenceUs / 1000.0f);
        break;
    }
    Lab3::clearDisplay();
    for (int i = 0; i < 5; ++i) Lab3::textLine(i, l[i]);
    Lab3::sendDisplay();
}

// ---- Arduino ---------------------------------------------------------------
void setup() {
    pinMode(BOOT_PIN, INPUT_PULLUP);
    if (!Lab3::initBoard()) { for (;;) delay(1000); }
    Serial.setRxBufferSize(4096);   // room for a whole 2.6 KB test window from tools/board_check.py
    Lab3::initDisplay();
    imuReady = Lab3::initIMU();
    if (!imuReady) { Lab3::drawError("IMU ERROR", "check board"); for (;;) delay(1000); }
    {
        char line[24];
        snprintf(line, sizeof(line), "Starting %s...", radio.kind());
        Lab3::clearDisplay(); Lab3::textLine(0, line); Lab3::sendDisplay();
    }
    if (!radio.begin()) { Lab3::drawError("LINK ERROR", radio.kind()); for (;;) delay(1000); }
    modelReady = classifier.begin();
    if (modelReady)
        Serial.printf("model loaded: %u bytes, arena used %u of %u bytes\n", (unsigned)classifier.modelBytes(),
                      (unsigned)classifier.arenaUsed(), (unsigned)Classifier::ARENA_BYTES);
    Serial.printf("%s %s %s, %s, model %s\n", radio.kind(),
                  radio.station() ? "joined" : "hosting", radio.networkName(),
                  radio.ipText().c_str(), modelReady ? "loaded" : "none");
    {
        char line[24];
        Lab3::clearDisplay();
#if defined(TT_LINK_BLE)
        Lab3::textLine(0, "Bluetooth ready");
#elif defined(TT_LINK_DUAL)
        Lab3::textLine(0, radio.station() ? "Joined Wi-Fi + BT" : "Hosting Wi-Fi + BT");
#else
        Lab3::textLine(0, radio.station() ? "Joined Wi-Fi" : "Hosting Wi-Fi");
#endif
        snprintf(line, sizeof(line), "%s", radio.networkName()); Lab3::textLine(1, line);
        snprintf(line, sizeof(line), "%s", radio.ipText().c_str()); Lab3::textLine(2, line);
        Lab3::sendDisplay();
        delay(1500);
    }
    rawPkt.type = 'R';
    battery = Lab3::batteryPercent();
    if (!sampler.begin()) { Lab3::drawError("TASK ERROR", "sampler"); for (;;) delay(1000); }
}

void loop() {
    const uint32_t now = millis();
    pollButton(now);
    pollSerialTest();

    uint8_t buf[64];
    int len;
    while ((len = radio.poll(buf, sizeof(buf), now)) > 0) handlePacket(buf, len);

    TimedSample ts;
    SwingWindow win;
    while (sampler.next(ts)) {
        const bool swing = detector.push(ts.s, ts.index, win);
        // Raw samples go out in every mode: in Play the PC uses them to track where
        // the paddle points and how hard and which way each swing goes.
        if (rawPkt.count == 0) rawPkt.firstIndex = ts.index;
        RawSample &r = rawPkt.samples[rawPkt.count++];
        r.tMs = ts.s.timeMs;
        r.ax = toFixed(ts.s.ax, ACC_LSB_PER_G);
        r.ay = toFixed(ts.s.ay, ACC_LSB_PER_G);
        r.az = toFixed(ts.s.az, ACC_LSB_PER_G);
        r.gx = toFixed(ts.s.gx, GYRO_LSB_PER_DPS);
        r.gy = toFixed(ts.s.gy, GYRO_LSB_PER_DPS);
        r.gz = toFixed(ts.s.gz, GYRO_LSB_PER_DPS);
        // Send at RAW_PER_PACKET, or earlier if one more sample would not fit the
        // link (a BLE notification before the PC has raised the MTU).
        if (rawPkt.count == RAW_PER_PACKET ||
            8 + sizeof(RawSample) * (rawPkt.count + 1) > radio.maxPayload()) {
            if (radio.send(&rawPkt, 8 + sizeof(RawSample) * rawPkt.count, millis())) ++rawPackets;
            rawPkt.count = 0;
        }
        if (mode == MODE_RECORD) {
            if (swing) { ++recSwings; screenDirty = true; }
        } else if (swing) {
            lastPred = classifier.predict(win);
            lastPower = win.power;
            haveSwing = true;
            sendSwing(win, lastPred, millis());
            screenDirty = true;
        }
    }

    if (now - lastBattery > 10000) { lastBattery = now; battery = Lab3::batteryPercent(); }
    static uint32_t lastDiag = 0, lastDiagIndex = 0;
    if (now - lastDiag >= 2000) {
        const uint32_t idx = sampler.sampleIndex();
#ifdef TT_LINK_BLE
        const int ch = 0, rssi = 0;
#else
        const int ch = WiFi.channel(), rssi = radio.station() ? WiFi.RSSI() : 0;
#endif
        Serial.printf("[diag] %s %s %s ip=%s up=%d ch=%d rssi=%d | %lu Hz fails=%lu drops=%lu | peer=%d sent=%lu\n",
                      radio.kind(), radio.station() ? "joined" : "hosting", radio.networkName(),
                      radio.ipText().c_str(), (int)radio.wifiUp(), ch, rssi,
                      (unsigned long)((idx - lastDiagIndex) * 1000UL / (now - lastDiag ? now - lastDiag : 1)),
                      (unsigned long)sampler.readFailures(), (unsigned long)sampler.queueDrops(),
                      (int)radio.hasPeer(now), (unsigned long)radio.sent());
        lastDiag = now; lastDiagIndex = idx;
    }
    if (now - lastStatus >= STATUS_PERIOD_MS) { lastStatus = now; sendStatus(now); }

    // Never refresh the OLED during a capture window: in Play mode the refresh
    // would delay the swing message. Record mode refreshes on a timer.
    const bool due = mode == MODE_RECORD ? now - lastOled >= OLED_PERIOD_MS
                                         : screenDirty || now - lastOled >= 2000;
    if (due && !detector.capturing()) {
        lastOled = millis();
        screenDirty = false;
        drawScreen(now);
    }
    delay(1);
}
