#pragma once
// Ring buffer of the last 100 samples, onset detection and window builder.
// The same rules are implemented in common/windowing.py for training data;
// change both together.
#include <math.h>
#include <Lab3Support.h>
#include "config.h"

namespace TT {
struct SwingWindow {
    float x[WINDOW_LEN][CHANNELS];  // scaled to about -1..1, ready for the model
    float power;                    // peak rotation / 1024, clamped 0..1
    uint32_t onsetMs;               // board time of the onset sample
    uint32_t onsetIndex;
};

class SwingDetector {
public:
    // Feed one sample. Returns true when a complete window is ready in `out`.
    bool push(const Lab3::Sample &s, uint32_t index, SwingWindow &out) {
        ring_[head_] = s;
        head_ = (head_ + 1) % WINDOW_RAW;
        if (filled_ < WINDOW_RAW) ++filled_;

        const float mag = sqrtf(s.gx * s.gx + s.gy * s.gy + s.gz * s.gz);
        if (capturing_) {
            if (--remaining_ == 0) {
                capturing_ = false;
                refractory_ = REFRACTORY_SAMPLES;
                build(out);
                return true;
            }
            return false;
        }
        if (refractory_ > 0) { --refractory_; above_ = 0; return false; }

        above_ = (mag > ONSET_DPS) ? above_ + 1 : 0;
        if (above_ == ONSET_COUNT && filled_ >= PRE_SAMPLES + ONSET_COUNT) {
            // Onset is the first of the samples above threshold.
            onsetIndex_ = index - (ONSET_COUNT - 1);
            onsetMs_ = s.timeMs - (ONSET_COUNT - 1) * SAMPLE_PERIOD_MS;
            capturing_ = true;
            remaining_ = POST_SAMPLES - ONSET_COUNT;  // samples still needed
            above_ = 0;
            if (remaining_ == 0) { capturing_ = false; refractory_ = REFRACTORY_SAMPLES; build(out); return true; }
        }
        return false;
    }
    bool capturing() const { return capturing_; }
    uint32_t count() const { return count_; }

private:
    void build(SwingWindow &out) {
        // Oldest sample sits at head_ once the ring is full.
        float peak = 0;
        for (int k = 0; k < WINDOW_LEN; ++k) {
            const Lab3::Sample &a = ring_[(head_ + 2 * k) % WINDOW_RAW];
            const Lab3::Sample &b = ring_[(head_ + 2 * k + 1) % WINDOW_RAW];
            out.x[k][0] = (a.ax + b.ax) * 0.5f / ACC_SCALE;
            out.x[k][1] = (a.ay + b.ay) * 0.5f / ACC_SCALE;
            out.x[k][2] = (a.az + b.az) * 0.5f / ACC_SCALE;
            out.x[k][3] = (a.gx + b.gx) * 0.5f / GYRO_SCALE;
            out.x[k][4] = (a.gy + b.gy) * 0.5f / GYRO_SCALE;
            out.x[k][5] = (a.gz + b.gz) * 0.5f / GYRO_SCALE;
            const float ma = sqrtf(a.gx * a.gx + a.gy * a.gy + a.gz * a.gz);
            const float mb = sqrtf(b.gx * b.gx + b.gy * b.gy + b.gz * b.gz);
            peak = fmaxf(peak, fmaxf(ma, mb));
        }
        out.power = fminf(1.0f, peak / GYRO_SCALE);
        out.onsetMs = onsetMs_;
        out.onsetIndex = onsetIndex_;
        ++count_;
    }

    Lab3::Sample ring_[WINDOW_RAW];
    int head_ = 0, filled_ = 0;
    int above_ = 0, remaining_ = 0, refractory_ = 0;
    bool capturing_ = false;
    uint32_t onsetMs_ = 0, onsetIndex_ = 0, count_ = 0;
};
}
