#pragma once
// Model loading and inference. Placeholder until the model is trained (Step 2):
// returns "no model" so Play mode can already send onset time and power.
#include "config.h"
#include "swing_detector.h"

namespace TT {
struct Prediction {
    int cls = 255;            // 255 = no model loaded
    float confidence = 0;
    float probs[NUM_CLASSES] = {0};
    uint32_t inferenceUs = 0;
};

class Classifier {
public:
    bool begin() { return false; }   // true once a model is compiled in
    bool loaded() const { return false; }
    Prediction predict(const SwingWindow &) {
        Prediction p;
        return p;
    }
};
}
