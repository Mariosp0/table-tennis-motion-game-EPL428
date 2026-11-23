#pragma once
// Stroke model on the board: the 8-bit 1D CNN from training/export_tflite.py
// (model_data.h), run with TensorFlow Lite Micro (lib/TensorFlowLite_ESP32, a
// pinned local copy of the library, version 1.0.0).
//
// predict() quantizes the 50 x 6 window with the model's own input scale and
// zero point, runs the network and returns the class, its confidence, all six
// probabilities and the inference time.
#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "config.h"
#include "fast_conv.h"
#include "swing_detector.h"

#if __has_include("model_data.h")
#include "model_data.h"
#define TT_HAVE_MODEL 1
#endif

namespace TT {
struct Prediction {
    int cls = 255;            // 255 = no model loaded
    float confidence = 0;
    float probs[NUM_CLASSES] = {0};
    uint32_t inferenceUs = 0;
};

// Times every operator of the last inference (USB command "T" prints it).
class OpTimer : public tflite::MicroProfiler {
public:
    static constexpr int MAX_OPS = 32;
    uint32_t BeginEvent(const char *tag) override {
        if (n_ < MAX_OPS) {
            tag_[n_] = tag;
            t0_[n_] = micros();
        }
        return n_++;
    }
    void EndEvent(uint32_t h) override {
        if (h < (uint32_t)MAX_OPS) dt_[h] = micros() - t0_[h];
    }
    void reset() { n_ = 0; }
    void print() const {
        for (int i = 0; i < n_ && i < MAX_OPS; ++i) Serial.printf("op %2d %-16s %6lu us\n", i, tag_[i], (unsigned long)dt_[i]);
    }

private:
    const char *tag_[MAX_OPS] = {};
    uint32_t t0_[MAX_OPS] = {}, dt_[MAX_OPS] = {};
    int n_ = 0;
};

class Classifier {
public:
    static constexpr size_t ARENA_BYTES = 24 * 1024;

    bool begin() {
#ifdef TT_HAVE_MODEL
        model_ = tflite::GetModel(MODEL_DATA);
        if (model_->version() != TFLITE_SCHEMA_VERSION) {
            Serial.printf("model schema %lu, library %d\n", (unsigned long)model_->version(), TFLITE_SCHEMA_VERSION);
            return false;
        }
        // Exactly the operations the converted model uses.
        static tflite::MicroMutableOpResolver<7> resolver;
        resolver.AddExpandDims();
        resolver.AddConv2D(RegisterFastConv1D());     // fast 1D path, bit-exact (fast_conv.h)
        resolver.AddReshape();
        resolver.AddMaxPool2D();
        resolver.AddMean();
        resolver.AddFullyConnected();
        resolver.AddSoftmax();
        static tflite::MicroErrorReporter reporter;
        alignas(16) static uint8_t arena[ARENA_BYTES];
        static tflite::MicroInterpreter interpreter(model_, resolver, arena, ARENA_BYTES, &reporter, nullptr,
                                                    &timer_);
        interp_ = &interpreter;
        if (interp_->AllocateTensors() != kTfLiteOk) {
            Serial.println("model: AllocateTensors failed (arena too small?)");
            return false;
        }
        in_ = interp_->input(0);
        out_ = interp_->output(0);
        loaded_ = in_->type == kTfLiteInt8 && out_->type == kTfLiteInt8 &&
                  in_->bytes == (size_t)WINDOW_LEN * CHANNELS && out_->bytes == (size_t)NUM_CLASSES;
        if (!loaded_) Serial.println("model: unexpected input/output shape or type");
        return loaded_;
#else
        return false;
#endif
    }

    bool loaded() const { return loaded_; }
    size_t arenaUsed() const { return interp_ ? interp_->arena_used_bytes() : 0; }
    size_t modelBytes() const {
#ifdef TT_HAVE_MODEL
        return MODEL_LEN;
#else
        return 0;
#endif
    }

    Prediction predict(const SwingWindow &w) {
        Prediction p;
        if (!loaded_) return p;
        const uint32_t t0 = micros();
        const float s_in = in_->params.scale;
        const int z_in = in_->params.zero_point;
        int8_t *x = in_->data.int8;
        for (int k = 0; k < WINDOW_LEN; ++k) {
            for (int c = 0; c < CHANNELS; ++c) {
                long q = lroundf(w.x[k][c] / s_in) + z_in;
                x[k * CHANNELS + c] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
            }
        }
        timer_.reset();
        if (interp_->Invoke() != kTfLiteOk) return p;
        const float s_out = out_->params.scale;
        const int z_out = out_->params.zero_point;
        int best = 0;
        for (int i = 0; i < NUM_CLASSES; ++i) {
            p.probs[i] = (out_->data.int8[i] - z_out) * s_out;
            if (p.probs[i] > p.probs[best]) best = i;
        }
        p.cls = best;
        p.confidence = p.probs[best];
        p.inferenceUs = micros() - t0;
        return p;
    }

    void printProfile() const { timer_.print(); }

private:
    OpTimer timer_;
    const tflite::Model *model_ = nullptr;
    tflite::MicroInterpreter *interp_ = nullptr;
    TfLiteTensor *in_ = nullptr;
    TfLiteTensor *out_ = nullptr;
    bool loaded_ = false;
};
}
