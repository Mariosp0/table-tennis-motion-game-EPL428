#pragma once
// 200 Hz sampling in its own FreeRTOS task, so OLED refreshes and Wi-Fi work in
// loop() never delay a sample. The IMU is on SPI and the OLED on I2C, so the two
// never share a bus.
#include <Lab3Support.h>
#include "config.h"

namespace TT {
struct TimedSample {
    uint32_t index;        // sample number since boot, one per 5 ms tick
    Lab3::Sample s;
};

class Sampler {
public:
    bool begin() {
        queue_ = xQueueCreate(SAMPLE_QUEUE_LEN, sizeof(TimedSample));
        if (!queue_) return false;
        // Priority above loop() (1) on the same core; Wi-Fi lives on core 0.
        return xTaskCreatePinnedToCore(taskEntry, "sampler", 4096, this, 5, nullptr, 1) == pdPASS;
    }
    bool next(TimedSample &out) { return xQueueReceive(queue_, &out, 0) == pdTRUE; }
    uint32_t sampleIndex() const { return index_; }
    uint32_t readFailures() const { return failures_; }
    uint32_t queueDrops() const { return drops_; }

private:
    static void taskEntry(void *self) { static_cast<Sampler *>(self)->run(); }
    void run() {
        TickType_t last = xTaskGetTickCount();
        TimedSample item;
        Lab3::Sample held;
        for (;;) {
            vTaskDelayUntil(&last, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
            bool ok = Lab3::readSample(item.s);
            if (!ok) { delayMicroseconds(400); ok = Lab3::readSample(item.s); }
            if (ok) held = item.s;
            else { ++failures_; item.s = held; item.s.timeMs = millis(); }
            item.index = index_++;
            if (xQueueSend(queue_, &item, 0) != pdTRUE) ++drops_;
        }
    }
    QueueHandle_t queue_ = nullptr;
    volatile uint32_t index_ = 0, failures_ = 0, drops_ = 0;
};
}
