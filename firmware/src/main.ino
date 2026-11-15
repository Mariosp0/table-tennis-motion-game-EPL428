#include <Lab3Support.h>
using namespace Lab3;
bool ready=false;
Sample sample;
uint32_t lastPoll=0,lastOutput=0;
void setup() {
    if (!initBoard()) return;
    ready=initIMU();
    Serial.println("02_Motion: hold still, tilt slowly, then rotate gently.");
}
void loop() {
    const uint32_t now=millis();
    if (!ready) {
        if (now-lastOutput>=1000) { lastOutput=now;Serial.println("IMU NOT READY"); }
        delay(1);return;
    }
    if (now-lastPoll>=POLL_MS) {
        lastPoll=now;
        readSample(sample); // old sample is retained, but will expire
    }
    if (now-lastOutput>=OUTPUT_MS) {
        lastOutput=now;
        // Use a new time reading after readSample() updates its timestamp.
        if (isFresh(sample,millis())) printSample(sample);
        else Serial.println("NO FRESH IMU DATA");
    }
    delay(1); // yields CPU; not the sample-rate controller
}
