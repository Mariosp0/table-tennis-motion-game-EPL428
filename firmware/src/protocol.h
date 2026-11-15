#pragma once
// UDP message layouts, little-endian, packed. Mirrored in common/protocol.py.
#include <stdint.h>

namespace TT {
// Fixed-point raw units, the sensor's own resolution at 16 g / 1024 dps.
constexpr float ACC_LSB_PER_G = 2048.0f;
constexpr float GYRO_LSB_PER_DPS = 32.0f;

#pragma pack(push, 1)
// Board -> PC ---------------------------------------------------------------
struct RawSample {          // 16 bytes
    uint32_t tMs;
    int16_t ax, ay, az, gx, gy, gz;
};
struct RawPacket {          // 'R', 8 + 16 * n bytes
    char type;              // 'R'
    uint8_t count;          // samples in this packet
    uint16_t reserved;
    uint32_t firstIndex;    // sample index of samples[0]; gaps = lost samples
    RawSample samples[10];
};
struct SwingPacket {        // 'S', 16 bytes (plan: under 32)
    char type;              // 'S'
    uint32_t seq;           // swing number since boot
    uint16_t ageMs;         // time from onset to send; PC places onset on its clock
    uint8_t cls;            // 0..5, 255 = no model loaded
    uint8_t confidence;     // 0..255 -> 0..1
    uint8_t power;          // 0..255 -> 0..1, peak rotation / 1024
    uint8_t probs[6];       // per-class 0..255
};
struct StatusPacket {       // 'B', once per second
    char type;              // 'B'
    uint8_t mode;
    int8_t battery;         // percent, -1 = no cell
    uint8_t reserved;
    uint32_t sampleIndex;   // samples taken since boot
    uint32_t readFailures;  // sensor reads that failed (value held)
    uint32_t queueDrops;    // samples the main loop could not keep up with
    uint32_t swings;        // swings detected since boot
};

// PC -> board ---------------------------------------------------------------
struct HelloPacket {        // 'H': PC announces itself; optional mode request
    char type;
    uint8_t mode;           // 255 = keep current mode
};
struct LabelPacket {        // 'L': recording prompt shown on the OLED
    char type;
    uint8_t person;         // session number -> "S1"
    uint8_t cls;            // class being recorded
    uint8_t set;            // set number, resets the swing counter when changed
};
struct ScorePacket {        // 'C': score for the Play screen
    char type;
    uint8_t you, opp;
    uint8_t flags;          // bit0 = game over
};
struct TestPacket {         // 'T': live test prompt
    char type;
    uint8_t expected;       // class the player must perform
    uint16_t correct, total;
};
#pragma pack(pop)

static_assert(sizeof(RawSample) == 16, "RawSample layout");
static_assert(sizeof(SwingPacket) == 16, "SwingPacket layout");
static_assert(sizeof(StatusPacket) == 20, "StatusPacket layout");
}
