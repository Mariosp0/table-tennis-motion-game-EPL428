#pragma once
// The board's link to the PC. Three builds, same interface:
//
//   default        (env t-beams3-supreme)       Wi-Fi and Bluetooth LE at once
//   -DTT_LINK_WIFI (env t-beams3-supreme-wifi)  Wi-Fi only, see link_wifi.h
//   -DTT_LINK_BLE  (env t-beams3-supreme-ble)   Bluetooth LE only, see link_ble.h
//
// With both, the PC picks: whichever link it talks on, the board answers on.
// If both have a PC, the one heard from most recently wins.
#if defined(TT_LINK_BLE) && defined(TT_LINK_WIFI)
#error "Define at most one of TT_LINK_BLE and TT_LINK_WIFI"
#endif

#if defined(TT_LINK_BLE)
#include "link_ble.h"
namespace TT { using Link = BleLink; }

#elif defined(TT_LINK_WIFI)
#include "link_wifi.h"
namespace TT { using Link = WifiLink; }

#else
#include "link_wifi.h"
#include "link_ble.h"
#define TT_LINK_DUAL 1

namespace TT {
class Link {
public:
    bool begin() {
        // Wi-Fi power save must stay on while Bluetooth runs (coexistence). It
        // only delays PC -> board messages; board -> PC sends go out at once.
        if (!wifi_.begin(false)) return false;
        return ble_.begin();
    }
    bool station() const { return wifi_.station(); }
    // Before a PC connects: both. After: the one in use.
    const char *kind() const { return useBle() ? "BLE" : wifiActive_ ? "Wi-Fi" : "Wi-Fi+BLE"; }
    size_t maxPayload() const { return useBle() ? ble_.maxPayload() : wifi_.maxPayload(); }
    const char *networkName() const { return wifi_.networkName(); }   // BLE name is the same
    String ipText() const { return wifi_.ipText(); }
    bool wifiUp() const { return wifi_.wifiUp(); }
    bool bleConnected() const { return ble_.hasPeer(0); }
    bool hasPeer(uint32_t now) const { return ble_.hasPeer(now) || wifi_.hasPeer(now); }
    uint32_t sent() const { return wifi_.sent() + ble_.sent(); }

    int poll(uint8_t *buf, int cap, uint32_t now) {
        int n = ble_.poll(buf, cap, now);
        if (n > 0) { lastBleMs_ = now; return n; }
        n = wifi_.poll(buf, cap, now);
        return n;
    }
    bool send(const void *data, size_t len, uint32_t now) {
        wifiActive_ = wifi_.hasPeer(now);
        if (useBle()) return ble_.send(data, len, now);
        return wifi_.send(data, len, now);
    }

private:
    // BLE when it is connected, unless a Wi-Fi PC spoke more recently.
    bool useBle() const {
        if (!ble_.hasPeer(0)) return false;
        return !wifiActive_ || (int32_t)(lastBleMs_ - wifi_.lastHeard()) >= 0;
    }

    WifiLink wifi_;
    BleLink ble_;
    uint32_t lastBleMs_ = 0;
    bool wifiActive_ = false;
};
}
#endif
