#pragma once
// Wi-Fi and UDP.
//
// 1. If secrets.h names a Wi-Fi network (home router, phone hotspot), the board
//    joins it as a station. The PC finds the board by broadcasting a hello.
// 2. Otherwise, or if that network is not found within STA_TIMEOUT_MS, the board
//    hosts its own network TTPaddle-XXXX at 192.168.4.1.
//
// Either way the board listens on UDP 4210 and sends to whoever spoke last.
#include <WiFi.h>
#include <WiFiUdp.h>
#include "config.h"
#include "protocol.h"

#if __has_include("secrets.h")
#include "secrets.h"   // defines WIFI_SSID and WIFI_PASSWORD; git-ignored
#endif
#ifndef WIFI_SSID
#define WIFI_SSID ""
#define WIFI_PASSWORD ""
#endif

namespace TT {
constexpr uint32_t STA_TIMEOUT_MS = 10000;

class WifiLink {
public:
    // noSleep: turn modem power save off (lower PC -> board latency). Not allowed
    // while Bluetooth is also running, so the dual link passes false.
    bool begin(bool noSleep = true) {
        uint8_t mac[6];
        WiFi.macAddress(mac);
        snprintf(apName_, sizeof(apName_), "%s%02X%02X", AP_PREFIX, mac[4], mac[5]);

        if (WIFI_SSID[0] != '\0' && joinNetwork()) {
            station_ = true;
        } else {
            WiFi.disconnect(true);
            WiFi.mode(WIFI_AP);
            if (!WiFi.softAP(apName_, AP_PASSWORD)) return false;
            station_ = false;
        }
        WiFi.setSleep(!noSleep);  // power save adds tens of ms of latency
        return udp_.begin(UDP_PORT) == 1;
    }
    bool station() const { return station_; }
    const char *kind() const { return "Wi-Fi"; }
    size_t maxPayload() const { return 1400; }
    // Network the board is on, for the OLED and serial log.
    const char *networkName() const { return station_ ? WIFI_SSID : apName_; }
    String ipText() const { return station_ ? WiFi.localIP().toString() : WiFi.softAPIP().toString(); }
    bool wifiUp() const { return station_ ? WiFi.status() == WL_CONNECTED : true; }
    bool hasPeer(uint32_t now) const { return peerSet_ && now - lastHeardMs_ < PEER_TIMEOUT_MS; }
    uint32_t lastHeard() const { return lastHeardMs_; }
    uint32_t sent() const { return sent_; }

    // Returns the size of a received packet copied into buf, or 0.
    int poll(uint8_t *buf, int cap, uint32_t now) {
        const int size = udp_.parsePacket();
        if (size <= 0) return 0;
        peer_ = udp_.remoteIP();
        peerPort_ = udp_.remotePort();
        peerSet_ = true;
        lastHeardMs_ = now;
        return udp_.read(buf, cap);
    }
    bool send(const void *data, size_t len, uint32_t now) {
        if (!hasPeer(now)) return false;
        udp_.beginPacket(peer_, peerPort_);
        udp_.write(static_cast<const uint8_t *>(data), len);
        const bool ok = udp_.endPacket() == 1;
        if (ok) ++sent_;
        return ok;
    }

private:
    bool joinNetwork() {
        WiFi.mode(WIFI_STA);
        WiFi.setAutoReconnect(true);
        WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        const uint32_t start = millis();
        while (WiFi.status() != WL_CONNECTED && millis() - start < STA_TIMEOUT_MS) delay(100);
        return WiFi.status() == WL_CONNECTED;
    }

    WiFiUDP udp_;
    IPAddress peer_;
    uint16_t peerPort_ = 0;
    bool peerSet_ = false, station_ = false;
    uint32_t lastHeardMs_ = 0, sent_ = 0;
    char apName_[24] = {0};
};
}
