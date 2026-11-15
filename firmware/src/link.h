#pragma once
// Wi-Fi access point and UDP. The board hosts the network (192.168.4.1); the PC
// joins it and sends any packet to port 4210, after which the board knows where
// to send samples and swings.
#include <WiFi.h>
#include <WiFiUdp.h>
#include "config.h"
#include "protocol.h"

namespace TT {
class Link {
public:
    bool begin() {
        uint8_t mac[6];
        WiFi.macAddress(mac);
        snprintf(ssid_, sizeof(ssid_), "%s%02X%02X", AP_PREFIX, mac[4], mac[5]);
        WiFi.mode(WIFI_AP);
        if (!WiFi.softAP(ssid_, AP_PASSWORD)) return false;
        WiFi.setSleep(false);  // power save adds tens of ms of latency
        return udp_.begin(UDP_PORT) == 1;
    }
    const char *ssid() const { return ssid_; }
    bool hasPeer(uint32_t now) const { return peerSet_ && now - lastHeardMs_ < PEER_TIMEOUT_MS; }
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
    WiFiUDP udp_;
    IPAddress peer_;
    uint16_t peerPort_ = 0;
    bool peerSet_ = false;
    uint32_t lastHeardMs_ = 0, sent_ = 0;
    char ssid_[24] = {0};
};
}
