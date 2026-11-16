#pragma once
// Bluetooth Low Energy link, used alone (-DTT_LINK_BLE) or next to Wi-Fi (link.h).
//
// The board advertises as TTPaddle-XXXX with the Nordic UART service layout:
//   TX 6E400003 (notify)          board -> PC, one UDP-style message per notification
//   RX 6E400002 (write / no-rsp)  PC -> board, one message per write
// Messages are byte-for-byte the same as over UDP (protocol.h), so the PC only
// swaps the transport. One PC at a time; advertising restarts after a disconnect.
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include "config.h"
#include "protocol.h"

namespace TT {
constexpr const char *BLE_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E";
constexpr const char *BLE_RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E";
constexpr const char *BLE_TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E";
constexpr uint16_t BLE_MTU = 247;

class BleLink : public BLEServerCallbacks, public BLECharacteristicCallbacks {
public:
    bool begin() {
        uint8_t mac[6];
        esp_read_mac(mac, ESP_MAC_WIFI_STA);   // same TTPaddle-XXXX name as the Wi-Fi network
        snprintf(name_, sizeof(name_), "%s%02X%02X", AP_PREFIX, mac[4], mac[5]);
        rxQueue_ = xQueueCreate(16, sizeof(RxItem));
        if (!rxQueue_) return false;

        BLEDevice::init(name_);
        BLEDevice::setMTU(BLE_MTU);
        server_ = BLEDevice::createServer();
        server_->setCallbacks(this);
        BLEService *svc = server_->createService(BLE_SERVICE_UUID);
        tx_ = svc->createCharacteristic(BLE_TX_UUID, BLECharacteristic::PROPERTY_NOTIFY);
        tx_->addDescriptor(new BLE2902());
        BLECharacteristic *rx = svc->createCharacteristic(
            BLE_RX_UUID, BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR);
        rx->setCallbacks(this);
        svc->start();

        BLEAdvertising *adv = BLEDevice::getAdvertising();
        adv->addServiceUUID(BLE_SERVICE_UUID);
        adv->setScanResponse(true);   // name goes in the scan response
        BLEDevice::startAdvertising();
        return true;
    }
    bool station() const { return false; }
    const char *kind() const { return "BLE"; }
    const char *networkName() const { return name_; }
    String ipText() const { return connected_ ? String("MTU ") + mtu_ : String("advertising"); }
    bool wifiUp() const { return true; }
    bool hasPeer(uint32_t) const { return connected_; }
    uint32_t sent() const { return sent_; }
    // Largest message one notification can carry.
    size_t maxPayload() const { return mtu_ > 3 ? mtu_ - 3 : 20; }

    int poll(uint8_t *buf, int cap, uint32_t) {
        RxItem it;
        if (xQueueReceive(rxQueue_, &it, 0) != pdTRUE) return 0;
        const int n = it.len < cap ? it.len : cap;
        memcpy(buf, it.data, n);
        return n;
    }
    bool send(const void *data, size_t len, uint32_t) {
        if (!connected_ || len > maxPayload()) return false;
        tx_->setValue(static_cast<uint8_t *>(const_cast<void *>(data)), len);
        tx_->notify();
        ++sent_;
        return true;
    }

    // ---- BLE callbacks (run in the Bluetooth task) --------------------------
    void onConnect(BLEServer *s, esp_ble_gatts_cb_param_t *param) override {
        connId_ = param->connect.conn_id;
        mtu_ = 23;
        connected_ = true;
        // Ask for a 7.5-15 ms connection interval; the PC may choose otherwise.
        s->updateConnParams(param->connect.remote_bda, 6, 12, 0, 400);
    }
    void onDisconnect(BLEServer *) override {
        connected_ = false;
        mtu_ = 23;
        BLEDevice::startAdvertising();
    }
    void onMtuChanged(BLEServer *, esp_ble_gatts_cb_param_t *param) override {
        mtu_ = param->mtu.mtu;
    }
    void onWrite(BLECharacteristic *c) override {
        std::string v = c->getValue();
        RxItem it;
        it.len = v.size() < sizeof(it.data) ? v.size() : sizeof(it.data);
        memcpy(it.data, v.data(), it.len);
        xQueueSend(rxQueue_, &it, 0);   // drop if full; the PC repeats its hello
    }

private:
    struct RxItem { uint8_t len; uint8_t data[31]; };
    BLEServer *server_ = nullptr;
    BLECharacteristic *tx_ = nullptr;
    QueueHandle_t rxQueue_ = nullptr;
    volatile bool connected_ = false;
    volatile uint16_t mtu_ = 23;
    uint16_t connId_ = 0;
    uint32_t sent_ = 0;
    char name_[24] = {0};
};
}
