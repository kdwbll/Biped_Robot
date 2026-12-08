#include "phone_ble.h"

#include <Arduino.h>
#include <BLE2902.h>
#include <BLEDevice.h>
#include <BLESecurity.h>
#include <Preferences.h>
#include <atomic>
#include <esp_random.h>

namespace phone_ble {
namespace {

constexpr char kServiceUuid[] = "cc817780-153e-447b-9bc9-f0dee4d48310";
constexpr char kCommandUuid[] = "cc817781-153e-447b-9bc9-f0dee4d48310";
constexpr char kStatusUuid[] = "cc817782-153e-447b-9bc9-f0dee4d48310";
constexpr uint16_t kNoConnection = 0xffff;
uint16_t connection = kNoConnection;  // Accessed only from BLE callbacks.
std::atomic<uint32_t> link{0};
uint32_t pairing_code = 0;
QueueHandle_t commands = nullptr;
BLECharacteristic* status = nullptr;

class LinkCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* server, esp_ble_gatts_cb_param_t* event) override {
    const uint16_t id = event->connect.conn_id;
    if (connection != kNoConnection) {
      server->disconnect(id);
      return;
    }
    connection = id;
    link.fetch_add(1);
  }

  void onDisconnect(BLEServer*, esp_ble_gatts_cb_param_t* event) override {
    if (event->disconnect.conn_id != connection) return;
    connection = kNoConnection;
    link.fetch_add(1);
  }
};

class SecurityCallbacks : public BLESecurityCallbacks {
  bool onConfirmPIN(uint32_t) override { return false; }
  void onPassKeyNotify(uint32_t) override {}  // Read the code locally with ble-pin.
};

class CommandCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic*, esp_ble_gatts_cb_param_t* event) override {
    if (connection == kNoConnection || event->write.conn_id != connection || event->write.len != 2) return;
    const Command command{link.load(), event->write.value[0], event->write.value[1]};
    if (command.opcode == 'X') {
      xQueueReset(commands);
      xQueueSendToFront(commands, &command, 0);
    } else {
      xQueueSend(commands, &command, 0);
    }
  }
};

}  // namespace

void begin() {
  Preferences settings;
  if (!settings.begin("r10-ble", false)) return;
  pairing_code = settings.getUInt("passkey", 0);
  if (pairing_code < 100000 || pairing_code > 999999) {
    pairing_code = 100000 + esp_random() % 900000;
    if (settings.putUInt("passkey", pairing_code) != sizeof(pairing_code)) pairing_code = 0;
  }
  settings.end();
  if (!pairing_code) return;
  commands = xQueueCreate(8, sizeof(Command));
  if (!commands) return;

  BLEDevice::init("Biped R10");
  BLESecurity::setPassKey(true, pairing_code);
  BLESecurity::setCapability(ESP_IO_CAP_OUT);
  BLESecurity::setAuthenticationMode(ESP_LE_AUTH_REQ_SC_MITM_BOND);
  BLESecurity::setInitEncryptionKey();
  BLESecurity::setRespEncryptionKey();
  BLEDevice::setSecurityCallbacks(new SecurityCallbacks());

  auto* server = BLEDevice::createServer();
  server->setCallbacks(new LinkCallbacks());
  server->advertiseOnDisconnect(true);
  auto* service = server->createService(kServiceUuid);
  auto* command = service->createCharacteristic(kCommandUuid, BLECharacteristic::PROPERTY_WRITE);
  command->setAccessPermissions(ESP_GATT_PERM_WRITE_ENC_MITM);
  command->setCallbacks(new CommandCallbacks());
  status = service->createCharacteristic(kStatusUuid, BLECharacteristic::PROPERTY_NOTIFY);
  auto* subscription = new BLE2902();
  subscription->setAccessPermissions(ESP_GATT_PERM_READ | ESP_GATT_PERM_WRITE_ENC_MITM);
  status->addDescriptor(subscription);
  service->start();
  BLEDevice::getAdvertising()->addServiceUUID(kServiceUuid);
  BLEDevice::startAdvertising();
}

void print_pairing_code() {
  if (status) Serial.printf("[BLE] Biped R10 pairing code: %06lu\n", static_cast<unsigned long>(pairing_code));
  else Serial.println("[BLE] unavailable");
}

uint32_t link_id() { return link.load(); }

bool receive(Command& command) {
  return commands && xQueueReceive(commands, &command, 0) == pdTRUE;
}

void notify(const uint8_t (&data)[20]) {
  if (!status || !(link_id() & 1u)) return;
  status->setValue(data, sizeof(data));
  status->notify();
}

}  // namespace phone_ble
