
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <ESP32Servo.h>

#define SERVO_PIN 10

Servo myServo;
BLECharacteristic *rxCharacteristic;

// Nordic UART Service UUID
#define SERVICE_UUID \
"6E400001-B5A3-F393-E0A9-E50E24DCCA9E"

#define RX_UUID \
"6E400002-B5A3-F393-E0A9-E50E24DCCA9E"

#define TX_UUID \
"6E400003-B5A3-F393-E0A9-E50E24DCCA9E"


class MyCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *pCharacteristic) override {

    String value = pCharacteristic->getValue();
    value.trim();

    if (value.length() == 0) return;

    // Chi chap nhan ky tu so
    for (int i = 0; i < value.length(); i++) {
      if (!isDigit(value[i])) {
        Serial.println("Du lieu khong hop le!");
        return;
      }
    }

    int angle = value.toInt();

    if (angle >= 0 && angle <= 180) {
      myServo.write(angle);

      Serial.print("Goc servo: ");
      Serial.println(angle);
    } else {
      Serial.println("Goc phai tu 0 den 180!");
    }
  }
};


void setup() {
  Serial.begin(115200);

  // Khoi tao servo
  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, 600, 2300);
  myServo.write(90);

  // Khoi tao Bluetooth BLE
  BLEDevice::init("ESP32_SERVO");

  BLEServer *server = BLEDevice::createServer();

  BLEService *service =
    server->createService(SERVICE_UUID);

  // Kenh nhan lenh tu dien thoai
  rxCharacteristic = service->createCharacteristic(
    RX_UUID,
    BLECharacteristic::PROPERTY_WRITE |
    BLECharacteristic::PROPERTY_WRITE_NR
  );

  rxCharacteristic->setCallbacks(new MyCallbacks());

  service->start();

  // Quang ba Bluetooth
  BLEAdvertising *advertising =
    BLEDevice::getAdvertising();

  advertising->addServiceUUID(SERVICE_UUID);
  advertising->start();

  Serial.println("Bluetooth ESP32_SERVO da san sang!");
}

void loop() {
  delay(20);
}
