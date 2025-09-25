#include <WiFi.h>
#include <WebServer.h>
#include "DHTesp.h"
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ------------------- WiFi -------------------
const char* SSID = "Wokwi-GUEST";
const char* password = "";

// ------------------- Flask API -------------------
const char* apiUrl = "http://192.168.0.243:5000/predict"; // <-- тут твій сервер

// ------------------- DHT22, Gas -------------------
DHTesp dhtSensor;
const int DHT_PIN = 15;
const int GAS_PIN = 34;
WebServer server(80);

// ------------------- OLED -------------------
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
TwoWire I2COLED = TwoWire(1);
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &I2COLED);

// ------------------- Дані -------------------
String dataValue = "Loading...";
String recommendation = "No recommendation yet";

// ------------------- HTML -------------------
void sendHtml() {
  String html = "<html><body>";
  html += "<h2>SafeCap Monitor</h2>";
  html += "<pre>" + dataValue + "</pre>";
  html += "<h3>Prediction: " + recommendation + "</h3>";
  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleRoot() { sendHtml(); }

// ------------------- API запит -------------------
void request_api(float temp, float hum, float gas) {
  if (WiFi.status() != WL_CONNECTED) {
    recommendation = "No WiFi";
    return;
  }

  HTTPClient http;
  http.begin(apiUrl);
  http.addHeader("Content-Type", "application/json");

  // Формуємо JSON
  DynamicJsonDocument jsonDoc(256);
  jsonDoc["temp"] = temp;
  jsonDoc["hum"] = hum;
  jsonDoc["gas"] = gas;

  String body;
  serializeJson(jsonDoc, body);

  int httpCode = http.POST(body);
  if (httpCode == 200) {
    String response = http.getString();
    DynamicJsonDocument resDoc(1024);
    deserializeJson(resDoc, response);

    String cls = resDoc["class"].as<String>();
    recommendation = cls;
    Serial.println("Prediction: " + cls);
  } else {
    recommendation = "API error " + String(httpCode);
    Serial.println(recommendation);
  }
  http.end();
}

// ------------------- Gas Sensor -------------------
const float VCC = 3.3;
const float RL = 10000.0; // 10kΩ

float getGasPPM() {
  int adc = analogRead(GAS_PIN);
  float voltage = adc * (VCC / 4095.0);
  if (voltage <= 0.1) voltage = 0.1;
  float Rs = (VCC - voltage) * RL / voltage;
  float R0 = 8500.0;
  float ratio = Rs / R0;
  float a = -2.3, b = 0.72;
  float ppm_log = a * log10(ratio) + b;
  float ppm = pow(10, ppm_log);
  return (ppm < 0) ? 0 : ppm;
}

// ------------------- SETUP -------------------
void setup() {
  Serial.begin(115200);

  dhtSensor.setup(DHT_PIN, DHTesp::DHT22);

  // OLED
  I2COLED.begin(14, 12);
  if(!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) Serial.println("SSD1306 fail");
  display.clearDisplay();

  // WiFi
  WiFi.begin(SSID, password);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println("\nConnected, IP: " + WiFi.localIP().toString());

  // WebServer
  server.on("/", handleRoot);
  server.begin();
}

// ------------------- LOOP -------------------
void loop() {
  server.handleClient();

  TempAndHumidity th = dhtSensor.getTempAndHumidity();
  float temp = th.temperature;
  float hum = th.humidity;
  float gasPPM = getGasPPM();

  // API запит
  request_api(temp, hum, gasPPM);

  // Формуємо дані
  dataValue = "Temp: " + String(temp,1) + " C\n" +
              "Humidity: " + String(hum,1) + " %\n" +
              "Gas: " + String(gasPPM,1) + " ppm\n";

  // OLED
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(WHITE);
  display.setCursor(0,0);
  display.println("SafeCap Monitor");
  display.println(dataValue);
  display.println("Pred: " + recommendation);
  display.display();

  delay(5000); // опитування кожні 5 сек
}
