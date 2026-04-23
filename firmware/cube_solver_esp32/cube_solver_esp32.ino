#include <WiFi.h>
#include <WebSocketsServer.h>
#include <ArduinoJson.h>
#include <queue>

// --- WIFI CONFIGURATION ---
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

WebSocketsServer webSocket = WebSocketsServer(81);

// --- HARDWARE PIN MAPPING ---
struct Motor {
  int stepPin;
  int dirPin;
};

// Based on the architecture document
Motor motors[6] = {
  {13, 12}, // U (Motor 0)
  {14, 27}, // R (Motor 1)
  {26, 25}, // F (Motor 2)
  {33, 32}, // D (Motor 3)
  {15, 2},  // L (Motor 4)
  {4, 5}    // B (Motor 5)
};

const int ENABLE_PIN = 23;
const int stepsPer90 = 400; // 1/8 microstepping

// --- MOTION CONTROL SETTINGS ---
const int MIN_DELAY = 300;  // Microseconds (Max Speed)
const int MAX_DELAY = 1000; // Microseconds (Min Speed / Start)
const int RAMP_STEPS = 80;  // Steps to accelerate/decelerate

// --- STATE MACHINE ---
enum SystemState { IDLE, SOLVING };
SystemState currentState = IDLE;
std::queue<String> moveQueue;
int totalMoves = 0;
int currentMoveIdx = 0;

// Mapping character to motor index
int getMotorIdx(char face) {
  switch(face) {
    case 'U': return 0;
    case 'R': return 1;
    case 'F': return 2;
    case 'D': return 3;
    case 'L': return 4;
    case 'B': return 5;
    default: return -1;
  }
}

/**
 * Executes a single motor movement with acceleration and deceleration.
 */
void stepMotor(int motorIdx, int steps, bool isCCW) {
  if (motorIdx == -1) return;
  
  digitalWrite(motors[motorIdx].dirPin, isCCW ? LOW : HIGH);
  
  for (int i = 0; i < steps; i++) {
    int delayMicros = MIN_DELAY;
    
    // Acceleration
    if (i < RAMP_STEPS) {
      delayMicros = map(i, 0, RAMP_STEPS, MAX_DELAY, MIN_DELAY);
    } 
    // Deceleration
    else if (i > (steps - RAMP_STEPS)) {
      delayMicros = map(i, steps - RAMP_STEPS, steps, MIN_DELAY, MAX_DELAY);
    }
    
    digitalWrite(motors[motorIdx].stepPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(motors[motorIdx].stepPin, LOW);
    delayMicroseconds(delayMicros);
  }
}

/**
 * Parses the move string and executes the corresponding motor sequence.
 * Supports standard notation (R, R2, R') and legacy (R_CCW).
 */
void processMove(String move) {
  char face = move[0];
  int motorIdx = getMotorIdx(face);
  if (motorIdx == -1) return;

  int multiplier = 1;
  bool isCCW = false;

  if (move.endsWith("2")) {
    multiplier = 2;
  } else if (move.endsWith("'") || move.endsWith("_CCW")) {
    isCCW = true;
  }

  stepMotor(motorIdx, stepsPer90 * multiplier, isCCW);
  delay(50); // Small settle time between moves (reduced from 100ms)
}

void webSocketEvent(uint8_t num, WStype_t type, uint8_t * payload, size_t length) {
  if (type == WStype_TEXT) {
    StaticJsonDocument<2048> doc;
    DeserializationError error = deserializeJson(doc, payload);
    if (error) return;
    
    String msgType = doc["type"];
    if (msgType == "SOLVE") {
      JsonArray moves = doc["moves"];
      
      // Clear existing queue
      while(!moveQueue.empty()) moveQueue.pop();
      
      for (String m : moves) {
        moveQueue.push(m);
      }
      
      totalMoves = moveQueue.size();
      currentMoveIdx = 0;
      currentState = SOLVING;
      
      digitalWrite(ENABLE_PIN, LOW); // Energize motors
      Serial.println("Starting solve sequence...");
    } else if (msgType == "ABORT") {
      while(!moveQueue.empty()) moveQueue.pop();
      currentState = IDLE;
      digitalWrite(ENABLE_PIN, HIGH);
      webSocket.broadcastTXT("{\"type\":\"ABORTED\"}");
    }
  }
}

void setup() {
  Serial.begin(115200);
  
  pinMode(ENABLE_PIN, OUTPUT);
  digitalWrite(ENABLE_PIN, HIGH); // Disable motors initially
  
  for (int i = 0; i < 6; i++) {
    pinMode(motors[i].stepPin, OUTPUT);
    pinMode(motors[i].dirPin, OUTPUT);
  }
  
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  
  Serial.println("\nWiFi connected");
  webSocket.begin();
  webSocket.onEvent(webSocketEvent);
}

void loop() {
  webSocket.loop();
  
  if (currentState == SOLVING) {
    if (!moveQueue.empty()) {
      String move = moveQueue.front();
      moveQueue.pop();
      currentMoveIdx++;
      
      processMove(move);
      
      // Send progress
      String progress = "{\"type\":\"PROGRESS\",\"current\":" + String(currentMoveIdx) + ",\"total\":" + String(totalMoves) + "}";
      webSocket.broadcastTXT(progress);
    } else {
      // Done!
      webSocket.broadcastTXT("{\"type\":\"COMPLETE\"}");
      delay(500);
      digitalWrite(ENABLE_PIN, HIGH); // De-energize
      currentState = IDLE;
      Serial.println("Solve complete.");
    }
  }
}
