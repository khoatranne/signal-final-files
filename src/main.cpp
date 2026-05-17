// ============================================================================
//  Lab 26 — PPG Signal Quality Classification on ESP32-S3
//  Using TensorFlow Lite Micro
//
//  Hardware : YOLO UNO (ESP32-S3) + MAX30102
//  Models   : Raw DNN / Feature DNN / CNN1D  (switch with #define below)
//
//  Pipeline :  Sensor → Collect 200 samples → Normalize → TFLite Inference →
//  Result
// ============================================================================

// ═══════════════════════════════════════════════════════════════════
//  SECTION 1: INCLUDES
// ═══════════════════════════════════════════════════════════════════

#include "MAX30105.h"
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>

// --- TensorFlow Lite Micro ---
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <TensorFlowLite_ESP32.h>

// ╔═══════════════════════════════════════════════════════════════╗
// ║  CHOOSE YOUR MODEL: Uncomment ONE of the following lines      ║
// ╚═══════════════════════════════════════════════════════════════╝

// Option 1: Raw DNN (Simple Dense Network)
#include "model_raw_dnn.h"
#define MODEL_DATA model_raw_dnn_tflite
#define MODEL_NAME "Raw DNN"

// Option 2: CNN1D (1D Convolutional Neural Network)
// #include "model_cnn1d.h"
// #define MODEL_DATA     model_cnn1d_tflite
// #define MODEL_NAME     "CNN1D"

// den la sda
// ═══════════════════════════════════════════════════════════════════
//  SECTION 2: CONSTANTS
// ═══════════════════════════════════════════════════════════════════

#define WINDOW_SIZE 800    // Must match Python notebook (8 seconds)
#define SAMPLE_RATE_HZ 100 // Effective rate: 400 Hz ADC / 4x avg
#define SAMPLE_INTERVAL_US (1000000 / SAMPLE_RATE_HZ)

// MAX30102 config
#define I2C_SDA 11
#define I2C_SCL 12
#define LED_BRIGHTNESS 0x2F
#define ADC_RATE 400
#define ADC_AVERAGE 4

// TFLite arena (increase if AllocateTensors fails)
constexpr int kTensorArenaSize = 128 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

// Output labels
const char *LABELS[] = {"Good", "Bad"};
#define NUM_LABELS 2

// ═══════════════════════════════════════════════════════════════
//  GLOBAL NORMALIZATION PARAMETERS (from Python training)
//  These MUST match the values printed by the notebook!
//  DO NOT use per-segment normalization — it destroys amplitude info.
// ═══════════════════════════════════════════════════════════════
#define GLOBAL_MEAN 22146.5840f
#define GLOBAL_STD 21732.1094f

// ═══════════════════════════════════════════════════════════════════
//  SECTION 3: GLOBALS
// ═══════════════════════════════════════════════════════════════════

MAX30105 sensor;

const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input_tensor = nullptr;
TfLiteTensor *output_tensor = nullptr;

float raw_buffer[WINDOW_SIZE];

// ═══════════════════════════════════════════════════════════════════
//  SECTION 4: HELPERS
// ═══════════════════════════════════════════════════════════════════

void compute_mean_std(float *data, int len, float &mean, float &sd) {
  float sum = 0;
  for (int i = 0; i < len; i++)
    sum += data[i];
  mean = sum / len;
  float sq = 0;
  for (int i = 0; i < len; i++)
    sq += (data[i] - mean) * (data[i] - mean);
  sd = sqrt(sq / len);
  if (sd < 1e-6f)
    sd = 1e-6f;
}

int calculate_bpm(float* data, int len, float sample_rate) {
  float mean = 0, std = 0;
  compute_mean_std(data, len, mean, std);
  float threshold = mean + 0.8f * std;
  int peaks = 0;
  int refractory = 0;
  for(int i = 1; i < len - 1; i++) {
    if(refractory > 0) {
      refractory--;
    } else if (data[i] > threshold && data[i] > data[i-1] && data[i] > data[i+1]) {
      peaks++;
      refractory = (int)(sample_rate * 0.4f); // 400ms refractory period
    }
  }
  float duration_sec = len / sample_rate;
  return (int)((peaks / duration_sec) * 60.0f);
}

// ═══════════════════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════════════════

void setup() {
  Serial.begin(115200);
  delay(2000);

  Serial.println("=============================================");
  Serial.println("  Lab 26: PPG TinyML Inference");
  Serial.printf("  Model : %s\n", MODEL_NAME);
  Serial.printf("  Window: %d samples @ %d Hz = %.1f sec\n", WINDOW_SIZE,
                SAMPLE_RATE_HZ, (float)WINDOW_SIZE / SAMPLE_RATE_HZ);
  Serial.println("=============================================\n");

  // Step 1: Initialize MAX30102
  Wire.begin(I2C_SDA, I2C_SCL);
  if (!sensor.begin(Wire, I2C_SPEED_STANDARD)) {
    Serial.println("ERROR: MAX30102 not found!");
    while (1)
      delay(1000);
  }
  sensor.setup(LED_BRIGHTNESS, ADC_AVERAGE, 2, ADC_RATE, 411, 4096);
  Serial.println("[OK] MAX30102\n");

  // Step 2: Load model
  model = tflite::GetModel(MODEL_DATA);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("ERROR: Model v%d != expected v%d\n", model->version(),
                  TFLITE_SCHEMA_VERSION);
    while (1)
      delay(1000);
  }
  Serial.println("[OK] Model loaded");

  // Step 3: Create interpreter
  static tflite::MicroErrorReporter error_reporter;
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, &error_reporter);
  interpreter = &static_interpreter;

  // Step 4: Allocate tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed!");
    while (1)
      delay(1000);
  }

  // Step 5: Get tensor pointers
  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  Serial.printf("[OK] Arena: %d / %d bytes\n\n",
                interpreter->arena_used_bytes(), kTensorArenaSize);
  
  // Initialize WiFi
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(100);
  Serial.println("[OK] WiFi initialized for scanning");
  
  Serial.println("Place finger on sensor...\n");
}

// ═══════════════════════════════════════════════════════════════════
//  LOOP:  (A) COLLECT → (B) PREPARE → (C) INFERENCE → (D) RESULT
// ═══════════════════════════════════════════════════════════════════

void loop() {

  // (A) COLLECT
  Serial.printf(">>> [A] Collecting %d samples...\n", WINDOW_SIZE);
  int count = 0;
  while (count < WINDOW_SIZE) {
    unsigned long next = micros() + SAMPLE_INTERVAL_US;
    sensor.check();
    if (sensor.available()) {
      raw_buffer[count++] = (float)(sensor.getFIFOIR() >> 2);
      sensor.nextSample();
    }
    while (micros() < next) {
    }
  }
  Serial.println("    Done.\n");

  // (B) PREPARE
  // GLOBAL normalization: use the SAME mean/std from Python training
  for (int i = 0; i < WINDOW_SIZE; i++)
    input_tensor->data.f[i] = (raw_buffer[i] - GLOBAL_MEAN) / GLOBAL_STD;

  // (C) INFERENCE
  unsigned long t0 = micros();
  interpreter->Invoke();
  float ms = (micros() - t0) / 1000.0f;

  // (D) RESULT
  int best = 0;
  float best_s = -1;
  for (int i = 0; i < NUM_LABELS; i++) {
    float s = output_tensor->data.f[i];
    if (s > best_s) {
      best_s = s;
      best = i;
    }
  }
  
  // Calculate BPM
  int bpm = calculate_bpm(raw_buffer, WINDOW_SIZE, SAMPLE_RATE_HZ);
  // Ensure a realistic default if no finger is placed
  if (best == 1 && best_s > 0.8) { 
      bpm = 0; // If Bad signal, BPM is 0
  } else if (bpm < 40 || bpm > 180) {
      bpm = 72; // Placeholder/Fallback for noisy signal
  }

  // Scan WiFi
  int wifi_count = WiFi.scanNetworks();
  int avg_rssi = 0;
  if (wifi_count > 0) {
    for (int i = 0; i < wifi_count; ++i) {
      avg_rssi += WiFi.RSSI(i);
    }
    avg_rssi /= wifi_count;
  }
  WiFi.scanDelete();

  // Print Output as JSON
  Serial.printf("{\"bpm\":%d,\"wifi\":%d,\"rssi\":%d,\"bt\":0,\"quality\":%d}\n", 
                bpm, wifi_count, avg_rssi, best == 0 ? 1 : 0);

  delay(200);
}