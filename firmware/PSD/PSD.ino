
#include <Wire.h>

// ========================================
// KONFIGURASI HARDWARE
// ========================================

#define SDA_PIN 21
#define SCL_PIN 22

#define MPU_ADDR 0x68

// Register MPU6050
#define REG_PWR_MGMT_1  0x6B
#define REG_SMPLRT_DIV  0x19
#define REG_CONFIG      0x1A
#define REG_ACCEL_CONFIG 0x1C
#define REG_ACCEL_XOUT_H 0x3B
#define REG_WHO_AM_I    0x75

// ========================================
// KONFIGURASI AKUISISI
// ========================================

#define SAMPLING_RATE 500
#define SAMPLE_INTERVAL_US (1000000UL / SAMPLING_RATE)

#define ACCEL_SENSITIVITY 16384.0

uint32_t nextSampleUs = 0;

// ========================================
// MENULIS REGISTER
// ========================================

void writeRegister(uint8_t reg, uint8_t value) {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);

  if (Wire.endTransmission() != 0) {
    Serial.println("ERROR_REGISTER_WRITE");
  }
}

// ========================================
// MEMBACA REGISTER
// ========================================

uint8_t readRegister(uint8_t reg) {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);

  if (Wire.endTransmission(false) != 0) {
    return 0xFF;
  }

  if (Wire.requestFrom(MPU_ADDR, (uint8_t)1) != 1) {
    return 0xFF;
  }

  return Wire.read();
}

// ========================================
// INISIALISASI MPU6050
// ========================================

bool initializeMPU() {

  uint8_t whoAmI = readRegister(REG_WHO_AM_I);

  if (whoAmI != 0x68 && whoAmI != 0x69) {
    return false;
  }

  // Wake up MPU6050
  writeRegister(REG_PWR_MGMT_1, 0x00);
  delay(100);

  // DLPF_CFG = 2
  // Accelerometer bandwidth sekitar 94 Hz
  writeRegister(REG_CONFIG, 0x02);

  // Sample Rate Divider = 1
  // Gyroscope output rate = 1000 / (1+1)
  writeRegister(REG_SMPLRT_DIV, 0x01);

  // Accelerometer range = ±2g
  writeRegister(REG_ACCEL_CONFIG, 0x00);

  delay(100);

  return true;
}

// ========================================
// MEMBACA DATA 3 SUMBU
// ========================================

bool readAccelerometer(
  int16_t &ax,
  int16_t &ay,
  int16_t &az
) {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(REG_ACCEL_XOUT_H);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(MPU_ADDR, (uint8_t)6) != 6) {
    return false;
  }

  uint8_t data[6];

  for (int i = 0; i < 6; i++) {
    data[i] = Wire.read();
  }

  ax = (int16_t)((data[0] << 8) | data[1]);
  ay = (int16_t)((data[2] << 8) | data[3]);
  az = (int16_t)((data[4] << 8) | data[5]);

  return true;
}

// ========================================
// SETUP
// ========================================

void setup() {

  Serial.begin(460800);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  delay(500);

  if (!initializeMPU()) {

    Serial.println("ERROR_MPU_NOT_FOUND");

    while (true) {
      delay(1000);
    }
  }

  Serial.println("MPU6050_READY");
  Serial.println("timestamp_us,ax_raw,ay_raw,az_raw");

  nextSampleUs = micros() + SAMPLE_INTERVAL_US;
}

// ========================================
// LOOP
// ========================================

void loop() {

  // Menunggu jadwal sampling berikutnya
  while ((int32_t)(micros() - nextSampleUs) < 0) {
    // Tunggu tanpa delay()
  }

  // Timestamp pembacaan aktual
  uint32_t timestampUs = micros();

  int16_t ax, ay, az;

  if (readAccelerometer(ax, ay, az)) {

    // Output CSV
    Serial.print(timestampUs);
    Serial.print(",");

    Serial.print(ax);
    Serial.print(",");

    Serial.print(ay);
    Serial.print(",");

    Serial.println(az);
  }

  // Jadwal sampling berikutnya
  nextSampleUs += SAMPLE_INTERVAL_US;

  // Jika terlambat, lewati slot yang sudah terlewat
  while ((int32_t)(micros() - nextSampleUs) >= 0) {
    nextSampleUs += SAMPLE_INTERVAL_US;
  }
}
