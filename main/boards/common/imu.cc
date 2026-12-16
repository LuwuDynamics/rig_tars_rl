#include "imu.h"
#include "config.h"
#include "board_config.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include <cstdio>
#include <cmath>

#define TAG "QMI8658C"

// 与 QMI8658A Rev A 规格书一致的寄存器与器件地址
#define QMI8658C_I2C_ADDRESS_ALT 0x6A
#define QMI8658C_I2C_ADDRESS     0x6B
#define QMI8658C_REG_WHO_AM_I    0x00
#define QMI8658C_REG_CTRL1       0x02
#define QMI8658C_REG_CTRL2       0x03
#define QMI8658C_REG_CTRL3       0x04
#define QMI8658C_REG_CTRL5       0x06
#define QMI8658C_REG_CTRL7       0x08
#define QMI8658C_REG_CTRL8       0x09
#define QMI8658C_REG_CTRL9       0x0A
#define QMI8658C_REG_CAL1_L      0x0B
#define QMI8658C_REG_STATUSINT   0x2D
#define QMI8658C_REG_ACC_X_L     0x35
#define QMI8658C_REG_RST_RESULT  0x4D
#define QMI8658C_REG_RESET       0x60
#define QMI8658C_WHOAMI_EXPECTED 0x05
#define QMI8658C_RST_EXPECTED    0x80

#define QMI8658C_CTRL9_CMD_ACK              0x00
#define QMI8658C_CTRL9_CMD_AHB_CLOCK_GATING 0x12

/* CTRL1=0x40: ADDR_AI=1, BE=0 (little-endian), internal high-speed osc ON
 * CTRL2=0x24: +-8 g (4096 LSB/g), 6DOF ODR=448.4 Hz (code 4)
 * CTRL3=0x64: +-1024 dps (32 LSB/dps), 6DOF ODR=448.4 Hz (code 4)
 * CTRL5=0x55: accel + gyro LPF enabled, mode 10 (5.39% of 448.4 Hz = 24.2 Hz anti-aliasing for 100 Hz polling)
 * CTRL7=0x83: SyncSample=1 (register locking, §13.2) + accel + gyro enabled
 * CTRL8=0x80: use STATUSINT.bit7 for CTRL9 handshake (§5.10.4) */
#define QMI8658C_VAL_CTRL1       0x40
#define QMI8658C_VAL_CTRL2       0x24
#define QMI8658C_VAL_CTRL3       0x64
#define QMI8658C_VAL_CTRL5       0x55
#define QMI8658C_VAL_CTRL7       0x83
#define QMI8658C_VAL_CTRL8       0x80
#define QMI8658C_ACC_LSB_PER_G   4096.0f

#define QMI8658C_CALIBRATION_COUNT 400

#define I2C_FREQ_HZ 400000

// ---------------------- 状态 ----------------------
static i2c_master_bus_handle_t bus_handle = nullptr;
static i2c_master_dev_handle_t dev_handle = nullptr;
static bool imu_initialized = false;
static uint8_t imu_i2c_addr = QMI8658C_I2C_ADDRESS;

// 导出的姿态数据（变量名保持与原先 imu.cc 一致）
float roll = 0.0f;
float pitch = 0.0f;
float pit_gyro = 0.0f;
float _pit_gyro = 0.0f;
float yaw = 0.0f;

float accel_x = 0.0f;
float accel_y = 0.0f;
float accel_z = 0.0f;
float gyro_x = 0.0f;
float gyro_y = 0.0f;
float gyro_z = 0.0f;
float dq = 0.0f;
bool imu_is_initialized() {
    return imu_initialized;
}

// 校准状态（对应 QMI8658C.cpp 中 qmi_countInit / isIMUInit / imu.*_bias）
static float acc_bias[3] = {0};
static float gyro_bias[3] = {0};
static uint16_t qmi_countInit = 0;


// 与 QMI8658C.cpp 文件内变量对齐（本文件内 static，避免与工程其它翻译单元冲突）
static double qmi_d_imu_time = 0;
static long qmi_last_imu_time = 0;
static float pit_g = 0.0f;
static float gyro_yaw = 0.0f;


// ---------------------- 内部函数 ----------------------
static esp_err_t write_reg(uint8_t reg, uint8_t val) {
    if (!dev_handle) return ESP_ERR_INVALID_STATE;
    uint8_t data[2] = {reg, val};
    return i2c_master_transmit(dev_handle, data, 2, pdMS_TO_TICKS(50));
}

static esp_err_t read_regs(uint8_t reg, uint8_t *buf, size_t len) {
    if (!dev_handle) return ESP_ERR_INVALID_STATE;
    return i2c_master_transmit_receive(dev_handle, &reg, 1, buf, len, pdMS_TO_TICKS(50));
}

// QMI8658A Section 5.10.4 WCtrl9 handshake using STATUSINT.bit7 (CTRL8.bit7 = 1).
static bool qmi_ctrl9_cmd(uint8_t cmd) {
    if (write_reg(QMI8658C_REG_CTRL9, cmd) != ESP_OK) {
        return false;
    }
    uint8_t status_int = 0;
    bool done = false;
    for (int i = 0; i < 50; ++i) {
        if (read_regs(QMI8658C_REG_STATUSINT, &status_int, 1) != ESP_OK) {
            return false;
        }
        if (status_int & 0x80) {
            done = true;
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(1));
    }
    if (!done) {
        return false;
    }
    if (write_reg(QMI8658C_REG_CTRL9, QMI8658C_CTRL9_CMD_ACK) != ESP_OK) {
        return false;
    }
    for (int i = 0; i < 50; ++i) {
        if (read_regs(QMI8658C_REG_STATUSINT, &status_int, 1) != ESP_OK) {
            return false;
        }
        if ((status_int & 0x80) == 0) {
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(1));
    }
    return false;
}

static void imu_cleanup_bus(void) {
    if (dev_handle) {
        i2c_master_bus_rm_device(dev_handle);
        dev_handle = nullptr;
    }
    if (bus_handle) {
        i2c_del_master_bus(bus_handle);
        bus_handle = nullptr;
    }
}

static void calibration_bias_qmi8658c(void) {
    if (qmi_countInit == 0) {
        for (int i = 0; i < 3; i++) {
            acc_bias[i] = 0;
            gyro_bias[i] = 0;
        }
    }
    const uint64_t ms_since_boot = esp_timer_get_time() / 1000;
    if (ms_since_boot > 4000 && isIMUInit == 0) {
        if (qmi_countInit <= QMI8658C_CALIBRATION_COUNT) {
            acc_bias[0] += accel_x;
            acc_bias[1] += accel_y;
            acc_bias[2] += accel_z;
            gyro_bias[0] += gyro_x;
            gyro_bias[1] += gyro_y;
            gyro_bias[2] += gyro_z;
            qmi_countInit++;
        } else {
            static const float kMaxGyroBiasDps = 50.0f;
            for (int i = 0; i < 3; i++) {
                acc_bias[i] /= (float)QMI8658C_CALIBRATION_COUNT;
                gyro_bias[i] /= (float)QMI8658C_CALIBRATION_COUNT;
                if (fabsf(gyro_bias[i]) > kMaxGyroBiasDps) {
                    ESP_LOGW(TAG, "gyro_bias[%d]=%.2f dps > %.1f, treat as motion, set to 0",
                             i, gyro_bias[i], kMaxGyroBiasDps);
                    gyro_bias[i] = 0.0f;
                }
            }
            isIMUInit = 1;
        }
    }
}

// ---------------------- 初始化 ----------------------
void imu_init() {
    if (imu_initialized) {
        ESP_LOGW(TAG, "IMU already initialized");
        return;
    }

    ESP_LOGI(TAG, "Initializing QMI8658C on SDA=%d, SCL=%d", IMU_I2C_SDA, IMU_I2C_SCL);

    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = IMU_I2C_SDA,
        .scl_io_num = IMU_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .intr_priority = 0,
        .trans_queue_depth = 0,
        .flags = {.enable_internal_pullup = true},
    };

    esp_err_t ret = i2c_new_master_bus(&bus_cfg, &bus_handle);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create I2C bus: %s", esp_err_to_name(ret));
        return;
    }

    imu_i2c_addr = QMI8658C_I2C_ADDRESS;
    if (i2c_master_probe(bus_handle, imu_i2c_addr, pdMS_TO_TICKS(200)) != ESP_OK) {
        imu_i2c_addr = QMI8658C_I2C_ADDRESS_ALT;
        if (i2c_master_probe(bus_handle, imu_i2c_addr, pdMS_TO_TICKS(200)) != ESP_OK) {
            ESP_LOGW(TAG, "QMI8658C not found at 0x%02X / 0x%02X", QMI8658C_I2C_ADDRESS,
                     QMI8658C_I2C_ADDRESS_ALT);
            i2c_del_master_bus(bus_handle);
            bus_handle = nullptr;
            return;
        }
    }

    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = imu_i2c_addr,
        .scl_speed_hz = I2C_FREQ_HZ,
    };
    ret = i2c_master_bus_add_device(bus_handle, &dev_cfg, &dev_handle);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to add device: %s", esp_err_to_name(ret));
        i2c_del_master_bus(bus_handle);
        bus_handle = nullptr;
        return;
    }

    /* QMI8658A Section 3.3.1: wait >=15 ms after POR before I2C access (50 ms for margin). */
    vTaskDelay(pdMS_TO_TICKS(50));
    uint8_t id = 0;
    ret = read_regs(QMI8658C_REG_WHO_AM_I, &id, 1);
    if (ret != ESP_OK || id != QMI8658C_WHOAMI_EXPECTED) {
        ESP_LOGE(TAG, "WHO_AM_I=0x%02X (expected 0x%02X)", id, QMI8658C_WHOAMI_EXPECTED);
        imu_cleanup_bus();
        return;
    }

    /* Section 5.9 & 7.4: Soft reset clears persistent state across MCU soft-reboot (max 15 ms, wait 50 ms). */
    if (write_reg(QMI8658C_REG_RESET, 0xB0) != ESP_OK) {
        ESP_LOGE(TAG, "Soft reset write failed");
        imu_cleanup_bus();
        return;
    }
    vTaskDelay(pdMS_TO_TICKS(50));
    uint8_t rst_result = 0;
    if (read_regs(QMI8658C_REG_RST_RESULT, &rst_result, 1) != ESP_OK ||
        rst_result != QMI8658C_RST_EXPECTED) {
        ESP_LOGE(TAG, "Soft reset verify failed: 0x4D=0x%02X (expected 0x%02X)",
                 rst_result, QMI8658C_RST_EXPECTED);
        imu_cleanup_bus();
        return;
    }

    /* Disable sensors first, configure interface/CTRL9 handshake, and disable internal AHB clock gating
     * for I2C SyncSample locking (Section 13.2.1). */
    if (write_reg(QMI8658C_REG_CTRL7, 0x00) != ESP_OK ||
        write_reg(QMI8658C_REG_CTRL1, QMI8658C_VAL_CTRL1) != ESP_OK ||
        write_reg(QMI8658C_REG_CTRL8, QMI8658C_VAL_CTRL8) != ESP_OK ||
        write_reg(QMI8658C_REG_CAL1_L, 0x01) != ESP_OK ||
        !qmi_ctrl9_cmd(QMI8658C_CTRL9_CMD_AHB_CLOCK_GATING)) {
        ESP_LOGE(TAG, "Failed to configure CTRL1/CTRL8/AHB clock gating");
        imu_cleanup_bus();
        return;
    }

    /* Configure accel/gyro scale, ODR, and anti-aliasing LPF BEFORE enabling sensors with SyncSample. */
    if (write_reg(QMI8658C_REG_CTRL2, QMI8658C_VAL_CTRL2) != ESP_OK ||
        write_reg(QMI8658C_REG_CTRL3, QMI8658C_VAL_CTRL3) != ESP_OK ||
        write_reg(QMI8658C_REG_CTRL5, QMI8658C_VAL_CTRL5) != ESP_OK ||
        write_reg(QMI8658C_REG_CTRL7, QMI8658C_VAL_CTRL7) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to configure CTRL2/CTRL3/CTRL5/CTRL7");
        imu_cleanup_bus();
        return;
    }

    /* Table 8: Gyroscope Turn-On Time = 150 ms + 3/ODR (~157 ms at 448.4 Hz); wait 250 ms for margin. */
    vTaskDelay(pdMS_TO_TICKS(250));

    /* Read back CTRL1..CTRL8 to confirm configuration stuck cleanly. */
    uint8_t cfg[8] = {0};
    if (read_regs(QMI8658C_REG_CTRL1, cfg, sizeof(cfg)) != ESP_OK ||
        cfg[0] != QMI8658C_VAL_CTRL1 || cfg[1] != QMI8658C_VAL_CTRL2 ||
        cfg[2] != QMI8658C_VAL_CTRL3 || cfg[4] != QMI8658C_VAL_CTRL5 ||
        cfg[6] != QMI8658C_VAL_CTRL7 || cfg[7] != QMI8658C_VAL_CTRL8) {
        ESP_LOGE(TAG, "Config verify failed: CTRL1..8=%02X %02X %02X %02X %02X %02X %02X %02X",
                 cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], cfg[7]);
        imu_cleanup_bus();
        return;
    }

    qmi_last_imu_time = esp_timer_get_time();
    imu_initialized = true;
    ESP_LOGI(TAG, "QMI8658 initialized at 0x%02X (+-8g, +-1024dps, 448.4Hz, LPF 24.2Hz, SyncSample)",
             imu_i2c_addr);
}

// ---------------------- 读取数据 ----------------------
float d_time = 0.0f;
long last_time = 0;

bool imu_read_once() {
    if (!imu_initialized || !dev_handle) {
        return false;
    }

    /* QMI8658A Section 13.2.3 & 13.3: read STATUSINT (0x2D) to trigger SyncSample register lock,
     * wait Data_Lock_Delay (>=12 us at 448.4 Hz) if newly locked, then burst-read 0x35..0x40 (GZ_H
     * automatically releases the hardware lock). */
    uint8_t status_int = 0;
    bool ready = false;
    for (int attempt = 0; attempt < 15; ++attempt) {
        if (read_regs(QMI8658C_REG_STATUSINT, &status_int, 1) != ESP_OK) {
            return false;
        }
        if (status_int & 0x03) {
            ready = true;
            break;
        }
        esp_rom_delay_us(200);
    }
    if (!ready) {
        return false;
    }
    if ((status_int & 0x02) == 0) {
        esp_rom_delay_us(20);
    }

    uint8_t data[12] = {0};
    if (read_regs(QMI8658C_REG_ACC_X_L, data, 12) != ESP_OK) {
        return false;
    }

    int16_t accx = (int16_t)(data[1] << 8 | data[0]);
    int16_t accy = (int16_t)(data[3] << 8 | data[2]);
    int16_t accz = (int16_t)(data[5] << 8 | data[4]);
    int16_t gyrox = (int16_t)(data[7] << 8 | data[6]);
    int16_t gyroy = (int16_t)(data[9] << 8 | data[8]);
    int16_t gyroz = (int16_t)(data[11] << 8 | data[10]);

    /* +-8 g (4096 LSB/g), +-1024 dps (32 LSB/dps), preserving legacy imu.cc axis convention */
    accel_x = -(float)accx / QMI8658C_ACC_LSB_PER_G * 9.8f;
    accel_y = -(float)accy / QMI8658C_ACC_LSB_PER_G * 9.8f;
    accel_z = (float)accz / QMI8658C_ACC_LSB_PER_G * 9.8f;

    gyro_y = (float)gyrox / 32768.0f * 1024.0f;
    gyro_x = (float)gyroy / 32768.0f * 1024.0f;
    gyro_z = (float)gyroz / 32768.0f * 1024.0f;

    calibration_bias_qmi8658c();

    // TARS publishes live attitude from the first valid sample.  Its
    // background calibration flag still turns to OK once the sample window
    // completes, but the status screen no longer sits at 0.0 meanwhile.
#if !defined(CONFIG_BOARD_TYPE_TARS)
    if (!isIMUInit) {
        return true;
    }
#endif

    // gyro_x -= gyro_bias[0];
    // gyro_y -= gyro_bias[1];
    // gyro_z -= gyro_bias[2];

    long current_time = esp_timer_get_time();
    qmi_d_imu_time = (current_time - qmi_last_imu_time) * 0.000001;
    d_time = (float)qmi_d_imu_time;
    last_time = current_time;

    float pit_acc = 0.0f;
    pit_gyro = -(cos((q_head + 90.0) / 180.0 * PI) * gyro_x +
                 sin((q_head + 90.0) / 180.0 * PI) * gyro_z);
    pit_acc = atan((sin((q_head + 90.0) / 180.0 * PI) * accel_y +
                    cos((q_head + 90.0) / 180.0 * PI) * accel_z) /
                   accel_x) *
              57.2958f;
    roll = atan((sin((q_head + 90.0) / 180.0 * PI) * accel_z +
                 cos((q_head + 90.0) / 180.0 * PI) * accel_y) /
                accel_x) *
           57.2958f;

    dq = 0.6f * dq + 0.4f * pit_gyro;
    gyro_yaw = 0.5f * gyro_yaw + 0.5f * gyro_y;

    float pit_freq = 1.0f / (fabsf(pit_gyro) + 200.0f);
    if (fabsf(pit_acc) < 100.0f && fabsf(pit_gyro) < 1000.0f) {
        pitch = pit_freq * pit_acc + (1.0f - pit_freq) * (pitch + pit_gyro * (float)qmi_d_imu_time);
    }
    pit_g = pit_g + pit_gyro * (float)qmi_d_imu_time;
    qmi_last_imu_time = current_time;
    // yaw 无磁力计绝对校正，纯陀螺积分。gyro_y 通道的静止零偏由开机校准
    // 窗口算出（gyro_bias[1]），必须减去——否则零偏原样进入积分，屏幕上
    // Y 值会持续爬升。补偿后再叠加静止死区（<1.5°/s 视为零漂丢弃）。
    // roll/pitch 有加速度计互补滤波抗漂，不受影响。
    constexpr float kYawGyroDeadZoneDps = 1.5f;
    float gyro_yaw_comp = gyro_yaw - gyro_bias[1];
    if (fabsf(gyro_yaw_comp) < kYawGyroDeadZoneDps) {
        gyro_yaw_comp = 0.0f;
    }
    if (isIMUInit) {  // bias 校准完成后才开始积分，校准窗口内 yaw 保持 0
        yaw = yaw - gyro_yaw_comp * (float)qmi_d_imu_time;
    }
    return true;
}

// ---------------------- 清理 ----------------------

void imu_deinit() {
    if (dev_handle) {
        i2c_master_bus_rm_device(dev_handle);
        dev_handle = nullptr;
    }
    if (bus_handle) {
        i2c_del_master_bus(bus_handle);
        bus_handle = nullptr;
    }
    imu_initialized = false;
    isIMUInit = 0;
    qmi_countInit = 0;
    ESP_LOGI(TAG, "IMU deinitialized");
}
