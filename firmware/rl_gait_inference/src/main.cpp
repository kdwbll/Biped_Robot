// Standalone ESP32 50 Hz RL Gait Inference & Safe Bench-Test Firmware
//
// Safety architecture:
//   - Boots in OFF with servo outputs detached.
//   - Independent hard safety shell enforces:
//       * Boot-time MLP float32 numerical self-test
//       * Hardware calibration interlocks (CALIBRATION_VERIFIED & ALLOW_GROUND_WALK)
//       * BNO08x IMU timeout (> 100 ms -> immediate STOP)
//       * Torso tilt cutoff (> kMaxSafeTiltDeg, default 28 deg in WALK_RL -> immediate STOP)
//       * NaN / Inf guard on IMU inputs and MLP outputs
//       * Per-channel slew limiter & hard mechanical PWM clamps
//   - Serial Monitor (115200 baud) commands:
//       s / stop            : Safe neutral hold (immediately aborts motion)
//       x / off             : Detach all servos (limp / emergency release)
//       imu                 : Print 5 Hz body-frame gravity, gyro, yaw, tilt for axis check
//       zero                : Zero current yaw heading
//       bench <ch> <delta>  : Single-channel offset test (ch=0..4, delta in us)
//       crouch <delta> [ch [observe]] : Timed leg test, optional single-channel observation
//       hang                : Suspended 50 Hz RL closed-loop test (requires CALIBRATION_VERIFIED=1)
//       walk                : Tethered ground RL test (requires CALIBRATION_VERIFIED=1 & ALLOW_GROUND_WALK=1)
//       help                : Show command list & interlock state

#include <Arduino.h>
#include <Wire.h>
#include <ESP32Servo.h>
#if CONFIG_IDF_TARGET_ESP32
#include <soc/ledc_struct.h>
#endif
#include <SparkFun_BNO08x_Arduino_Library.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <strings.h>

#include "robot_calibration.h"
#include "mlp_policy.h"
#include "original_gait.h"
#include "phone_ble.h"

using namespace biped_rl;

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;

enum class RunMode : uint8_t {
  STOP = 0,
  OFF = 1,
  IMU_TEST = 2,
  BENCH = 3,
  HANG_RL = 4,
  WALK_RL = 5,
  CROUCH_TEST = 6,
  PANEL = 7,
  HANG_TEST = 8,
};

struct ImuState {
  bool ok = false;
  bool quat_valid = false;
  bool gyro_valid = false;
  uint32_t last_quat_ms = 0;
  uint32_t last_gyro_ms = 0;

  // Raw sensor-frame readings
  float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;

  // Transformed body-frame quantities matching MuJoCo biped_gait_env.py
  float g_body[3] = {0.0f, 0.0f, -1.0f};
  float gyro_body[3] = {0.0f, 0.0f, 0.0f};
  float yaw_abs_rad = 0.0f;
  float yaw_zero_rad = 0.0f;
  float yaw_rel_rad = 0.0f;
  float tilt_deg = 0.0f;
};

struct RlState {
  uint32_t step_count = 0;
  float phase = 0.0f;
  float prev_action[kActDim] = {0.0f};
  // Logical RL pulse widths centered at 1500 us (matching MuJoCo self.pwm_us)
  float sim_pwm_us[kActDim] = {1500.0f, 1500.0f, 1500.0f, 1500.0f, 1500.0f};
  // Internal rate-limited servo target offset (rad), matching theoretical_servo.py obs[12..16]
  float servo_target_rad[kActDim] = {0.0f};
  // Last actual physical PWM written to each servo (us)
  float hw_pwm_us[kActDim] = {1500.0f, 1500.0f, 1500.0f, 1500.0f, 1500.0f};
  uint32_t last_infer_us = 0;
  uint32_t last_imu_poll_us = 0;
  uint32_t last_policy_step_us = 0;
};

BNO08x g_imu_dev;
Servo g_servos[kActDim];
int g_servo_pwm_channels[kActDim];
uint8_t g_active_servo_mask = 0;
bool g_selftest_ok = false;

RunMode g_mode = RunMode::OFF;
ImuState g_imu;
RlState g_rl;

// Single-channel bench target
int g_bench_ch = -1;
float g_bench_delta_us = 0.0f;

constexpr int kLegServoCount = 4;  // Channels 0–3; channel 4 drives the central gear.
static_assert(kActDim == kLegServoCount + 1);
constexpr uint8_t kLegServoMask = (1u << kLegServoCount) - 1u;
constexpr uint8_t kAllServoMask = (1u << kActDim) - 1u;
constexpr long kSingleLegMaxOffsetUs = 30;
constexpr long kObservationMaxOffsetUs = 60;
constexpr long kCrouchMaxOffsetUs = 40;
constexpr float kCrouchSlewUs = 1.0f;  // Per 20 ms control tick.
constexpr uint32_t kCrouchCenterSettleMs = 500;
constexpr uint32_t kObservationCenterSettleMs = 3000;
constexpr uint32_t kCrouchTravelMs = 1000;
constexpr uint32_t kObservationTravelMs = 1500;
constexpr uint32_t kCrouchHoldMs = 1000;
constexpr uint32_t kSingleLegHoldMs = 3000;
float g_crouch_target_us[kActDim] = {};
uint8_t g_crouch_servo_mask = kLegServoMask;
uint32_t g_crouch_start_ms = 0;
int g_crouch_observation_channel = -1;
bool g_crouch_ramp_reported = false;

// Loop timers & serial buffer
uint32_t g_last_ctrl_ms = 0;
uint32_t g_last_log_ms = 0;
char g_cmd_buf[96];
size_t g_cmd_len = 0;
bool g_cmd_overflow = false;

float wrap_pi(float a) {
  while (a > kPi) a -= 2.0f * kPi;
  while (a < -kPi) a += 2.0f * kPi;
  return a;
}

const char* mode_name(RunMode m) {
  switch (m) {
    case RunMode::STOP: return "STOP";
    case RunMode::OFF: return "OFF";
    case RunMode::IMU_TEST: return "IMU";
    case RunMode::BENCH: return "BENCH";
    case RunMode::HANG_RL: return "HANG_RL";
    case RunMode::WALK_RL: return "WALK_RL";
    case RunMode::CROUCH_TEST: return "CROUCH";
    case RunMode::PANEL: return "PANEL";
    case RunMode::HANG_TEST: return "HANG_TEST";
    default: return "UNKNOWN";
  }
}

void set_active_servo_mask(uint8_t mask) {
  if (mask == g_active_servo_mask) return;
  const uint8_t detach_mask = g_active_servo_mask & ~mask;
  const uint8_t attach_mask = mask & ~g_active_servo_mask;
  for (int i = 0; i < kActDim; ++i) {
    if (detach_mask & (1u << i)) g_servos[i].detach();
  }
  for (int i = 0; i < kActDim; ++i) {
    if (!(attach_mask & (1u << i))) continue;
    g_servos[i].setPeriodHertz(50);
    g_servo_pwm_channels[i] = g_servos[i].attach(kServoCal[i].gpio_pin, 500, 2500);
    const float neutral = clamp_f32(kServoAttachUs, kServoCal[i].min_us, kServoCal[i].max_us);
    g_rl.hw_pwm_us[i] = neutral;
    g_servos[i].writeMicroseconds(static_cast<int>(lroundf(neutral)));
  }
  g_active_servo_mask = mask;
}

void write_policy_pwm(int i, float pulse_us) {
  Servo& servo = g_servos[i];
  const int rounded_us = static_cast<int>(lroundf(pulse_us));
#if CONFIG_IDF_TARGET_ESP32
  const int channel = g_servo_pwm_channels[i];
  constexpr int channels_per_group = SOC_LEDC_CHANNEL_NUM;
  if (servo.attached() && channel >= 0 && channel < LEDC_SPEED_MODE_MAX * channels_per_group) {
    // Match ESP32Servo's 50 Hz conversion. An in-flight LEDC update can make
    // the driver's next write wait a full PWM period on the original ESP32.
    constexpr int pwm_period_us = 20000;
    const int ticks = rounded_us * (1 << servo.readTimerWidth()) / pwm_period_us;
    if (ticks != servo.readTicks()) {
      const auto& output = LEDC.channel_group[channel / channels_per_group].channel[channel % channels_per_group];
      if (output.conf1.duty_start) return;  // Retry the latest target next control tick.
      servo.writeTicks(ticks);
    }
    g_rl.hw_pwm_us[i] = pulse_us;
    return;
  }
#endif
  servo.writeMicroseconds(rounded_us);
  g_rl.hw_pwm_us[i] = pulse_us;
}

void reset_rl_internal_state() {
  g_rl.step_count = 0;
  g_rl.phase = 0.0f;
  for (int i = 0; i < kActDim; ++i) {
    g_rl.prev_action[i] = 0.0f;
    g_rl.sim_pwm_us[i] = kSimCenterUs;
    g_rl.servo_target_rad[i] = 0.0f;
  }
}

// Convert logical RL pulse width (centered at 1500 us) to physical servo pulse width (us)
float sim_to_hw_pwm(int ch, float sim_us) {
  const ServoChannelCal& c = kServoCal[ch];
  float raw = c.center_us + c.dir_sign * (sim_us - kSimCenterUs);
  return clamp_f32(raw, c.min_us, c.max_us);
}

// Smoothly slew physical servos toward desired physical pulse widths
void write_hw_pwm_slewed(const float desired_hw_us[kActDim], float max_step_us,
                          uint8_t mask = kAllServoMask) {
  set_active_servo_mask(mask);
  for (int i = 0; i < kActDim; ++i) {
    if (!(mask & (1u << i))) continue;
    const ServoChannelCal& c = kServoCal[i];
    float target = clamp_f32(desired_hw_us[i], c.min_us, c.max_us);
    float delta = clamp_f32(target - g_rl.hw_pwm_us[i], -max_step_us, max_step_us);
    g_rl.hw_pwm_us[i] = clamp_f32(g_rl.hw_pwm_us[i] + delta, c.min_us, c.max_us);
    g_servos[i].writeMicroseconds(static_cast<int>(lroundf(g_rl.hw_pwm_us[i])));
  }
}

void enter_stop(const char* reason) {
  g_mode = RunMode::STOP;
  g_bench_ch = -1;
  g_bench_delta_us = 0.0f;
  reset_rl_internal_state();
  Serial.printf("[MODE] -> STOP (%s)\n", reason);
}

bool g_phone_owns_panel = false;
enum class PhoneNotice : uint8_t { NONE, BLOCKED, TILT, LINK_OR_IMU };
PhoneNotice g_phone_notice = PhoneNotice::NONE;

void enter_off(const char* reason) {
  if (g_phone_owns_panel) {
    if (strstr(reason, "tilt limit")) g_phone_notice = PhoneNotice::TILT;
    else if (strstr(reason, "IMU") || strstr(reason, "heartbeat")) g_phone_notice = PhoneNotice::LINK_OR_IMU;
    g_phone_owns_panel = false;
  }
  g_mode = RunMode::OFF;
  g_bench_ch = -1;
  g_bench_delta_us = 0.0f;
  reset_rl_internal_state();
  set_active_servo_mask(0);
  Serial.printf("[MODE] -> OFF / SERVOS DETACHED (%s)\n", reason);
}

// Absolute hardware pulse requests for the interactive, suspended bench panel.
uint8_t g_panel_mask = 0;
float g_panel_us[kActDim] = {};
uint32_t g_panel_heartbeat_ms = 0;
constexpr uint32_t kPanelTimeoutMs = 1200;
constexpr int kHangTestMaxTiltDeg = 15;
constexpr int kPanelWalkMaxTiltDeg = 60;
int g_panel_walk_tilt_deg = kHangTestMaxTiltDeg;
constexpr uint32_t kStanceAttachIntervalMs = 1650;
constexpr float kStanceSlewUs = 2.0f;
bool g_panel_stance_hold = false;
bool g_panel_walk = false;
bool g_panel_lift_trial = false;
bool g_panel_frozen = false;
bool g_panel_original_walk = false;
OriginalGait g_original_gait;
int g_original_drive = 0;
int g_original_turn = 0;
bool start_hang_test(uint32_t now_ms, bool from_panel);

void freeze_panel_walk() {
  if (g_panel_walk_tilt_deg == 0) g_panel_walk_tilt_deg = kHangTestMaxTiltDeg;
  for (int i = 0; i < kActDim; ++i) g_panel_us[i] = g_rl.hw_pwm_us[i];
  g_panel_mask = g_active_servo_mask;
  g_panel_stance_hold = false;
  g_panel_walk = false;
  g_panel_frozen = true;
  g_mode = RunMode::PANEL;
  Serial.println("[PANEL] WALK HOLD");
}
uint32_t g_panel_last_attach_ms = 0;

void fill_stance_targets(float targets[kActDim]) {
  for (int i = 0; i < kActDim; ++i) targets[i] = kServoCal[i].center_us;
}

bool stance_targets_reached() {
  if (g_active_servo_mask != kAllServoMask) return false;
  for (int i = 0; i < kActDim; ++i) {
    if (g_rl.hw_pwm_us[i] != kServoCal[i].center_us) return false;
  }
  return true;
}

bool stage_stance_outputs(uint32_t now_ms, uint32_t& last_attach_ms) {
  if (g_active_servo_mask == kAllServoMask)
    return now_ms - last_attach_ms >= kStanceAttachIntervalMs;
  if (g_active_servo_mask == 0 || now_ms - last_attach_ms >= kStanceAttachIntervalMs) {
    const uint8_t mask = static_cast<uint8_t>(g_active_servo_mask | (g_active_servo_mask + 1u));
    set_active_servo_mask(mask);
    last_attach_ms = millis();
  }
  return false;
}

void handle_panel(const char* args) {
  if (strcmp(args, "open") == 0 && g_mode == RunMode::OFF) {
    g_panel_mask = 0;
    g_panel_stance_hold = false;
    g_panel_walk = false;
    g_panel_frozen = false;
    fill_stance_targets(g_panel_us);
    g_panel_heartbeat_ms = millis();
    g_mode = RunMode::PANEL;
    Serial.print("[PANEL] LIMITS");
    for (const auto& cal : kServoCal) Serial.printf(" %.0f %.0f", cal.min_us, cal.max_us);
    Serial.println();
    Serial.print("[PANEL] CENTERS");
    for (const auto& cal : kServoCal) Serial.printf(" %.0f", cal.center_us);
    Serial.println();
    Serial.println("[PANEL] WALK AVAILABLE");
    Serial.printf("[PANEL] WALK TILT RANGE %d %d\n", kHangTestMaxTiltDeg, kPanelWalkMaxTiltDeg);
    Serial.println("[PANEL] READY 1");
    return;
  }
  const bool walking = g_mode == RunMode::HANG_TEST && g_panel_walk;
  if (g_mode != RunMode::PANEL && !walking) {
    Serial.println("[PANEL] CLOSED");
    return;
  }
  if (millis() - g_panel_heartbeat_ms >= kPanelTimeoutMs) {
    enter_off("panel heartbeat expired");
    return;
  }
  if (strcmp(args, "ping") == 0) {
    g_panel_heartbeat_ms = millis();
    return;
  }
  if (walking) {
    if (strcmp(args, "finish") == 0) freeze_panel_walk();
    return;
  }
  const bool lift_trial_no_tilt = strcmp(args, "walk-lift no-tilt") == 0;
  const bool lift_trial = lift_trial_no_tilt || strcmp(args, "walk-lift") == 0;
  const bool original = strncmp(args, "walk-original ", 14) == 0;
  if (original || lift_trial || strcmp(args, "walk") == 0 || strncmp(args, "walk ", 5) == 0) {
    long tilt_deg = lift_trial_no_tilt ? 0 : kHangTestMaxTiltDeg;
    if (original || args[4] == ' ') {
      const char* value = args + (original ? 14 : 5);
      char* end = nullptr;
      tilt_deg = strtol(value, &end, 10);
      if (end == value || *end != '\0' ||
          tilt_deg < kHangTestMaxTiltDeg || tilt_deg > kPanelWalkMaxTiltDeg) {
        Serial.println("[PANEL] WALK TILT INVALID");
        return;
      }
    }
    if (start_hang_test(millis(), true)) {
      g_panel_walk_tilt_deg = static_cast<int>(tilt_deg);
      g_panel_lift_trial = lift_trial;
      g_panel_original_walk = original;
      if (original) Serial.println("[PANEL] WALK ORIGINAL ARM");
      else Serial.println(lift_trial ? "[PANEL] WALK LIFT ARM" : "[PANEL] WALK ARM");
    } else {
      Serial.println("[PANEL] WALK BLOCKED");
    }
    return;
  }
  if (strcmp(args, "finish") == 0 && g_panel_frozen) {
    Serial.println("[PANEL] WALK HOLD");
    return;
  }
  if (strcmp(args, "stand") == 0) {
    g_panel_frozen = false;
    fill_stance_targets(g_panel_us);
    g_panel_mask = kAllServoMask;
    g_panel_stance_hold = true;
    g_panel_last_attach_ms = millis();
    return;
  }
  if (strncmp(args, "set ", 4) == 0) {
    const char* cursor = args + 4;
    char* end = nullptr;
    long ch = strtol(cursor, &end, 10);
    if (end != cursor && *end == ' ' && ch >= 0 && ch < kActDim) {
      cursor = end + 1;
      long us = strtol(cursor, &end, 10);
      const ServoChannelCal& cal = kServoCal[ch];
      if (end != cursor && *end == '\0' && us >= cal.min_us && us <= cal.max_us) {
        if (g_panel_stance_hold) g_panel_mask = g_active_servo_mask;
        g_panel_stance_hold = false;
        g_panel_frozen = false;
        g_panel_us[ch] = static_cast<float>(us);
        g_panel_mask |= 1u << ch;
        return;
      }
    }
  }
  Serial.println("[PANEL] INVALID");
}

void start_crouch_test(const char* args) {
  char* end = nullptr;
  long offset = std::strtol(args, &end, 10);
  if (end == args || (*end != '\0' && *end != ' ' && *end != '\t')) {
    Serial.println("[ERR] Usage: crouch <offset_us> [ch 0..3 [observe]]");
    return;
  }
  int channel = -1;
  while (*end == ' ' || *end == '\t') ++end;
  if (*end != '\0') {
    const char* channel_arg = end;
    const long parsed_channel = std::strtol(channel_arg, &end, 10);
    if (end == channel_arg || parsed_channel < 0 || parsed_channel >= kLegServoCount ||
        (*end != '\0' && *end != ' ' && *end != '\t')) {
      Serial.println("[ERR] crouch channel must be 0..3");
      return;
    }
    channel = static_cast<int>(parsed_channel);
  }
  while (*end == ' ' || *end == '\t') ++end;
  const bool observe = channel >= 0 && strcasecmp(end, "observe") == 0;
  if (*end != '\0' && !observe) {
    Serial.println("[ERR] Optional observe mode requires a single leg channel");
    return;
  }
  long max_offset = kCrouchMaxOffsetUs;
  if (channel >= 0) max_offset = observe ? kObservationMaxOffsetUs : kSingleLegMaxOffsetUs;
  if (offset == 0 || offset < -max_offset || offset > max_offset) {
    Serial.printf("[ERR] crouch expects a nonzero integer from -%ld to +%ld us\n", max_offset, max_offset);
    return;
  }
  if (g_mode != RunMode::OFF && (observe || g_mode != RunMode::STOP)) {
    Serial.println("[BLOCKED] Exit the active mode with 'x' before crouch.");
    return;
  }

  // The suspended R10 test moved the left knee forward with reduced PWM.
  // Increased right PWM moved the right knee backward, so reverse that pair.
  // These bench directions are independent of the policy's dir_sign.
  constexpr int direction[kLegServoCount] = {-1, -1, -1, -1};
  const uint8_t mask = channel < 0 ? kLegServoMask : static_cast<uint8_t>(1u << channel);
  for (int i = 0; i < kLegServoCount; ++i) {
    if (!(mask & (1u << i))) continue;
    const ServoChannelCal& cal = kServoCal[i];
    float target = kServoAttachUs + direction[i] * static_cast<float>(offset);
    if (!std::isfinite(target) || target < cal.min_us || target > cal.max_us) {
      Serial.printf("[BLOCKED] crouch target exceeds the PWM limits for ch %d\n", i);
      return;
    }
    g_crouch_target_us[i] = target;
  }
  g_crouch_servo_mask = mask;
  g_crouch_observation_channel = observe ? channel : -1;
  g_crouch_ramp_reported = false;
  set_active_servo_mask(mask);
  g_mode = RunMode::CROUCH_TEST;
  g_crouch_start_ms = millis();
  if (channel >= 0) {
    Serial.printf("[MODE] -> CROUCH ch %d only (GPIO %d); target=%.0f us; other channels detached\n",
                  channel, kServoCal[channel].gpio_pin, g_crouch_target_us[channel]);
    if (observe) {
      Serial.printf("[CROUCH] Holding ch %d at %.0f us for %lu ms before ramp\n",
                    channel, kServoAttachUs,
                    static_cast<unsigned long>(kObservationCenterSettleMs));
    }
  } else {
    Serial.printf("[MODE] -> CROUCH offset=%+ld us; leg PWM targets=[%.0f, %.0f, %.0f, %.0f] us; ch 4 detached\n",
                  offset, g_crouch_target_us[0], g_crouch_target_us[1], g_crouch_target_us[2],
                  g_crouch_target_us[3]);
  }
}

void step_crouch_test(uint32_t now_ms) {
  const uint32_t hold_ms = g_crouch_servo_mask == kLegServoMask ? kCrouchHoldMs : kSingleLegHoldMs;
  const int channel = g_crouch_observation_channel;
  const bool observe = channel >= 0;
  const uint32_t settle_ms = observe ? kObservationCenterSettleMs : kCrouchCenterSettleMs;
  const uint32_t travel_ms = observe ? kObservationTravelMs : kCrouchTravelMs;
  const uint32_t return_start_ms = settle_ms + travel_ms + hold_ms;
  const uint32_t elapsed_ms = now_ms - g_crouch_start_ms;
  const uint32_t finish_ms = return_start_ms + (observe ? 0u : kCrouchTravelMs);
  if (elapsed_ms >= finish_ms) {
    if (observe) {
      Serial.printf("[CROUCH] Detaching ch %d at last commanded %.0f us\n",
                    channel, g_rl.hw_pwm_us[channel]);
    }
    enter_off(observe ? "crouch observation finished at target" : "crouch test finished");
    return;
  }
  if (elapsed_ms >= settle_ms && elapsed_ms < return_start_ms) {
    if (observe && !g_crouch_ramp_reported) {
      Serial.printf("[CROUCH] Ramp ch %d from %.0f to %.0f us\n",
                    channel, g_rl.hw_pwm_us[channel], g_crouch_target_us[channel]);
      g_crouch_ramp_reported = true;
    }
    write_hw_pwm_slewed(g_crouch_target_us, kCrouchSlewUs, g_crouch_servo_mask);
    return;
  }
  float neutral[kActDim];
  for (int i = 0; i < kActDim; ++i) neutral[i] = kServoAttachUs;
  write_hw_pwm_slewed(neutral, kCrouchSlewUs, g_crouch_servo_mask);
}

bool enable_imu_reports() {
  bool ok_rot = false;
#if USE_GAME_ROTATION_VECTOR
  ok_rot = g_imu_dev.enableGameRotationVector(10);  // 100 Hz (no magnetometer drift)
#else
  ok_rot = g_imu_dev.enableRotationVector(10);      // 100 Hz (9-DOF with magnetometer)
#endif
  bool ok_gyro = g_imu_dev.enableGyro(10);          // 100 Hz calibrated gyro (rad/s)
  Serial.printf("[IMU] report enable: rotation=%s gyro=%s\n",
                ok_rot ? "OK" : "FAILED", ok_gyro ? "OK" : "FAILED");
  return ok_rot && ok_gyro;
}

void update_imu_body_frame() {
  // Normalize quaternion (w, x, y, z)
  float norm = sqrtf(g_imu.qw * g_imu.qw + g_imu.qx * g_imu.qx +
                     g_imu.qy * g_imu.qy + g_imu.qz * g_imu.qz);
  if (norm < 1.0e-6f || !std::isfinite(norm)) return;
  float w = g_imu.qw / norm;
  float x = g_imu.qx / norm;
  float y = g_imu.qy / norm;
  float z = g_imu.qz / norm;

  // R_wi: IMU frame -> World frame (matching MuJoCo mju_quat2Mat)
  float r_wi[3][3] = {
      {1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z),        2.0f * (x * z + w * y)},
      {2.0f * (x * y + w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x)},
      {2.0f * (x * z - w * y),        2.0f * (y * z + w * x),        1.0f - 2.0f * (x * x + y * y)},
  };

  // R_wb = R_wi * M^T, where M = kImuToBody maps v_body = M * v_imu
  float r_wb[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      r_wb[r][c] = r_wi[r][0] * kImuToBody[c][0] +
                   r_wi[r][1] * kImuToBody[c][1] +
                   r_wi[r][2] * kImuToBody[c][2];
    }
  }

  // Gravity in body frame: R_wb^T * [0, 0, -1]^T = -R_wb[2, :]
  g_imu.g_body[0] = -r_wb[2][0];
  g_imu.g_body[1] = -r_wb[2][1];
  g_imu.g_body[2] = -r_wb[2][2];

  // Yaw heading (rad) & tilt angle (deg)
  g_imu.yaw_abs_rad = atan2f(r_wb[1][0], r_wb[0][0]);
  g_imu.yaw_rel_rad = wrap_pi(g_imu.yaw_abs_rad - g_imu.yaw_zero_rad);
  g_imu.tilt_deg = acosf(clamp_f32(-g_imu.g_body[2], -1.0f, 1.0f)) * kRadToDeg;
}

// sh2_service can deliver several reports per packet. Process each callback so
// a rotation vector cannot overwrite a gyro report from the same read.
void receive_imu_report(void*, sh2_SensorEvent_t* event) {
#if USE_GAME_ROTATION_VECTOR
  constexpr auto rotation_id = SH2_GAME_ROTATION_VECTOR;
#else
  constexpr auto rotation_id = SH2_ROTATION_VECTOR;
#endif
  if (event->reportId != rotation_id && event->reportId != SH2_GYROSCOPE_CALIBRATED) return;

  sh2_SensorValue_t value{};
  if (sh2_decodeSensorEvent(&value, event) != SH2_OK) return;
  if (event->reportId == SH2_GYROSCOPE_CALIBRATED) {
    const auto& gyro = value.un.gyroscope;
    for (int r = 0; r < 3; ++r) {
      g_imu.gyro_body[r] = kImuToBody[r][0] * gyro.x +
                           kImuToBody[r][1] * gyro.y +
                           kImuToBody[r][2] * gyro.z;
    }
    g_imu.gyro_valid = true;
    g_imu.last_gyro_ms = millis();
    return;
  }

#if USE_GAME_ROTATION_VECTOR
  const auto& quat = value.un.gameRotationVector;
#else
  const auto& quat = value.un.rotationVector;
#endif
  g_imu.qx = quat.i;
  g_imu.qy = quat.j;
  g_imu.qz = quat.k;
  g_imu.qw = quat.real;
  g_imu.quat_valid = true;
  g_imu.last_quat_ms = millis();
}

void poll_imu(uint32_t now_ms) {
  // Leave a gap between bus reads when polling without the interrupt.
  static uint32_t last_poll_ms = 0;
  constexpr uint32_t kImuPollIntervalMs = 2;
  if (!g_imu.ok || now_ms - last_poll_ms < kImuPollIntervalMs) return;
  last_poll_ms = now_ms;

  sh2_service();
  if (g_imu_dev.wasReset()) {
    g_imu.quat_valid = false;
    g_imu.gyro_valid = false;
    Serial.println("[IMU] BNO08x reset detected, re-enabling reports...");
    g_imu.ok = enable_imu_reports();
    return;
  }
  if (g_imu.quat_valid) update_imu_body_frame();
}

bool imu_is_fresh(uint32_t now_ms) {
  if (!g_imu.ok || !g_imu.quat_valid || !g_imu.gyro_valid) return false;
  if ((now_ms - g_imu.last_quat_ms) > kImuTimeoutMs) return false;
  if ((now_ms - g_imu.last_gyro_ms) > kImuTimeoutMs) return false;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(g_imu.g_body[i]) || !std::isfinite(g_imu.gyro_body[i])) return false;
  }
  return std::isfinite(g_imu.yaw_rel_rad) && std::isfinite(g_imu.tilt_deg);
}

void initialize_imu() {
  Wire.begin(kI2cSdaPin, kI2cSclPin);
  Wire.setClock(400000);

  constexpr int kMaxAttempts = 3;
  constexpr uint32_t kFirstSampleTimeoutMs = 500;
  for (int attempt = 1; attempt <= kMaxAttempts; ++attempt) {
    g_imu.quat_valid = false;
    g_imu.gyro_valid = false;

    // Allow BNO08x startup to finish before SparkFun sends its I2C soft reset.
    if (kBno08xRstPin >= 0) {
      pinMode(kBno08xRstPin, OUTPUT);
      digitalWrite(kBno08xRstPin, LOW);
      delay(20);
      digitalWrite(kBno08xRstPin, HIGH);
      delay(300);
    }
    if (!g_imu_dev.begin(kBno08xAddr, Wire, kBno08xIntPin, -1)) {
      Serial.printf("[IMU] init attempt %d: no BNO08x at 0x%02X or handshake failed\n",
                    attempt, kBno08xAddr);
      continue;
    }

    // An initial reset is expected. A later reset must invalidate old samples.
    g_imu_dev.wasReset();
    if (sh2_setSensorCallback(receive_imu_report, nullptr) != SH2_OK) {
      Serial.printf("[IMU] init attempt %d: could not register report callback\n", attempt);
      continue;
    }
    g_imu.ok = enable_imu_reports();
    const uint32_t start_ms = millis();
    while (g_imu.ok && millis() - start_ms < kFirstSampleTimeoutMs) {
      poll_imu(millis());
      if (imu_is_fresh(millis())) {
        Serial.printf("[IMU] BNO08x ready at 0x%02X: rotation and gyro streaming (attempt %d)\n",
                      kBno08xAddr, attempt);
        return;
      }
      delay(1);
    }
    Serial.printf("[IMU] init attempt %d: fresh rotation and gyro samples not available\n", attempt);
  }
  g_imu.ok = false;
  g_imu.quat_valid = false;
  g_imu.gyro_valid = false;
  Serial.println("[IMU] unavailable; recheck power and wiring before restarting.");
}

constexpr uint32_t kHangTestStanceSettleMs = 600;
constexpr uint32_t kHangTestStanceTimeoutMs = 5500;
constexpr uint32_t kHangTestRunMs = 3000;
constexpr uint32_t kLiftTrialRunMs = 4000;
constexpr float kLiftTrialGaitPeriodSec = 1.32f;
constexpr float kLiftTrialLegAmplitudeUs = 170.0f;
constexpr uint32_t kHangTestReturnTimeoutMs = 2500;
constexpr uint32_t kHangTestNeutralHoldMs = 120;
constexpr float kHangTestStartTiltDeg = 10.0f;
constexpr float kHangTestReturnSlewUs = 5.0f;
uint32_t g_hang_test_start_ms = 0;
uint32_t g_hang_test_last_attach_ms = 0;
uint32_t g_hang_test_neutral_since_ms = 0;
uint32_t g_hang_test_stance_since_ms = 0;
uint32_t g_hang_test_policy_start_ms = 0;

void stop_after_policy_failure(const char* reason) {
  if (g_mode == RunMode::HANG_TEST) enter_off(reason);
  else enter_stop(reason);
}

void step_rl_policy(uint32_t now_ms, bool enforce_tilt_cutoff, bool lift_trial = false) {
  if (!g_selftest_ok) {
    stop_after_policy_failure("policy self-test failed");
    return;
  }
  if (!imu_is_fresh(now_ms)) {
    stop_after_policy_failure("IMU timeout or invalid data");
    return;
  }
  if (enforce_tilt_cutoff && g_imu.tilt_deg > kMaxSafeTiltDeg) {
    Serial.printf("[SAFETY] Tilt %.1f deg > %.1f deg cutoff!\n", g_imu.tilt_deg, kMaxSafeTiltDeg);
    enter_stop("excessive torso tilt");
    return;
  }

  // 1. Assemble 19-dim observation (exact match to biped_gait_env.py::_get_obs)
  float obs[kObsDim];
  obs[0] = g_imu.g_body[0];
  obs[1] = g_imu.g_body[1];
  obs[2] = g_imu.g_body[2];
  obs[3] = g_imu.gyro_body[0];
  obs[4] = g_imu.gyro_body[1];
  obs[5] = g_imu.gyro_body[2];
  obs[6] = g_imu.yaw_rel_rad;
  for (int i = 0; i < kActDim; ++i) {
    obs[7 + i] = g_rl.prev_action[i];
    obs[12 + i] = g_rl.servo_target_rad[i];
  }
  float phase_angle = 2.0f * kPi * g_rl.phase;
  obs[17] = sinf(phase_angle);
  obs[18] = cosf(phase_angle);

  // 2. Run deterministic MLP forward pass
  float action[kActDim] = {0.0f};
  uint32_t t0 = micros();
  bool ok = eval_policy(obs, action);
  g_rl.last_infer_us = micros() - t0;
  if (!ok) {
    stop_after_policy_failure("non-finite MLP input/output");
    return;
  }

  // 3. Apply action -> logical PWM (slew limited) -> physical PWM (clamped)
  set_active_servo_mask(kAllServoMask);
  const float speed_lim_rad = kServoNoLoadSpeedRadS * kControlDtSec;
  for (int i = 0; i < kActDim; ++i) {
    const float amplitude_us = lift_trial && i < 4 ? kLiftTrialLegAmplitudeUs : kServoCal[i].rl_amp_us;
    float desired_sim_us = kSimCenterUs + amplitude_us * action[i];
    const float slew_us = kServoCal[i].rl_slew_us;
    const float delta = clamp_f32(desired_sim_us - g_rl.sim_pwm_us[i], -slew_us, slew_us);
    g_rl.sim_pwm_us[i] = clamp_f32(g_rl.sim_pwm_us[i] + delta, 500.0f, 2500.0f);

    // Update internal servo target estimator (exact match to theoretical_servo.py::step)
    float commanded_rad = ((g_rl.sim_pwm_us[i] - kSimCenterUs) / kSimSpanUs) * kServoTravelRad;
    float rad_delta = clamp_f32(commanded_rad - g_rl.servo_target_rad[i],
                                -speed_lim_rad, speed_lim_rad);
    g_rl.servo_target_rad[i] += rad_delta;

    // Map to calibrated physical pulse width and write to servo
    float hw_us = sim_to_hw_pwm(i, g_rl.sim_pwm_us[i]);
    write_policy_pwm(i, hw_us);
    g_rl.prev_action[i] = action[i];
  }

  // 4. Advance gait phase clock
  g_rl.step_count += 1;
  const float gait_period_sec = lift_trial ? kLiftTrialGaitPeriodSec : kGaitPeriodSec;
  g_rl.phase = fmodf((static_cast<float>(g_rl.step_count) * kControlDtSec) / gait_period_sec, 1.0f);
}

bool start_hang_test(uint32_t now_ms, bool from_panel) {
  if (g_mode != (from_panel ? RunMode::PANEL : RunMode::OFF) || !g_selftest_ok ||
      !imu_is_fresh(now_ms) || g_imu.tilt_deg > kHangTestStartTiltDeg) return false;
  g_panel_walk = from_panel;
  g_panel_lift_trial = false;
  g_panel_original_walk = false;
  g_original_drive = 0;
  g_original_turn = 0;
  g_panel_frozen = false;
  reset_rl_internal_state();
  g_hang_test_start_ms = now_ms;
  g_hang_test_last_attach_ms = now_ms;
  g_hang_test_neutral_since_ms = 0;
  g_hang_test_stance_since_ms = 0;
  g_hang_test_policy_start_ms = 0;
  g_rl.last_policy_step_us = 0;
  g_rl.last_imu_poll_us = 0;
  g_rl.last_infer_us = 0;
  g_mode = RunMode::HANG_TEST;
  return true;
}

void step_hang_test(uint32_t now_ms) {
  if (g_panel_walk && now_ms - g_panel_heartbeat_ms >= kPanelTimeoutMs) {
    enter_off("panel heartbeat expired");
    return;
  }
  const uint32_t elapsed_ms = now_ms - g_hang_test_start_ms;
  const bool imu_fresh = imu_is_fresh(now_ms);
  const int tilt_limit_deg = g_panel_walk ? g_panel_walk_tilt_deg : kHangTestMaxTiltDeg;
  if (!imu_fresh || (tilt_limit_deg > 0 && g_imu.tilt_deg > tilt_limit_deg)) {
    const long pose_age_ms = g_imu.quat_valid ? static_cast<long>(now_ms - g_imu.last_quat_ms) : -1;
    const long gyro_age_ms = g_imu.gyro_valid ? static_cast<long>(now_ms - g_imu.last_gyro_ms) : -1;
    const unsigned long steps = static_cast<unsigned long>(g_rl.step_count);
    const unsigned mask = g_active_servo_mask;
    enter_off(imu_fresh ? "suspended policy test tilt limit" : "suspended policy test IMU invalid or stale");
    Serial.printf("[HANG_TEST_ABORT] elapsed=%lu ms step=%lu active_mask=%u imu_online=%u tilt=%.2f deg pose_age=%ld ms gyro_age=%ld ms limit=%d deg\n",
                  static_cast<unsigned long>(elapsed_ms), steps, mask,
                  static_cast<unsigned>(g_imu.ok), g_imu.tilt_deg, pose_age_ms, gyro_age_ms, tilt_limit_deg);
    return;
  }
  if (g_hang_test_policy_start_ms == 0) {
    const uint8_t previous_mask = g_active_servo_mask;
    if (!stage_stance_outputs(now_ms, g_hang_test_last_attach_ms)) {
      if (previous_mask != g_active_servo_mask)
        Serial.printf("[HANG_TEST_ARM] active_mask=%u\n", static_cast<unsigned>(g_active_servo_mask));
      return;
    }
    if (now_ms - g_hang_test_last_attach_ms >= kStanceAttachIntervalMs + kHangTestStanceTimeoutMs) {
      enter_off("suspended policy stance timed out");
      return;
    }
    float stance[kActDim];
    fill_stance_targets(stance);
    write_hw_pwm_slewed(stance, kStanceSlewUs);
    if (!stance_targets_reached()) return;
    if (g_hang_test_stance_since_ms == 0) g_hang_test_stance_since_ms = now_ms;
    if (now_ms - g_hang_test_stance_since_ms < kHangTestStanceSettleMs) return;
    g_hang_test_policy_start_ms = now_ms;
  }

  const uint32_t run_elapsed_ms = now_ms - g_hang_test_policy_start_ms;
  if (g_panel_lift_trial && run_elapsed_ms >= kLiftTrialRunMs) {
    enter_off("suspended lift trial finished");
    return;
  }
  if (!g_panel_walk && run_elapsed_ms >= kHangTestRunMs) {
    if (run_elapsed_ms - kHangTestRunMs >= kHangTestReturnTimeoutMs) {
      enter_off("suspended policy return timed out");
      return;
    }
    float stance[kActDim];
    fill_stance_targets(stance);
    write_hw_pwm_slewed(stance, kHangTestReturnSlewUs);
    if (!stance_targets_reached()) return;
    if (g_hang_test_neutral_since_ms == 0) {
      g_hang_test_neutral_since_ms = now_ms;
      Serial.println("[HANG_TEST_NEUTRAL] all targets at default stance");
    }
    if (now_ms - g_hang_test_neutral_since_ms >= kHangTestNeutralHoldMs) {
      fill_stance_targets(g_panel_us);
      g_panel_mask = kAllServoMask;
      g_panel_stance_hold = true;
      g_panel_last_attach_ms = now_ms - kStanceAttachIntervalMs;
      g_panel_heartbeat_ms = millis();
      g_mode = RunMode::PANEL;
      Serial.println("[MODE] -> PANEL / STANCE HOLD (suspended policy test finished; panel ping to maintain)");
    }
    return;
  }
  if (g_rl.step_count == 0) {
    g_imu.yaw_zero_rad = g_imu.yaw_abs_rad;
    g_imu.yaw_rel_rad = 0.0f;
    if (g_panel_original_walk) {
      g_original_gait.reset(now_ms);
      Serial.println("[PANEL] WALK ORIGINAL RUN");
    } else {
      Serial.println(g_panel_walk ? "[PANEL] WALK RUN" : "[HANG_TEST_RUN] policy started");
    }
  }
  const uint32_t step_start_us = micros();
  if (g_panel_original_walk) {
    const float pitch_deg = atan2f(g_imu.g_body[0], hypotf(g_imu.g_body[1], g_imu.g_body[2])) * kRadToDeg;
    float pwm[kActDim];
    g_original_gait.step(now_ms, pitch_deg, g_original_drive, g_original_turn, pwm);
    for (int i = 0; i < kActDim; ++i) {
      const auto& cal = kServoCal[i];
      const float target = clamp_f32(pwm[i], cal.min_us, cal.max_us);
      const float max_step_us = i == 4 ? 5.0f : 8.0f;
      const float delta = clamp_f32(target - g_rl.hw_pwm_us[i], -max_step_us, max_step_us);
      write_policy_pwm(i, g_rl.hw_pwm_us[i] + delta);
    }
    ++g_rl.step_count;
  } else {
    step_rl_policy(now_ms, /*enforce_tilt_cutoff=*/false, g_panel_lift_trial);
  }
  g_rl.last_policy_step_us = micros() - step_start_us;
}

void print_help() {
  Serial.println("\n================ ESP32 RL GAIT INFERENCE ================");
  Serial.printf("Model   : %s\n", kPolicyModelLabel);
  Serial.printf("SHA256  : %.16s...\n", kPolicySha256);
  Serial.printf("SelfTest: %s | IMU: %s\n", g_selftest_ok ? "PASS" : "FAIL", g_imu.ok ? "ONLINE" : "MISSING");
  Serial.printf("Locks   : CALIBRATION_VERIFIED=%d | ALLOW_GROUND_WALK=%d\n",
                CALIBRATION_VERIFIED, ALLOW_GROUND_WALK);
  Serial.println("Commands (115200 baud, newline terminated):");
  Serial.println("  s / stop            -> Hold calibrated neutral pose (ABORT)");
  Serial.println("  x / off             -> Detach all servos (limp release)");
  Serial.println("  imu                 -> Stream 5 Hz IMU body-frame check");
  Serial.println("  zero                -> Zero yaw heading");
  Serial.println("  bench <ch> <delta>  -> Test 1 channel (ch=0..4, delta in us)");
  Serial.println("  crouch <offset_us> [ch [observe]] -> Max 40 us all legs, 30 us one channel, 60 us observe");
  Serial.println("  hang-test CONFIRMED -> 3 s limited RL test; mechanically suspend first");
  Serial.println("  panel walk-lift [no-tilt] -> R10 suspended lift trial; 4 s maximum");
  Serial.println("  panel walk-original <tilt> -> XRobots suspended gait, jog in place");
  Serial.println("  hang                -> Suspended 50 Hz RL test (needs CALIBRATION_VERIFIED=1)");
  Serial.println("  walk                -> Ground tethered RL walk (needs both locks = 1)");
  Serial.println("  ble-pin             -> Show local Android pairing code");
  Serial.println("  help                -> Print this menu");
  Serial.println("Channel mapping (RL order):");
  for (int i = 0; i < kActDim; ++i) {
    Serial.printf("  ch %d: %-8s GPIO=%2d center=%.0f dir=%+.0f clamp=[%.0f, %.0f] amp=%.0f\n",
                  i, kServoCal[i].name, kServoCal[i].gpio_pin, kServoCal[i].center_us,
                  kServoCal[i].dir_sign, kServoCal[i].min_us, kServoCal[i].max_us,
                  kServoCal[i].rl_amp_us);
  }
  Serial.println("=========================================================\n");
}

void handle_command(const char* raw_line) {
  // Trim leading spaces
  while (*raw_line == ' ' || *raw_line == '\t') ++raw_line;
  if (*raw_line == '\0') return;

  const bool stop = strcasecmp(raw_line, "s") == 0 || strcasecmp(raw_line, "stop") == 0;
  const bool off = strcasecmp(raw_line, "x") == 0 || strcasecmp(raw_line, "off") == 0;
  if (strcmp(raw_line, "ble-pin") == 0) {
    phone_ble::print_pairing_code();
    return;
  }
  if (g_phone_owns_panel) {
    if (stop || off) enter_off("USB stop");
    else Serial.println("[BLOCKED] Bluetooth owns the panel; send x to detach");
    return;
  }
  if (g_mode == RunMode::HANG_TEST) {
    if (stop || strcasecmp(raw_line, "x") == 0 || strcasecmp(raw_line, "off") == 0)
      enter_off("suspended policy test aborted");
    else if (g_panel_walk && strncmp(raw_line, "panel ", 6) == 0)
      handle_panel(raw_line + 6);
    return;
  }
  if (strncmp(raw_line, "panel ", 6) == 0) {
    handle_panel(raw_line + 6);
    return;
  }
  if (g_mode == RunMode::PANEL) {
    if (strcasecmp(raw_line, "x") == 0 || strcasecmp(raw_line, "off") == 0 || stop)
      enter_off("panel stopped");
    else
      Serial.println("[PANEL] INVALID");
    return;
  }
  if (g_mode == RunMode::CROUCH_TEST && stop) {
    enter_off("crouch test aborted");
  } else if (stop) {
    enter_stop("user command");
  } else if (strcasecmp(raw_line, "x") == 0 || strcasecmp(raw_line, "off") == 0) {
    enter_off("user command");
  } else if (strcasecmp(raw_line, "help") == 0 || strcmp(raw_line, "?") == 0) {
    print_help();
  } else if (g_mode == RunMode::CROUCH_TEST) {
    Serial.println("[BLOCKED] crouch test active. Send 'x' or 's' to detach.");
  } else if (strncasecmp(raw_line, "crouch", 6) == 0 &&
             (raw_line[6] == '\0' || raw_line[6] == ' ' || raw_line[6] == '\t')) {
    start_crouch_test(raw_line + 6);
  } else if (strcasecmp(raw_line, "zero") == 0) {
    g_imu.yaw_zero_rad = g_imu.yaw_abs_rad;
    g_imu.yaw_rel_rad = 0.0f;
    Serial.println("[IMU] Yaw heading zeroed.");
  } else if (strcasecmp(raw_line, "imu") == 0) {
    enter_off("IMU telemetry requested");
    g_mode = RunMode::IMU_TEST;
    Serial.println("[MODE] -> IMU telemetry (5 Hz), servos detached. Send 'x' to exit.");
  } else if (strncasecmp(raw_line, "bench", 5) == 0) {
    int ch = -1;
    float delta = 0.0f;
    if (sscanf(raw_line + 5, "%d %f", &ch, &delta) != 2 || ch < 0 || ch >= kActDim) {
      Serial.println("[ERR] Usage: bench <ch 0..4> <delta_us>  (example: bench 0 +80)");
      return;
    }
    float lim = (ch == 4) ? kBenchMaxHipDeltaUs : kBenchMaxLegDeltaUs;
    delta = clamp_f32(delta, -lim, lim);
    g_bench_ch = ch;
    g_bench_delta_us = delta;
    g_mode = RunMode::BENCH;
    Serial.printf("[MODE] -> BENCH ch %d (%s, GPIO %d) sim_delta=%+.1f us -> target_hw=%.1f us\n",
                  ch, kServoCal[ch].name, kServoCal[ch].gpio_pin,
                  delta, sim_to_hw_pwm(ch, kSimCenterUs + delta));
  } else if (strcmp(raw_line, "hang-test CONFIRMED") == 0) {
    const uint32_t now_ms = millis();
    if (!start_hang_test(now_ms, false)) {
      Serial.println("[BLOCKED] hang-test requires OFF, passing self-test, fresh IMU and upright torso");
      return;
    }
    Serial.println("[MODE] -> HANG_TEST (staged neutral, then 3 s policy; x to detach)");
  } else if (strcasecmp(raw_line, "hang") == 0) {
#if !CALIBRATION_VERIFIED
    Serial.println("[BLOCKED] `hang` disabled because CALIBRATION_VERIFIED == 0.");
    Serial.println("          Complete the bench checklist in README.md, then set");
    Serial.println("          `#define CALIBRATION_VERIFIED 1` in include/robot_calibration.h.");
#else
    if (!imu_is_fresh(millis())) {
      Serial.println("[BLOCKED] IMU not ready or timed out. Run `imu` first.");
      return;
    }
    if (!stance_targets_reached()) {
      Serial.println("[BLOCKED] Reach the default pre-bent stance with 's' before hang.");
      return;
    }
    g_imu.yaw_zero_rad = g_imu.yaw_abs_rad;
    reset_rl_internal_state();
    g_mode = RunMode::HANG_RL;
    Serial.println("[MODE] -> HANG_RL (50 Hz suspended RL, tilt cutoff warning-only). Send 's' to abort!");
#endif
  } else if (strcasecmp(raw_line, "walk") == 0) {
#if !(CALIBRATION_VERIFIED && ALLOW_GROUND_WALK)
    Serial.println("[BLOCKED] `walk` disabled by safety interlock.");
    Serial.println("          Requires CALIBRATION_VERIFIED=1 AND ALLOW_GROUND_WALK=1 in include/robot_calibration.h.");
    Serial.println("          Always use an overhead safety tether when testing on ground!");
#else
    if (!imu_is_fresh(millis())) {
      Serial.println("[BLOCKED] IMU not ready or timed out.");
      return;
    }
    if (!stance_targets_reached()) {
      Serial.println("[BLOCKED] Reach the default pre-bent stance with 's' before walk.");
      return;
    }
    if (g_imu.tilt_deg > 10.0f) {
      Serial.printf("[BLOCKED] Stand robot upright before `walk` (current tilt=%.1f deg > 10 deg).\n",
                    g_imu.tilt_deg);
      return;
    }
    g_imu.yaw_zero_rad = g_imu.yaw_abs_rad;
    reset_rl_internal_state();
    g_mode = RunMode::WALK_RL;
    Serial.printf("[MODE] -> WALK_RL (50 Hz ground RL, hard tilt cutoff %.1f deg). Send 's' to abort!\n",
                  kMaxSafeTiltDeg);
#endif
  } else {
    Serial.printf("[ERR] Unknown command: '%s'. Type 'help'.\n", raw_line);
  }
}

void poll_serial() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == ' ' && g_cmd_len == 0 && g_mode == RunMode::HANG_TEST) {
      enter_off("suspended policy test aborted");
      continue;
    }
    // Spacebar acts as instant panic stop without waiting for newline
    if (c == ' ' && g_cmd_len == 0 && (g_mode == RunMode::HANG_RL || g_mode == RunMode::WALK_RL)) {
      enter_stop("instant spacebar panic stop");
      continue;
    }
    if (c == '\r' || c == '\n') {
      if (g_cmd_overflow) {
        Serial.println("[ERR] Serial command too long; discarded.");
      } else if (g_cmd_len > 0) {
        g_cmd_buf[g_cmd_len] = '\0';
        handle_command(g_cmd_buf);
      }
      g_cmd_len = 0;
      g_cmd_overflow = false;
    } else if (g_cmd_len + 1 < sizeof(g_cmd_buf)) {
      g_cmd_buf[g_cmd_len++] = c;
    } else {
      g_cmd_overflow = true;
    }
  }
}

void poll_phone() {
  static uint32_t last_link = 0;
  const uint32_t link = phone_ble::link_id();
  if (link != last_link) {
    if (g_phone_owns_panel) enter_off("Bluetooth link changed");
    last_link = link;
    g_phone_notice = PhoneNotice::NONE;
  }

  phone_ble::Command command;
  for (int count = 0; count < 4 && phone_ble::receive(command); ++count) {
    if (!(link & 1u) || command.link != link || phone_ble::link_id() != link) continue;
    if (command.opcode == 'A' && g_mode == RunMode::OFF) {
      handle_panel("open");
      g_phone_notice = PhoneNotice::NONE;
      g_phone_owns_panel = true;
    } else if (g_phone_owns_panel) {
      switch (command.opcode) {
        case 'P': handle_panel("ping"); break;
        case 'S': handle_panel("stand"); break;
        case 'H': handle_panel("finish"); break;
        case 'X': enter_off("phone stop"); break;
        case 'D':
          if (g_mode == RunMode::HANG_TEST && g_panel_original_walk &&
              (command.value >> 4) <= 14 && (command.value & 15) <= 14) {
            g_original_drive = (command.value >> 4) - 7;
            g_original_turn = (command.value & 15) - 7;
          }
          break;
        case 'L':
          if (g_mode == RunMode::PANEL &&
              (command.value == 0 || command.value == kHangTestMaxTiltDeg)) {
            handle_panel(command.value == 0 ? "walk-lift no-tilt" : "walk-lift");
            if (g_phone_owns_panel)
              g_phone_notice = g_mode == RunMode::HANG_TEST ? PhoneNotice::NONE : PhoneNotice::BLOCKED;
          }
          break;
        case 'W':
        case 'K':
          if (g_mode == RunMode::PANEL && command.value >= kHangTestMaxTiltDeg &&
              command.value <= kPanelWalkMaxTiltDeg) {
            char args[20];
            snprintf(args, sizeof(args), "%s %u", command.opcode == 'K' ? "walk-original" : "walk",
                     static_cast<unsigned>(command.value));
            handle_panel(args);
            if (g_phone_owns_panel)
              g_phone_notice = g_mode == RunMode::HANG_TEST ? PhoneNotice::NONE : PhoneNotice::BLOCKED;
          }
          break;
      }
    }
  }
}

void log_phone(uint32_t now_ms) {
  if (!(phone_ble::link_id() & 1u)) return;
  uint8_t state = g_mode == RunMode::OFF ? 0 : 6;
  if (g_phone_owns_panel) {
    if (g_mode == RunMode::HANG_TEST) state = g_hang_test_policy_start_ms == 0 ? 2 : 3;
    else if (g_panel_frozen) state = 4;
    else state = g_panel_stance_hold ? 5 : 1;
  }
  const bool pose = g_imu.quat_valid && now_ms - g_imu.last_quat_ms <= 250;
  const bool gyro = g_imu.gyro_valid && now_ms - g_imu.last_gyro_ms <= 250;
  constexpr uint8_t kLiftTrialSupported = 1u << 2;
  constexpr uint8_t kLiftTrialNoTiltSupported = 1u << 3;
  constexpr uint8_t kOriginalGaitSupported = 1u << 4;
  const bool original = g_phone_owns_panel && g_mode == RunMode::HANG_TEST && g_panel_original_walk;
  uint8_t data[20] = {1, state, static_cast<uint8_t>(pose | (gyro << 1) | kLiftTrialSupported |
                      kLiftTrialNoTiltSupported | kOriginalGaitSupported | (original << 5)), g_active_servo_mask,
                      static_cast<uint8_t>(g_phone_notice), static_cast<uint8_t>(g_panel_walk_tilt_deg)};
  const float angles[] = {
    atan2f(g_imu.g_body[1], -g_imu.g_body[2]) * kRadToDeg,
    atan2f(g_imu.g_body[0], hypotf(g_imu.g_body[1], g_imu.g_body[2])) * kRadToDeg,
    g_imu.yaw_rel_rad * kRadToDeg, g_imu.tilt_deg,
    g_imu.gyro_body[0] * kRadToDeg, g_imu.gyro_body[1] * kRadToDeg, g_imu.gyro_body[2] * kRadToDeg,
  };
  for (int i = 0; i < 7; ++i) {
    const auto centi = std::isfinite(angles[i]) ? lroundf(clamp_f32(angles[i] * 100, -32768, 32767)) : 0;
    const uint16_t value = static_cast<uint16_t>(centi);
    data[6 + 2*i] = value & 0xff;
    data[7 + 2*i] = value >> 8;
  }
  phone_ble::notify(data);
}

void log_telemetry(uint32_t now_ms) {
  if (now_ms - g_last_log_ms < 200u) return;  // 5 Hz logging
  g_last_log_ms = now_ms;
  log_phone(now_ms);

  if (g_mode == RunMode::PANEL || (g_mode == RunMode::HANG_TEST && g_panel_walk)) {
    const long aq = g_imu.quat_valid ? static_cast<long>(now_ms - g_imu.last_quat_ms) : -1;
    const long ag = g_imu.gyro_valid ? static_cast<long>(now_ms - g_imu.last_gyro_ms) : -1;
    Serial.printf("[PANEL] DATA %u %.0f %.0f %.0f %.0f %.0f %ld %ld %.5f %.5f %.5f %.2f %.2f %.3f %.3f %.3f\n",
                  g_active_servo_mask, g_rl.hw_pwm_us[0], g_rl.hw_pwm_us[1], g_rl.hw_pwm_us[2],
                  g_rl.hw_pwm_us[3], g_rl.hw_pwm_us[4], aq, ag, g_imu.g_body[0], g_imu.g_body[1],
                  g_imu.g_body[2], g_imu.yaw_rel_rad * kRadToDeg, g_imu.tilt_deg,
                  g_imu.gyro_body[0], g_imu.gyro_body[1], g_imu.gyro_body[2]);
    return;
  }
  if (g_mode == RunMode::IMU_TEST) {
    uint32_t age_q = g_imu.quat_valid ? (now_ms - g_imu.last_quat_ms) : 9999u;
    uint32_t age_g = g_imu.gyro_valid ? (now_ms - g_imu.last_gyro_ms) : 9999u;
    Serial.printf("[IMU] g=[%+.3f,%+.3f,%+.3f] w=[%+.2f,%+.2f,%+.2f] yaw=%+6.1fdeg tilt=%5.1fdeg age=(%u,%u)ms\n",
                  g_imu.g_body[0], g_imu.g_body[1], g_imu.g_body[2],
                  g_imu.gyro_body[0], g_imu.gyro_body[1], g_imu.gyro_body[2],
                  g_imu.yaw_rel_rad * kRadToDeg, g_imu.tilt_deg, age_q, age_g);
  } else if (g_mode == RunMode::HANG_TEST) {
    Serial.printf("[HANG_TEST] step=%4u infer=%4uus tilt=%4.1fdeg yaw=%+5.1fdeg pwm=[%.0f,%.0f,%.0f,%.0f,%.0f] imu=%luus policy=%luus\n",
                  g_rl.step_count, g_rl.last_infer_us, g_imu.tilt_deg, g_imu.yaw_rel_rad * kRadToDeg,
                  g_rl.hw_pwm_us[0], g_rl.hw_pwm_us[1], g_rl.hw_pwm_us[2],
                  g_rl.hw_pwm_us[3], g_rl.hw_pwm_us[4],
                  static_cast<unsigned long>(g_rl.last_imu_poll_us),
                  static_cast<unsigned long>(g_rl.last_policy_step_us));
  } else if (g_mode == RunMode::HANG_RL || g_mode == RunMode::WALK_RL) {
    Serial.printf("[%s] step=%4u infer=%4uus tilt=%4.1fdeg yaw=%+5.1fdeg pwm=[%.0f,%.0f,%.0f,%.0f,%.0f]%s\n",
                  mode_name(g_mode), g_rl.step_count, g_rl.last_infer_us,
                  g_imu.tilt_deg, g_imu.yaw_rel_rad * kRadToDeg,
                  g_rl.hw_pwm_us[0], g_rl.hw_pwm_us[1], g_rl.hw_pwm_us[2],
                  g_rl.hw_pwm_us[3], g_rl.hw_pwm_us[4],
                  (g_mode == RunMode::HANG_RL && g_imu.tilt_deg > kMaxSafeTiltDeg) ? " [TILT>LIM]" : "");
  }
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(300);

  // 1. Run deterministic MLP policy self-test
  float selftest_err = 0.0f;
  g_selftest_ok = run_policy_selftest(&selftest_err);
  Serial.printf("[SELFTEST] %s (max_abs_err=%.2e, params=%u)\n",
                g_selftest_ok ? "PASS" : "FAIL", selftest_err, kTotalParams);

  // 2. Initialize the IMU and confirm real samples before reporting readiness.
  initialize_imu();

  // 3. Allocate timers for explicit actuator modes.
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  enter_off("startup");
  phone_ble::begin();
  g_last_ctrl_ms = millis();
  g_last_log_ms = millis();

  print_help();
}

void loop() {
  uint32_t now_ms = millis();
  poll_serial();
  poll_phone();
  const uint32_t poll_start_us = micros();
  poll_imu(now_ms);
  const uint32_t poll_us = micros() - poll_start_us;
  now_ms = millis();

  if (now_ms - g_last_ctrl_ms < kControlPeriodMs) {
    return;
  }
  g_last_ctrl_ms += kControlPeriodMs;
  if (now_ms - g_last_ctrl_ms > 100u) {
    // Prevent catch-up burst after long stall
    g_last_ctrl_ms = now_ms;
  }

  switch (g_mode) {
    case RunMode::OFF:
    case RunMode::IMU_TEST:
      // Servos detached
      break;

    case RunMode::STOP: {
      float neutral[kActDim];
      for (int i = 0; i < kActDim; ++i) {
        neutral[i] = kServoCal[i].center_us;
      }
      write_hw_pwm_slewed(neutral, 5.0f);
      break;
    }

    case RunMode::BENCH: {
      float target[kActDim];
      for (int i = 0; i < kActDim; ++i) {
        float sim_us = (i == g_bench_ch) ? (kSimCenterUs + g_bench_delta_us) : kSimCenterUs;
        target[i] = sim_to_hw_pwm(i, sim_us);
      }
      write_hw_pwm_slewed(target, 5.0f);
      break;
    }

    case RunMode::PANEL:
      if (now_ms - g_panel_heartbeat_ms >= kPanelTimeoutMs) {
        enter_off("panel heartbeat expired");
      } else if (g_panel_frozen) {
        if (!imu_is_fresh(now_ms)) enter_off("held walk pose IMU invalid or stale");
        else if (g_imu.tilt_deg > g_panel_walk_tilt_deg) enter_off("held walk pose tilt limit");
        // Keep LEDC driving the last values without sending new targets.
      } else if (g_panel_stance_hold) {
        if (!imu_is_fresh(now_ms) || g_imu.tilt_deg > kHangTestMaxTiltDeg)
          enter_off("default stance stopped by IMU");
        else if (stage_stance_outputs(now_ms, g_panel_last_attach_ms))
          write_hw_pwm_slewed(g_panel_us, kStanceSlewUs, g_panel_mask);
      } else {
        write_hw_pwm_slewed(g_panel_us, 2.0f, g_panel_mask);
      }
      break;

    case RunMode::CROUCH_TEST:
      step_crouch_test(millis());
      break;

    case RunMode::HANG_TEST:
      g_rl.last_imu_poll_us = poll_us;
      step_hang_test(now_ms);
      break;

    case RunMode::HANG_RL:
      step_rl_policy(now_ms, /*enforce_tilt_cutoff=*/false);
      break;

    case RunMode::WALK_RL:
      step_rl_policy(now_ms, /*enforce_tilt_cutoff=*/true);
      break;
  }

  log_telemetry(now_ms);
}
