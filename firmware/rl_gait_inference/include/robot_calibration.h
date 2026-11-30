#pragma once
// Hardware calibration & safety configuration for ESP32 RL Gait Inference.
//
// IMPORTANT:
// 1. Keep CALIBRATION_VERIFIED = 0 until every servo pin, center_us, dir_sign,
//    mechanical limit, and IMU mounting matrix (kImuToBody) has been verified
//    using the Serial Monitor (`imu` and `bench <ch> <delta_us>` commands).
// 2. Keep ALLOW_GROUND_WALK = 0 until suspended bench testing (`hang`) succeeds
//    smoothly without mechanical interference, brownouts, or reversed reactions.

#include <stdint.h>

namespace biped_rl {

// ============================================================================
// 1. SAFETY INTERLOCKS (must be explicitly flipped after bench verification)
// ============================================================================
#ifndef CALIBRATION_VERIFIED
#define CALIBRATION_VERIFIED 0  // Set to 1 ONLY after completing bench calibration checklist
#endif
#ifndef ALLOW_GROUND_WALK
#define ALLOW_GROUND_WALK    0  // Set to 1 ONLY after passing suspended `hang` test (with safety tether!)
#endif

// ============================================================================
// 2. BNO08x IMU WIRING & ORIENTATION MATRIX
//    Default pins match firmware/src/main.cpp
// ============================================================================
static constexpr int kI2cSdaPin = 21;
static constexpr int kI2cSclPin = 22;
static constexpr uint8_t kBno08xAddr = 0x4B;  // 0x4B (default) or 0x4A
static constexpr int kBno08xIntPin = 19;      // Set to -1 if INT pin is not wired
static constexpr int kBno08xRstPin = 18;      // Set to -1 if RST pin is not wired

// 1 = Game Rotation Vector (accel + gyro, NO magnetometer -> immune to indoor motor/desk magnet drift)
// 0 = 9-DOF Rotation Vector (accel + gyro + mag)
#ifndef USE_GAME_ROTATION_VECTOR
#define USE_GAME_ROTATION_VECTOR 1
#endif

// 3x3 orthogonal rotation matrix M (det(M) = +1) mapping IMU sensor frame -> Robot body frame:
//   v_body = M * v_imu
// Robot body frame (MUST match MuJoCo simulation):
//   +X = Forward (nose),  +Y = Left,  +Z = Up
// Verification using `imu` command:
//   - Standing upright   : g_body ~ [ 0.00,  0.00, -1.00], tilt ~ 0 deg
//   - Lean nose FORWARD  : g_body.x > 0 (e.g. +0.17 at 10 deg), gyro_body.y > 0 while pitching forward
//   - Lean RIGHT side dn : g_body.y < 0 (e.g. -0.17 at 10 deg), gyro_body.x > 0 while rolling right
//   - Turn nose LEFT     : yaw_deg increases (+), gyro_body.z > 0 while turning left
static constexpr float kImuToBody[3][3] = {
    { 1.0f,  0.0f,  0.0f },
    { 0.0f,  1.0f,  0.0f },
    { 0.0f,  0.0f,  1.0f },
};

// ============================================================================
// 3. SERVO CHANNEL CALIBRATION TABLE (ORDER MUST MATCH RL ACTION[0..4]!)
//    RL channel order in MuJoCo:
//      ch 0: L0_upper (Left upper leg servo)
//      ch 1: L0_knee  (Left lower/knee servo)
//      ch 2: L1_upper (Right upper leg servo)
//      ch 3: L1_knee  (Right lower/knee servo)
//      ch 4: hip      (Central yaw/rotation servo)
//
//    WARNING:
//    - Original firmware/src/main.cpp had conflicting left/right comments on GPIO 12 & 27,
//      and mapped servo1/2 to right leg while RL maps ch 0/1 to left leg!
//    - GPIO 12 is an ESP32 boot strapping pin (MTDI); verify your actual PCB/breadboard wiring!
// ============================================================================
struct ServoChannelCal {
  const char* name;
  int gpio_pin;       // Physical ESP32 GPIO pin
  float center_us;    // Pulse width (us) for symmetric straight-standing neutral pose
  float dir_sign;     // +1.0f or -1.0f so +delta_us matches MuJoCo physical direction
  float min_us;       // Hard mechanical lower clamp (us)
  float max_us;       // Hard mechanical upper clamp (us)
  float rl_amp_us;    // RL action=+-1.0 amplitude (us), matches MuJoCo base_amp_us
  float rl_slew_us;   // Max pulse change per 20 ms tick (us), matches MuJoCo base_slew_us
};

static constexpr ServoChannelCal kServoCal[5] = {
    // name        pin  center_us  dir_sign  min_us   max_us   rl_amp_us  rl_slew_us
    {"L0_upper",   14,  1500.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 0: Left upper
    {"L0_knee",    12,  1500.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 1: Left lower (CHECK GPIO12!)
    {"L1_upper",   13,  1500.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 2: Right upper
    {"L1_knee",    27,  1500.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 3: Right lower
    {"hip_yaw",    26,  1500.0f,   +1.0f,   1420.0f, 1580.0f,   25.0f,    5.0f},  // ch 4: Central hip rotation
};

// ============================================================================
// 4. SERVO KINEMATIC MODEL CONSTANTS (must match simulation/theoretical_servo.py)
//    Used to compute obs[12..16] (internal rate-limited servo target offset in rad)
// ============================================================================
static constexpr float kSimCenterUs = 1500.0f;
static constexpr float kSimSpanUs = 2000.0f;  // 500..2500 us full PWM span
// NOTE: Simulation assumes 270 deg full travel across 500..2500 us.
// If your real servos are 180 deg, verify with `bench` and retrain/re-export the RL policy!
static constexpr float kServoTravelRad = 270.0f * (3.14159265358979323846f / 180.0f);
static constexpr float kServoNoLoadSpeedRadS = (60.0f * (3.14159265358979323846f / 180.0f)) / 0.26f;

// ============================================================================
// 5. TIMING & HARD SAFETY WATCHDOG PARAMETERS
// ============================================================================
static constexpr uint32_t kControlPeriodMs = 20u;     // 50 Hz (matches MuJoCo control_dt = 0.02 s)
static constexpr float kControlDtSec = 0.02f;
static constexpr float kGaitPeriodSec = 1.4f;         // Matches MuJoCo gait_period_s = 1.4 s

// Aligned with MuJoCo termination (28.0 deg). Note: the exported r10_strict_alt_524k
// baseline reaches 26.19 deg peak tilt in nominal 8s/40s simulation, so setting this
// below 26.5 deg would false-trip during normal stepping. Tighten back toward 24-25 deg
// once a lower-tilt policy is trained and exported.
static constexpr float kMaxSafeTiltDeg = 28.0f;       // Hard cutoff in WALK_RL (matches MuJoCo 28 deg)
static constexpr uint32_t kImuTimeoutMs = 100u;       // Hard cutoff if IMU stalls > 100 ms
static constexpr float kBenchMaxLegDeltaUs = 150.0f;  // Max manual bench test offset for ch 0..3
static constexpr float kBenchMaxHipDeltaUs = 40.0f;   // Max manual bench test offset for ch 4 (protect gears!)

}  // namespace biped_rl
