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
// Poll at 400 kHz: SparkFun 1.0.6 can time out and reset the sensor when
// waiting for INT before sending its report-enable commands.
static constexpr int kBno08xIntPin = -1;     // INT may stay wired to GPIO19.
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
// Verification using `imu` command (body frame: +X Forward, +Y Left, +Z Up):
//   - Standing upright   : g_body ~ [ 0.00,  0.00, -1.00], tilt ~ 0 deg
//   - Pitch FORWARD  10d : g_body.x > 0 (+0.17), gyro_body.y > 0 while pitching forward
//   - Pitch BACKWARD 10d : g_body.x < 0 (-0.17), gyro_body.y < 0 while pitching backward
//   - Roll  LEFT dn  10d : g_body.y > 0 (+0.17), gyro_body.x < 0 while rolling left
//   - Roll  RIGHT dn 10d : g_body.y < 0 (-0.17), gyro_body.x > 0 while rolling right
//   - Yaw   LEFT     30d : yaw_deg > 0 (+30 deg), gyro_body.z > 0 while turning left
// R10 installation: forward tilt raises IMU Y; left tilt lowers IMU X.
static constexpr float kImuToBody[3][3] = {
    { 0.0f,  1.0f,  0.0f },
    {-1.0f,  0.0f,  0.0f },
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
//    NOTE ON DEFAULT GPIO MAPPING [14, 27, 13, 12, 26]:
//    - In upstream XRobots Robot003.ino / kinematics.ino (and firmware/src/main.cpp),
//      the comments beside attach(12) and attach(27) swapped left/right, whereas the
//      actual kinematics() control code drives:
//        leg 2 (left)  : servo3 (GPIO 14, upper), servo4 (GPIO 27, lower)
//        leg 1 (right) : servo1 (GPIO 13, upper), servo2 (GPIO 12, lower)
//        rotation axis : servo5 (GPIO 26)
//    - Final GPIO pins MUST still be confirmed channel-by-channel on hardware (`bench`).
//    - GPIO 12 is an ESP32 boot strapping pin (MTDI); verify power-on boot behavior!
// ============================================================================
struct ServoChannelCal {
  const char* name;
  int gpio_pin;       // Physical ESP32 GPIO pin
  float center_us;    // Physical pulse width (us) for the pre-bent gait reference pose
  float dir_sign;     // +1.0f or -1.0f so +delta_us matches MuJoCo physical direction
  float min_us;       // Hard mechanical lower clamp (us)
  float max_us;       // Hard mechanical upper clamp (us)
  float rl_amp_us;    // RL action=+-1.0 amplitude (us), matches MuJoCo base_amp_us
  float rl_slew_us;   // Max pulse change per 20 ms tick (us), matches MuJoCo base_slew_us
};

// Suspended R10 sign test: increasing PWM on either knee moves its foot
// opposite to increasing the corresponding simulated servo command.
static constexpr ServoChannelCal kServoCal[5] = {
    // name        pin  center_us  dir_sign  min_us   max_us   rl_amp_us  rl_slew_us
    {"L0_upper",   14,  1346.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 0: Left upper  (upstream servo3)
    {"L0_knee",    27,  1367.0f,   -1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 1: Left lower  (upstream servo4)
    {"L1_upper",   13,  1669.0f,   +1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 2: Right upper (upstream servo1)
    {"L1_knee",    12,  1647.0f,   -1.0f,   1200.0f, 1800.0f,  155.0f,    5.0f},  // ch 3: Right lower (upstream servo2; CHECK GPIO12!)
    {"hip_yaw",    26,  1500.0f,   +1.0f,   1420.0f, 1580.0f,   25.0f,    5.0f},  // ch 4: Central hip (upstream servo5)
};

// ============================================================================
// 4. SERVO KINEMATIC MODEL CONSTANTS (must match simulation/theoretical_servo.py)
//    Used to compute obs[12..16] (internal rate-limited servo target offset in rad)
// ============================================================================
// Engage at the known straight setup pulse before slewing to the gait pose.
static constexpr float kServoAttachUs = 1500.0f;
static constexpr float kSimCenterUs = 1500.0f;
static constexpr float kSimSpanUs = 2000.0f;  // 500..2500 us full PWM span
// Teammate-reported nominal servo travel: 270 deg across 500..2500 us (~7.41 us/deg).
// Still verify actual delta_us -> deg near neutral after assembly to calibrate rl_amp_us!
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
