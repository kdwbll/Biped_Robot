#pragma once

#include <math.h>
#include <stdint.h>

#include "robot_calibration.h"

namespace biped_rl {

// Foot trajectory and two-link IK adapted from XRobots/YouCanBuildBiPed,
// Code/Robot003. Copyright (c) 2026 James Bruton, MIT License (upstream/LICENSE).
// Physical PWM is relative to the measured R10 pre-bent posture.
class OriginalGait {
 public:
  void reset(uint32_t now) {
    next_leg_ = 1;  // Robot003 starts on the right.
    last_step_ms_ = now;
    for (auto& leg : legs_) {
      leg = Leg{};
      leg.stage_ms = now;
    }
  }

  void step(uint32_t now, float pitch_deg, int drive, int turn, float pwm[5]) {
    const float pitch = fabsf(pitch_deg);
    const uint32_t step_ms = static_cast<uint32_t>(clamp(240.0f + 3.0f * pitch, 240.0f, 260.0f));
    const uint32_t phase_ms = static_cast<uint32_t>(clamp(150.0f - pitch, 130.0f, 150.0f));
    if (now - last_step_ms_ >= step_ms) {
      legs_[next_leg_].triggered = true;
      next_leg_ ^= 1;
      last_step_ms_ = now;
    }

    const float stride_mm = drive * (16.0f / 7.0f);
    const float turning_us = turn * (25.0f / 7.0f);
    for (int i = 0; i < 2; ++i) {
      Leg& leg = legs_[i];
      Pose foot = interpolate(leg, now);
      if (now - leg.stage_ms >= phase_ms && (leg.stage != 0 || leg.triggered)) {
        leg.from = foot;
        leg.stage_ms = now;
        leg.duration_ms = phase_ms;
        switch (leg.stage) {
          case 0:
            leg.to.z_mm = kShortMm;
            leg.triggered = false;
            break;
          case 1:
            leg.to.x_mm = -stride_mm;
            leg.to.turn_us = turning_us;
            break;
          case 2:
            leg.to.z_mm = kLongMm;
            break;
          case 3:
            leg.to.x_mm = stride_mm;
            leg.to.turn_us = -turning_us;
            break;
        }
        leg.stage = (leg.stage + 1) % 4;
      }
      foot.x_mm += stride_mm * 0.25f;
      if (drive == 0) foot.x_mm = 0.0f;
      solve_leg(i, foot.x_mm, foot.z_mm, pwm);
      // Robot003 solves right then left; the left phase owns the final
      // shared gear command. No deflection is commanded with centered steering.
      if (i == 0) pwm[4] = kServoCal[4].center_us + (turn == 0 ? 0.0f : foot.turn_us);
    }
  }

  static void solve_leg(int leg, float x_mm, float z_mm, float pwm[5]) {
    constexpr float kDiameterMm = 170.0f;  // Two links of 85 mm.
    constexpr float kUsPerRad = 7.0f * 180.0f / 3.14159265358979323846f;
    const float extension = clamp(hypotf(x_mm, z_mm) / kDiameterMm, 0.0f, 1.0f);
    const float bend_us = (asinf(extension) - asinf(kLongMm / kDiameterMm)) * kUsPerRad;
    const float swing_us = atan2f(x_mm, z_mm) * kUsPerRad;
    const float mirror = leg == 0 ? 1.0f : -1.0f;
    const int upper = leg * 2;
    pwm[upper] = kServoCal[upper].center_us + mirror * (bend_us + swing_us);
    pwm[upper + 1] = kServoCal[upper + 1].center_us + mirror * (bend_us - swing_us);
  }

 private:
  static constexpr float kLongMm = 150.0f;
  static constexpr float kShortMm = 140.0f;

  struct Pose {
    float x_mm = 0.0f;
    float z_mm = kLongMm;
    float turn_us = 0.0f;
  };

  struct Leg {
    Pose from;
    Pose to;
    uint32_t stage_ms = 0;
    uint32_t duration_ms = 1;
    int stage = 0;
    bool triggered = false;
  };

  static float clamp(float value, float low, float high) {
    return fminf(high, fmaxf(low, value));
  }

  static Pose interpolate(const Leg& leg, uint32_t now) {
    const float weight = clamp(static_cast<float>(now - leg.stage_ms) / leg.duration_ms, 0.0f, 1.0f);
    Pose pose;
    pose.x_mm = leg.from.x_mm + (leg.to.x_mm - leg.from.x_mm) * weight;
    pose.z_mm = leg.from.z_mm + (leg.to.z_mm - leg.from.z_mm) * weight;
    pose.turn_us = leg.from.turn_us + (leg.to.turn_us - leg.from.turn_us) * weight;
    return pose;
  }

  Leg legs_[2];
  uint32_t last_step_ms_ = 0;
  int next_leg_ = 1;
};

}  // namespace biped_rl
