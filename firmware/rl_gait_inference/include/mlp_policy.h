#pragma once
// Zero-allocation pure C++17 MLP policy inference for ESP32 (19 -> 128 -> 128 -> 5, Tanh).

#include <cmath>
#include "policy_weights.h"

namespace biped_rl {

inline float clamp_f32(float v, float lo, float hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Forward pass matching Stable-Baselines3 MlpPolicy(net_arch=[128, 128], activation=Tanh)
// Returns false if any input or output is non-finite (NaN / Inf).
inline bool eval_policy(const float obs[kObsDim], float action_out[kActDim]) {
  for (int i = 0; i < kObsDim; ++i) {
    if (!std::isfinite(obs[i])) {
      return false;
    }
  }

  float h1[kHidden1Dim];
  for (int o = 0; o < kHidden1Dim; ++o) {
    float acc = kFc0Bias[o];
    const float* row = &kFc0Weight[o * kObsDim];
    for (int i = 0; i < kObsDim; ++i) {
      acc += row[i] * obs[i];
    }
    h1[o] = tanhf(acc);
  }

  float h2[kHidden2Dim];
  for (int o = 0; o < kHidden2Dim; ++o) {
    float acc = kFc1Bias[o];
    const float* row = &kFc1Weight[o * kHidden1Dim];
    for (int i = 0; i < kHidden1Dim; ++i) {
      acc += row[i] * h1[i];
    }
    h2[o] = tanhf(acc);
  }

  for (int o = 0; o < kActDim; ++o) {
    float acc = kActionBias[o];
    const float* row = &kActionWeight[o * kHidden2Dim];
    for (int i = 0; i < kHidden2Dim; ++i) {
      acc += row[i] * h2[i];
    }
    if (!std::isfinite(acc)) {
      return false;
    }
    action_out[o] = clamp_f32(acc, -1.0f, 1.0f);
  }
  return true;
}

// Boot-time deterministic numerical check against exported SB3 reference output.
inline bool run_policy_selftest(float* max_abs_err_out = nullptr) {
  float pred[kActDim] = {0.0f};
  if (!eval_policy(kPolicySelfTestObs, pred)) {
    if (max_abs_err_out) *max_abs_err_out = 999.0f;
    return false;
  }
  float max_err = 0.0f;
  for (int i = 0; i < kActDim; ++i) {
    float err = fabsf(pred[i] - kPolicySelfTestExpected[i]);
    if (err > max_err) max_err = err;
  }
  if (max_abs_err_out) *max_abs_err_out = max_err;
  return max_err < 1.0e-5f;
}

}  // namespace biped_rl
