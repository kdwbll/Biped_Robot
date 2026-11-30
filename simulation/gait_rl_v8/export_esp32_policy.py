"""Export an unpacked SB3 PPO biped gait policy to an ESP32 C++17 header and verify float32 parity.

Usage:
    python export_esp32_policy.py --checkpoint-dir <path/to/checkpoint> --out-header <path/to/policy_weights.h>
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch


OBS_DIM = 19
H1_DIM = 128
H2_DIM = 128
ACT_DIM = 5


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _pack_unpacked_checkpoint(ckpt_dir: Path, dst_zip: Path) -> None:
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for item in sorted(ckpt_dir.rglob("*")):
            if item.is_file():
                zf.write(item, item.relative_to(ckpt_dir).as_posix())


def _forward_f32(obs: np.ndarray, w0, b0, w1, b1, w2, b2) -> np.ndarray:
    x = obs.astype(np.float32, copy=False)
    h1 = np.tanh(x @ w0.T + b0)
    h2 = np.tanh(h1 @ w1.T + b1)
    y = h2 @ w2.T + b2
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _verify_sb3_parity(ckpt_dir: Path, weights: dict[str, np.ndarray], n_samples: int = 128) -> tuple[float, np.ndarray, np.ndarray]:
    from stable_baselines3 import PPO

    rng = np.random.default_rng(20261130)
    # Realistic observation distribution: unit gravity, gyro, yaw, prev_action, servo_targets, sin/cos phase
    obs_batch = np.zeros((n_samples, OBS_DIM), dtype=np.float32)
    g = rng.normal(size=(n_samples, 3)).astype(np.float32)
    g[:, 2] = -np.abs(g[:, 2]) - 0.5
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    obs_batch[:, 0:3] = g
    obs_batch[:, 3:6] = rng.uniform(-2.0, 2.0, size=(n_samples, 3)).astype(np.float32)
    obs_batch[:, 6] = rng.uniform(-0.6, 0.6, size=(n_samples,)).astype(np.float32)
    obs_batch[:, 7:12] = rng.uniform(-1.0, 1.0, size=(n_samples, 5)).astype(np.float32)
    obs_batch[:, 12:17] = rng.uniform(-0.4, 0.4, size=(n_samples, 5)).astype(np.float32)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples,))
    obs_batch[:, 17] = np.sin(phi).astype(np.float32)
    obs_batch[:, 18] = np.cos(phi).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        tmp_zip = Path(td) / "ckpt.zip"
        _pack_unpacked_checkpoint(ckpt_dir, tmp_zip)
        model = PPO.load(str(tmp_zip), device="cpu")
        sb3_actions = np.zeros((n_samples, ACT_DIM), dtype=np.float32)
        for i in range(n_samples):
            act, _ = model.predict(obs_batch[i], deterministic=True)
            sb3_actions[i] = np.asarray(act, dtype=np.float32)

    f32_actions = _forward_f32(
        obs_batch,
        weights["w0"],
        weights["b0"],
        weights["w1"],
        weights["b1"],
        weights["w2"],
        weights["b2"],
    )
    max_abs_err = float(np.max(np.abs(sb3_actions - f32_actions)))
    if max_abs_err >= 1e-5:
        raise RuntimeError(f"SB3 vs float32 MLP mismatch too large: {max_abs_err:.3e}")

    # Golden vector for ESP32 boot-time self-test (sample 0)
    return max_abs_err, obs_batch[0].copy(), sb3_actions[0].copy()


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Exact rotation matrix matching ESP32 C++ quat_to_rot_matrix (body/imu -> world)."""
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _verify_imu_math_parity() -> dict[str, float]:
    """Verify the C++ quaternion + IMU_TO_BODY formulas against MuJoCo's rot.T @ [0,0,-1] and atan2."""
    import mujoco

    rng = np.random.default_rng(42)
    # 4 valid right-handed 90-degree mounting rotations M (v_body = M @ v_imu)
    mounts = [
        np.eye(3, dtype=np.float32),
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),  # +90 deg Z
        np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32),  # 180 deg Z
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32),  # upside-down around X
    ]
    max_g_err = 0.0
    max_yaw_err = 0.0
    max_tilt_err = 0.0

    for M in mounts:
        assert abs(np.linalg.det(M) - 1.0) < 1e-6
        for _ in range(50):
            # Random torso quaternion q_wb (body -> world) in MuJoCo (w, x, y, z)
            q_wb = rng.normal(size=4)
            q_wb /= np.linalg.norm(q_wb)
            rot_wb_mj = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rot_wb_mj, q_wb)
            rot_wb_mj = rot_wb_mj.reshape(3, 3)

            # Reference observations from MuJoCo
            g_ref = rot_wb_mj.T @ np.array([0.0, 0.0, -1.0])
            yaw_ref = np.arctan2(rot_wb_mj[1, 0], rot_wb_mj[0, 0])
            tilt_ref = np.degrees(np.arccos(np.clip(rot_wb_mj[2, 2], -1.0, 1.0)))

            # Synthetic IMU quaternion q_wi corresponding to R_wi = R_wb @ M
            rot_wi = rot_wb_mj @ M.astype(np.float64)
            q_wi = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q_wi, rot_wi.reshape(-1))
            qw, qx, qy, qz = [np.float32(c) for c in q_wi]

            # Exact ESP32 C++ calculation: R_wi -> R_wb = R_wi @ M^T
            R_wi_f32 = _quat_to_rot(qw, qx, qy, qz)
            R_wb_f32 = R_wi_f32 @ M.T
            g_cpp = np.array([-R_wb_f32[2, 0], -R_wb_f32[2, 1], -R_wb_f32[2, 2]], dtype=np.float32)
            yaw_cpp = float(np.arctan2(R_wb_f32[1, 0], R_wb_f32[0, 0]))
            tilt_cpp = float(np.degrees(np.arccos(np.clip(-g_cpp[2], -1.0, 1.0))))

            # Wrap yaw diff into [-pi, pi]
            dyaw = (yaw_cpp - yaw_ref + np.pi) % (2.0 * np.pi) - np.pi
            max_g_err = max(max_g_err, float(np.max(np.abs(g_cpp - g_ref))))
            max_yaw_err = max(max_yaw_err, abs(dyaw))
            max_tilt_err = max(max_tilt_err, abs(tilt_cpp - tilt_ref))

    if max_g_err >= 1e-5 or max_yaw_err >= 1e-4 or max_tilt_err >= 1e-2:
        raise RuntimeError(
            f"IMU math parity failed: g={max_g_err:.2e}, yaw={max_yaw_err:.2e}, tilt={max_tilt_err:.2e}"
        )
    return {
        "max_g_err": max_g_err,
        "max_yaw_err_rad": max_yaw_err,
        "max_tilt_err_deg": max_tilt_err,
    }


def _fmt_array(name: str, arr: np.ndarray, cols: int = 8) -> str:
    flat = arr.astype(np.float32).reshape(-1)
    lines = [f"static const float {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, cols):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + cols])
        comma = "," if (i + cols) < flat.size else ""
        lines.append(f"  {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def export_policy(checkpoint_dir: Path, out_header: Path, model_label: str | None = None) -> dict:
    ckpt_dir = checkpoint_dir.resolve()
    policy_pth = ckpt_dir / "policy.pth"
    if not policy_pth.is_file():
        raise FileNotFoundError(f"policy.pth not found in {ckpt_dir}")

    sd = torch.load(policy_pth, map_location="cpu", weights_only=True)
    expected = {
        "w0": ("mlp_extractor.policy_net.0.weight", (H1_DIM, OBS_DIM)),
        "b0": ("mlp_extractor.policy_net.0.bias", (H1_DIM,)),
        "w1": ("mlp_extractor.policy_net.2.weight", (H2_DIM, H1_DIM)),
        "b1": ("mlp_extractor.policy_net.2.bias", (H2_DIM,)),
        "w2": ("action_net.weight", (ACT_DIM, H2_DIM)),
        "b2": ("action_net.bias", (ACT_DIM,)),
    }
    weights: dict[str, np.ndarray] = {}
    total_params = 0
    for short_name, (key, shape) in expected.items():
        if key not in sd:
            raise KeyError(f"Missing tensor {key} in {policy_pth}")
        arr = sd[key].detach().cpu().numpy().astype(np.float32)
        if tuple(arr.shape) != shape:
            raise ValueError(f"Unexpected shape for {key}: got {arr.shape}, expected {shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite weights detected in {key}")
        weights[short_name] = arr
        total_params += arr.size

    max_mlp_err, test_obs, test_act = _verify_sb3_parity(ckpt_dir, weights, n_samples=128)
    imu_check = _verify_imu_math_parity()
    sha256 = _sha256_file(policy_pth)
    label = model_label or f"{ckpt_dir.parent.name}/{ckpt_dir.name}"
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    header = f"""#pragma once
// Auto-generated by simulation/gait_rl_v8/export_esp32_policy.py
// DO NOT EDIT BY HAND. Re-run export_esp32_policy.py to update weights.
//
// Source model : {label}
// policy.pth   : SHA256={sha256}
// Exported at  : {now_str}
// Architecture : {OBS_DIM} -> {H1_DIM} (tanh) -> {H2_DIM} (tanh) -> {ACT_DIM} (clip [-1, 1])
// Parameters   : {total_params} float32 ({total_params * 4} bytes, ~{total_params * 4 / 1024.0:.1f} KiB in Flash .rodata)
// Parity check : max |SB3 - f32| = {max_mlp_err:.3e} (128 random obs)
// IMU math chk : max |g_err| = {imu_check['max_g_err']:.3e}, max |yaw_err| = {imu_check['max_yaw_err_rad']:.3e} rad
//
// WARNING: This policy was trained in MuJoCo simulation only.
// Always complete hardware calibration and suspended bench testing before ground contact.

#include <stdint.h>

namespace biped_rl {{

static constexpr int kObsDim = {OBS_DIM};
static constexpr int kHidden1Dim = {H1_DIM};
static constexpr int kHidden2Dim = {H2_DIM};
static constexpr int kActDim = {ACT_DIM};
static constexpr uint32_t kTotalParams = {total_params}u;

static const char* const kPolicyModelLabel = "{label}";
static const char* const kPolicySha256 = "{sha256}";

// Boot-time deterministic self-test vector verified against SB3 PPO.predict(..., deterministic=True)
{_fmt_array("kPolicySelfTestObs", test_obs, cols=5)}

{_fmt_array("kPolicySelfTestExpected", test_act, cols=5)}

// Layer 0: Linear(19 -> 128), row-major [128][19]
{_fmt_array("kFc0Weight", weights["w0"], cols=8)}

{_fmt_array("kFc0Bias", weights["b0"], cols=8)}

// Layer 1: Linear(128 -> 128), row-major [128][128]
{_fmt_array("kFc1Weight", weights["w1"], cols=8)}

{_fmt_array("kFc1Bias", weights["b1"], cols=8)}

// Output layer: Linear(128 -> 5), row-major [5][128]
{_fmt_array("kActionWeight", weights["w2"], cols=8)}

{_fmt_array("kActionBias", weights["b2"], cols=5)}

}}  // namespace biped_rl
"""

    out_header = out_header.resolve()
    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text(header, encoding="utf-8")

    return {
        "model_label": label,
        "policy_sha256": sha256,
        "total_params": total_params,
        "flash_bytes": total_params * 4,
        "max_mlp_err": max_mlp_err,
        "imu_check": imu_check,
        "out_header": str(out_header),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_out = repo_root / "firmware" / "rl_gait_inference" / "include" / "policy_weights.h"
    parser = argparse.ArgumentParser(description="Export SB3 PPO policy.pth to ESP32 C++ header.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Path to unpacked SB3 checkpoint directory containing policy.pth",
    )
    parser.add_argument(
        "--out-header",
        type=Path,
        default=default_out,
        help="Output C++ header path (default: firmware/rl_gait_inference/include/policy_weights.h)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional human-readable model label embedded in policy_weights.h",
    )
    args = parser.parse_args()
    res = export_policy(args.checkpoint_dir, args.out_header, args.label)
    print(f"[EXPORT OK] {res['model_label']}")
    print(f"  params      : {res['total_params']} float32 ({res['flash_bytes']} bytes / {res['flash_bytes']/1024:.1f} KiB)")
    print(f"  policy sha  : {res['policy_sha256']}")
    print(f"  SB3 parity  : max_abs_err = {res['max_mlp_err']:.3e} (128 samples)")
    print(f"  IMU parity  : g={res['imu_check']['max_g_err']:.3e}, yaw={res['imu_check']['max_yaw_err_rad']:.3e} rad, tilt={res['imu_check']['max_tilt_err_deg']:.3e} deg")
    print(f"  written to  : {res['out_header']}")


if __name__ == "__main__":
    main()
