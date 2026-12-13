"""Run bounded R10 actions in MuJoCo over a local JSON-lines connection."""

import json
import math
import sys
from pathlib import Path

import mujoco
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "simulation" / "gait_rl_v8"
CHECKPOINT = ROOT / "simulation" / "模型检查点" / "biped_walk_r10_strict_alt_20261130"
sys.path.insert(0, str(REPLAY))

from replay_gait_v8 import BipedGaitV8Env, load_policy_from_unpacked_dir


class Simulator:
    def __init__(self):
        self.env = BipedGaitV8Env(episode_seconds=40.0, foot_model="r10")
        self.policy = load_policy_from_unpacked_dir(CHECKPOINT)
        if self.policy.observation_space.shape != self.env.observation_space.shape:
            raise ValueError("Policy and environment observation shapes differ")
        self.reset()

    def reset(self):
        self.obs, self.info = self.env.reset(seed=0)
        self.end = None
        return self.status()

    def status(self):
        env = self.env
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(self.obs[2])))))
        return {
            "time_s": round(float(env.data.time), 3),
            "forward_mm": round(self.info.get("net_forward_mm", 0.0), 2),
            "tilt_deg": round(self.info.get("tilt_deg", tilt), 2),
            "yaw_deg": round(math.degrees(float(self.obs[6])), 2),
            "feet_clearance_mm": self.info.get("foot_lift_mm"),
            "lift_events": self.info.get("valid_lift_events", [0, 0]),
            "alternations": self.info.get("alt_steps_ok", 0),
            "end": self.end,
        }

    def walk(self, seconds):
        if self.end:
            raise ValueError("Reset the episode before requesting another step")
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not 0.2 <= seconds <= 3:
            raise ValueError("seconds must be between 0.2 and 3")
        start = self.status()
        max_tilt = start["tilt_deg"]
        for _ in range(round(seconds / self.env.control_dt)):
            action, _ = self.policy.predict(self.obs, deterministic=True)
            self.obs, _, terminated, truncated, self.info = self.env.step(action)
            max_tilt = max(max_tilt, self.info["tilt_deg"])
            if terminated or truncated:
                self.end = "environment limit" if terminated else "episode duration"
                break
        return {"before": start, "after": self.status(), "peak_tilt_deg": round(max_tilt, 2)}

    def snapshot(self, path):
        # The loader changes cwd to resolve MuJoCo meshes. Require an absolute
        # name so the caller always knows where the snapshot will be written.
        path = Path(path)
        if not path.is_absolute() or path.suffix.lower() != ".png":
            raise ValueError("snapshot requires an absolute .png path")
        env = self.env
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(env.model, camera)
        camera.lookat[:] = env.data.xpos[env.torso_id]
        camera.lookat[2] = 0.17
        camera.distance = 0.76
        camera.azimuth = 125
        camera.elevation = -12
        env.model.vis.global_.offwidth = 800
        env.model.vis.global_.offheight = 600
        with mujoco.Renderer(env.model, height=600, width=800) as renderer:
            renderer.update_scene(env.data, camera=camera)
            Image.fromarray(renderer.render()).save(path)
        return {"path": str(path), "state": self.status()}

    def execute(self, request):
        action = request.get("action")
        if action == "status":
            return self.status()
        if action == "reset":
            return self.reset()
        if action == "walk":
            return self.walk(request.get("seconds"))
        if action == "snapshot":
            return self.snapshot(request.get("path", ""))
        if action == "stop":
            return {"simulation_paused": True, "state": self.status()}
        raise ValueError("Choose status, reset, walk, snapshot or stop")


def main():
    sim = Simulator()
    print(json.dumps({"ready": True, "backend": "mujoco", "foot": "r10"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Send one JSON object per line")
            result = sim.execute(request)
            response = {"action": request.get("action"), "result": result}
        except (ValueError, TypeError, OSError) as exc:
            response = {"error": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
