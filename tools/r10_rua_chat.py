"""Use the locally signed-in Codex CLI to choose bounded R10 actions."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["walk", "stop", "report"]},
        "seconds": {"type": "number"},
        "message": {"type": "string"},
    },
    "required": ["action", "seconds", "message"],
    "additionalProperties": False,
}

INSTRUCTIONS = """You choose the next action for an R10 robot in the MuJoCo simulator.
Use only the latest measured state and the user's instruction below. The initial state
has already been read. Walk requests are relative chunks of 0.2 to 3 simulation seconds.
Select walk only if requested and the most recent measurements permit it. Each completed
walk pauses the simulator and returns measured displacement and tilt. Select stop if
the user wants the robot to stop, the walk is done, or another walk cannot be justified.
Select report for status-only or unsupported requests. For stop/report set seconds to 0.
Use Chinese for the concise message, and never claim an action succeeded until feedback
confirms it. Do not call tools. Return only the structured decision.
"""


def cli_env():
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"):
        env.pop(name, None)
    return env


def require_chatgpt_login(executable, env):
    result = subprocess.run([executable, "login", "status"], env=env, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=10)
    if result.returncode != 0 or "Logged in using ChatGPT" not in result.stdout + result.stderr:
        raise RuntimeError("Codex CLI must be signed in with ChatGPT. Run codex login.")


def choose_action(executable, env, work_dir, request, instructions=INSTRUCTIONS):
    schema = work_dir / "decision-schema.json"
    output = work_dir / "decision.json"
    schema.write_text(json.dumps(DECISION_SCHEMA), encoding="utf-8")
    output.unlink(missing_ok=True)
    args = [executable, "-a", "never", "exec", "--ephemeral", "--ignore-user-config",
            "--disable", "shell_tool", "--disable", "unified_exec",
            "--sandbox", "read-only", "--skip-git-repo-check",
            "-c", 'web_search="disabled"', "-c", 'model_reasoning_effort="low"',
            "--output-schema", str(schema), "--output-last-message", str(output), "-"]
    prompt = instructions + "\n" + json.dumps(request, ensure_ascii=False, allow_nan=False)
    result = subprocess.run(args, cwd=work_dir, env=env, input=prompt, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=75)
    if result.returncode != 0 or not output.is_file():
        stderr = result.stderr.strip().splitlines()
        detail = stderr[-1] if stderr else "missing structured decision"
        raise RuntimeError(f"Codex decision failed ({result.returncode}): {detail}")

    decision = json.loads(output.read_text(encoding="utf-8"))
    validate_decision(decision)
    return decision


def validate_decision(decision):
    if not isinstance(decision, dict) or set(decision) != {"action", "seconds", "message"}:
        raise ValueError("Invalid fields in the Codex decision")
    action, seconds = decision["action"], decision["seconds"]
    if not isinstance(decision["message"], str) or type(seconds) not in (int, float):
        raise ValueError("Invalid decision types")
    if action == "walk":
        if not 0.2 <= seconds <= 3:
            raise ValueError("Walk duration is outside 0.2–3 simulated seconds")
    elif action not in ("stop", "report") or seconds != 0:
        raise ValueError("Unknown action or invalid duration")


def run_simulation(executable, env, work_dir, goal):
    from r10_rua_sim import Simulator

    sim = Simulator()
    state = sim.execute({"action": "status"})
    history = []
    print(json.dumps({"initial": state}, ensure_ascii=False), flush=True)
    try:
        for _ in range(5):
            decision = choose_action(executable, env, work_dir, {
                "user_request": goal, "current_state": state, "previous_actions": history,
            })
            print(json.dumps({"decision": decision}, ensure_ascii=False), flush=True)
            if decision["action"] in ("stop", "report"):
                return

            observed = sim.execute({"action": "walk", "seconds": decision["seconds"]})
            state = observed["after"]
            feedback = {"seconds": decision["seconds"], "forward_mm": state["forward_mm"],
                        "peak_tilt_deg": observed["peak_tilt_deg"]}
            history.append(feedback)
            print(json.dumps({"observed": observed}, ensure_ascii=False), flush=True)
            if state["end"]:
                return
    finally:
        stopped = sim.execute({"action": "stop"})
        print(json.dumps({"stopped": stopped}, ensure_ascii=False), flush=True)


def run_ble(action, *, address=None, seconds=1.0, suspended=False):
    from bleak.exc import BleakError
    from r10_rua_ble import run

    args = argparse.Namespace(action=action, address=address, scan_seconds=5,
                              seconds=seconds, suspended=suspended,
                              lift_trial=False, no_tilt_cutoff=False)
    try:
        return asyncio.run(run(args))
    except (BleakError, TimeoutError) as exc:
        raise RuntimeError(f"R10 BLE {action} failed: {str(exc) or 'timed out'}") from exc


def report_ble_status(executable, env, work_dir, goal):
    observation = run_ble("status")["status"]
    print(json.dumps({"ble_status": observation}, ensure_ascii=False), flush=True)
    decision = choose_action(executable, env, work_dir, {
        "user_request": goal, "current_state": observation,
    }, "Read the measured telemetry for a physical R10. This function supports observation only. "
       "Return action=report, seconds=0, and a concise Chinese message based on the measurements. "
       "Do not call tools or infer unmeasured properties.")
    if decision["action"] != "report":
        raise ValueError("The BLE status command only accepts a report")
    print(decision["message"], flush=True)


def run_ble_walk(executable, env, work_dir, goal):
    initial = run_ble("status")
    print(json.dumps({"ble_status": initial["status"]}, ensure_ascii=False), flush=True)
    decision = choose_action(executable, env, work_dir, {
        "user_request": goal, "current_state": initial["status"],
    }, "Select one action for a physical R10 on a test fixture, with both feet off the ground. "
       "Select walk only for an explicitly requested suspended gait and if mode is off, "
       "active_pwm_mask is zero, pose_valid and gyro_valid are true, and tilt is at most 10 degrees. "
       "Accept a duration between 0.2 and 1.0 seconds. The controller rechecks state immediately "
       "before motion and detaches PWM after this one trial. Return stop or report with seconds=0 "
       "for any unsupported action, including ground walking. Use Chinese for the message. "
       "Do not call tools or report motion as completed before receiving feedback.")
    print(json.dumps({"decision": decision}, ensure_ascii=False), flush=True)
    if decision["action"] == "walk":
        result = run_ble("walk", address=initial["address"], seconds=decision["seconds"], suspended=True)
        print(json.dumps({"observed": result}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", help="Natural-language instruction for R10")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ble-status", action="store_true", help="Report measured BLE status of the physical R10")
    modes.add_argument("--ble-walk", action="store_true", help="Run one suspended physical gait test over BLE")
    parser.add_argument("--suspended", action="store_true", help="Confirm both feet are clear on a test fixture")
    args = parser.parse_args()
    if args.ble_walk and not args.suspended:
        parser.error("--ble-walk requires --suspended")
    executable = shutil.which("codex")
    if not executable:
        parser.error("Codex CLI executable was not found on PATH")
    try:
        env = cli_env()
        require_chatgpt_login(executable, env)
        with tempfile.TemporaryDirectory(prefix="r10-codex-") as temp:
            runner = run_simulation
            if args.ble_status:
                runner = report_ble_status
            elif args.ble_walk:
                runner = run_ble_walk
            runner(executable, env, Path(temp), args.goal)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"R10: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
