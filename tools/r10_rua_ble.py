"""Read R10 BLE telemetry or test a single bounded, suspended gait."""

import argparse
import asyncio
import json
import struct

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError


SERVICE_UUID = "cc817780-153e-447b-9bc9-f0dee4d48310"
COMMAND_UUID = "cc817781-153e-447b-9bc9-f0dee4d48310"
STATUS_UUID = "cc817782-153e-447b-9bc9-f0dee4d48310"
FRAME = struct.Struct("<6B7h")
MODES = ("off", "ready", "preparing", "walking", "holding", "stance", "other_controller")


def decode_status(data):
    if len(data) != FRAME.size or data[0] != 1:
        return None
    _, mode, flags, active_pwm, notice, tilt_limit, *angles = FRAME.unpack(data)
    if mode >= len(MODES) or active_pwm > 31:
        return None
    roll, pitch, yaw, tilt, gyro_x, gyro_y, gyro_z = (value / 100 for value in angles)
    return {
        "mode": MODES[mode],
        "active_pwm_mask": active_pwm,
        "pose_valid": bool(flags & 1),
        "gyro_valid": bool(flags & 2),
        "lift_trial_supported": bool(flags & 4),
        "lift_trial_no_tilt_supported": bool(flags & 8),
        "tilt_deg": tilt if flags & 1 else None,
        "roll_deg": roll if flags & 1 else None,
        "pitch_deg": pitch if flags & 1 else None,
        "yaw_deg": yaw if flags & 1 else None,
        "gyro_deg_s": [gyro_x, gyro_y, gyro_z] if flags & 2 else None,
        "tilt_limit_deg": tilt_limit,
        "notice": notice,
    }


async def run(args):
    if args.action == "walk":
        max_seconds = 3.0 if args.lift_trial else 1.0
        if not args.suspended or not 0.2 <= args.seconds <= max_seconds:
            raise ValueError(f"Suspended walk requires confirmation and a duration of 0.2–{max_seconds} seconds")
    discovered = await BleakScanner.discover(timeout=args.scan_seconds, return_adv=True)
    matches = [device for device, adv in discovered.values()
               if SERVICE_UUID in adv.service_uuids and
               (not args.address or device.address.casefold() == args.address.casefold())]
    if args.action == "scan":
        return [{"name": device.name, "address": device.address} for device in matches]
    if not matches:
        raise RuntimeError("R10 is not advertising. Check power and disconnect the Android app.")
    if len(matches) != 1:
        raise RuntimeError("Multiple R10 devices found; select one with --address.")

    device = matches[0]
    async with BleakClient(device, services=[SERVICE_UUID], timeout=12) as client:
        frames = asyncio.Queue(maxsize=1)

        def on_status(_, data):
            decoded = decode_status(data)
            if decoded is not None:
                if frames.full():
                    frames.get_nowait()
                frames.put_nowait(decoded)

        await asyncio.wait_for(client.start_notify(STATUS_UUID, on_status), 8)
        status = await asyncio.wait_for(frames.get(), 4)
        if args.action == "status":
            return {"address": device.address, "status": status}
        return await suspended_walk(client, frames, status, args.seconds, lift_trial=args.lift_trial,
                                    no_tilt_cutoff=args.no_tilt_cutoff)


async def suspended_walk(client, frames, initial, seconds, *, lift_trial=False, no_tilt_cutoff=False):
    if initial["mode"] != "off" or initial["active_pwm_mask"] != 0:
        raise RuntimeError("R10 is not idle with PWM detached")
    if not initial["pose_valid"] or not initial["gyro_valid"] or not 0 <= initial["tilt_deg"] <= 10:
        raise RuntimeError("Need fresh IMU telemetry and upright body (tilt <= 10 degrees)")
    if lift_trial and not initial["lift_trial_supported"]:
        raise RuntimeError("The installed R10 firmware does not support the lift trial")
    if no_tilt_cutoff and (not lift_trial or not initial["lift_trial_no_tilt_supported"]):
        raise RuntimeError("Disabling the tilt cutoff requires firmware support and the suspended lift trial")
    tilt_limit = 0 if no_tilt_cutoff else 15

    async def send(opcode, value=0):
        await asyncio.wait_for(client.write_gatt_char(COMMAND_UUID, bytes((ord(opcode), value)), response=True), 0.65)

    loop = asyncio.get_running_loop()
    next_ping = loop.time()
    last_frame = next_ping
    peak_tilt = initial["tilt_deg"]
    status = initial

    async def wait_until(predicate, deadline, permitted, *, keepalive=True):
        nonlocal last_frame, next_ping, peak_tilt, status
        while (now := loop.time()) < deadline:
            if keepalive and now >= next_ping:
                await send("P")
                next_ping = now + 0.25
            try:
                status = await asyncio.wait_for(frames.get(), min(0.1, deadline - now))
            except TimeoutError:
                if loop.time() - last_frame > 0.7:
                    raise RuntimeError("R10 BLE telemetry lost") from None
                continue
            last_frame = loop.time()
            if status["tilt_deg"] is not None:
                peak_tilt = max(peak_tilt, status["tilt_deg"])
            if predicate(status):
                return True
            if status["notice"] or status["mode"] not in permitted:
                raise RuntimeError(f"Firmware interrupted gait: {status}")
        return False

    try:
        await send("A")
        if not await wait_until(lambda s: s["mode"] == "ready", loop.time() + 2, {"off"}):
            raise RuntimeError("Firmware did not grant control")
        await send("L" if lift_trial else "W", tilt_limit)
        if not await wait_until(lambda s: s["mode"] == "walking" and s["active_pwm_mask"] == 31,
                                loop.time() + 16, {"ready", "preparing", "walking"}):
            raise RuntimeError("Firmware did not enter the walking state")
        await wait_until(lambda _: False, loop.time() + seconds, {"walking"})
        last_walking_status = status
    finally:
        # Stop refreshing the control lease during cleanup. The firmware
        # detaches on a lost link or on its heartbeat timeout if the write fails.
        await send("X")
        if not await wait_until(lambda s: s["mode"] == "off" and s["active_pwm_mask"] == 0,
                                loop.time() + 1.2, set(MODES), keepalive=False):
            raise RuntimeError("Controller did not confirm PWM detach")
    return {"initial": initial, "walking": last_walking_status, "peak_tilt_deg": peak_tilt,
            "requested_walk_s": seconds, "profile": "lift_trial" if lift_trial else "baseline",
            "final": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "status", "walk"))
    parser.add_argument("--address", help="Select the R10 by the address returned from scan")
    parser.add_argument("--scan-seconds", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=1.0, help="Suspended walking duration after preparation")
    parser.add_argument("--suspended", action="store_true", help="Confirm the robot is supported with both feet clear")
    parser.add_argument("--lift-trial", action="store_true", help="Select the optional higher-lift suspended trial")
    parser.add_argument("--no-tilt-cutoff", action="store_true", help="Skip the in-motion tilt cutoff for this lift trial")
    args = parser.parse_args()
    if args.lift_trial and args.action != "walk":
        parser.error("--lift-trial requires walk")
    if args.no_tilt_cutoff and not args.lift_trial:
        parser.error("--no-tilt-cutoff requires --lift-trial")
    if not 1 <= args.scan_seconds <= 15:
        parser.error("--scan-seconds must be between 1 and 15")
    try:
        print(json.dumps(asyncio.run(run(args))))
    except (BleakError, RuntimeError, ValueError, TimeoutError, OSError) as exc:
        print(json.dumps({"error": str(exc) or "Bluetooth operation timed out"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
