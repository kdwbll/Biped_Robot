"""Bounded R10 actions for a local robot-use agent via the USB panel protocol."""

import argparse
import json
import math
import sys
import time
from collections import deque
from contextlib import contextmanager
from typing import NamedTuple

import serial
from serial.tools import list_ports


class RobotError(Exception):
    pass


class Telemetry(NamedTuple):
    active_pwm_mask: int
    pulses_us: tuple
    pose_age_ms: int
    gyro_age_ms: int
    gravity_body: tuple
    yaw_deg: float
    tilt_deg: float
    gyro_rad_s: tuple

    @property
    def imu_fresh(self):
        return 0 <= self.pose_age_ms < 100 and 0 <= self.gyro_age_ms < 100

    def as_dict(self):
        result = self._asdict()
        result["imu_fresh"] = self.imu_fresh
        return result


def parse_telemetry(line):
    fields = line.removeprefix("[PANEL] DATA ").split()
    if len(fields) != 16:
        return None
    try:
        mask = int(fields[0])
        pulses = tuple(map(int, fields[1:6]))
        pose_age, gyro_age = map(int, fields[6:8])
        gravity = tuple(map(float, fields[8:11]))
        yaw, tilt = map(float, fields[11:13])
        gyro = tuple(map(float, fields[13:16]))
    except ValueError:
        return None
    if not 0 <= mask <= 31 or not all(math.isfinite(x) for x in (*gravity, yaw, tilt, *gyro)):
        return None
    return Telemetry(mask, pulses, pose_age, gyro_age, gravity, yaw, tilt, gyro)


class R10:
    def __init__(self, port):
        self.port = port
        self.ready = False
        self.walk_available = False
        self.centers = None
        self.sample = None
        self.received_at = 0.0
        self.next_ping = 0.0
        self.fragment = b""
        self.lines = deque()

    def send(self, command):
        self.port.write((command + "\r\n").encode("ascii"))

    def read_line(self):
        if not self.lines:
            data = self.port.read(min(self.port.in_waiting or 1, 4096))
            *complete, self.fragment = (self.fragment + data).split(b"\n")
            self.lines.extend(complete)
            if len(self.fragment) > 2048:
                self.fragment = b""
        return self.lines.popleft().decode("ascii", errors="replace").strip() if self.lines else ""

    def wait_for(self, condition, timeout, *, heartbeat=True, allow_timeout=False, reject_abort=True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            now = time.monotonic()
            if heartbeat and self.ready and now >= self.next_ping:
                self.send("panel ping")
                self.next_ping = now + 0.25
            line = self.read_line()
            if line.startswith("[PANEL] DATA "):
                sample = parse_telemetry(line)
                if sample is not None:
                    self.sample = sample
                    self.received_at = time.monotonic()
            elif line.startswith("[PANEL] CENTERS "):
                try:
                    centers = tuple(map(int, line.split()[2:]))
                except ValueError:
                    centers = ()
                if len(centers) == 5:
                    self.centers = centers
            elif line == "[PANEL] WALK AVAILABLE":
                self.walk_available = True
            elif line == "[PANEL] READY 1":
                self.ready = True

            if condition(line):
                return
            if reject_abort and line.startswith(("[BLOCKED]", "[ERR]", "[MODE] -> OFF", "[PANEL] CLOSED",
                                                "[PANEL] INVALID", "[PANEL] WALK BLOCKED",
                                                "[PANEL] WALK TILT INVALID")):
                raise RobotError(line)
            if heartbeat and self.received_at and time.monotonic() - self.received_at > 1.0:
                raise RobotError("Panel telemetry lost")
        if not allow_timeout:
            raise RobotError("Timed out waiting for R10 firmware")

    def detach(self):
        self.send("x")
        self.wait_for(lambda line: line.startswith("[MODE] -> OFF / SERVOS DETACHED"), 1.0,
                      heartbeat=False, reject_abort=False)
        self.ready = False

    @contextmanager
    def panel(self):
        # The firmware acknowledges a new panel only from OFF. In particular, do
        # not send x to make room for ourselves when the phone is controlling it.
        self.send("panel open")
        self.wait_for(lambda line: line == "[PANEL] READY 1", 1.0)
        try:
            self.wait_for(lambda line: self.sample is not None, 1.0)
            if self.sample.active_pwm_mask != 0:
                raise RobotError("Unexpected active outputs in a newly opened panel")
            yield
        finally:
            try:
                self.detach()
            except (RobotError, serial.SerialException, OSError) as exc:
                raise RobotError("PWM detach not acknowledged; panel heartbeat stopped") from exc

    def require_upright(self):
        if not self.sample.imu_fresh or not 0 <= self.sample.tilt_deg <= 10:
            raise RobotError("Need fresh IMU telemetry and an upright body (tilt <= 10 degrees)")

    def action(self, action, seconds):
        if action == "stop":
            self.detach()
            return {"action": action, "pwm_detached": True}

        with self.panel():
            initial = self.sample.as_dict()
            if action == "status":
                return {"action": action, "telemetry": initial, "pwm_detached": True}
            self.require_upright()

            if action == "stance":
                if self.centers is None:
                    raise RobotError("Firmware did not advertise the stance targets")
                self.send("panel stand")
                self.wait_for(lambda line: self.sample.active_pwm_mask == 31 and
                              self.sample.pulses_us == self.centers, 14.0)
            elif action == "step":
                if not self.walk_available:
                    raise RobotError("Firmware lacks suspended walk support")
                self.send("panel walk 15")
                self.wait_for(lambda line: line == "[PANEL] WALK RUN", 14.0)
            else:
                raise ValueError(f"Unknown action: {action}")

            self.wait_for(lambda line: False, seconds, allow_timeout=True)
            result = {"action": action, "initial": initial, "last": self.sample.as_dict(),
                      "requested_run_s": seconds, "pwm_detached": True}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ports", "status", "stance", "step", "stop"))
    parser.add_argument("--port", help="Verified R10 USB serial port, such as COM5")
    parser.add_argument("--seconds", type=float, default=1.0, help="Time after stance or gait starts")
    parser.add_argument("--suspended", action="store_true", help="Confirm that the robot is supported, with feet clear")
    args = parser.parse_args()

    if args.action == "ports":
        result = [{"port": port.device, "description": port.description} for port in list_ports.comports()]
    else:
        if not args.port:
            parser.error("--port is required")
        if args.action in ("stance", "step"):
            if not args.suspended:
                parser.error("Confirm the robot is suspended before commanding motion")
            if not 0.2 <= args.seconds <= 3:
                parser.error("--seconds must be between 0.2 and 3")
        try:
            with serial.Serial(port=None, baudrate=115200, timeout=0.06, write_timeout=0.25) as port:
                port.port = args.port
                port.dtr = False
                port.rts = False
                port.open()
                port.reset_input_buffer()
                result = R10(port).action(args.action, args.seconds)
        except (serial.SerialException, OSError, RobotError) as exc:
            print(json.dumps({"error": str(exc)}))
            return 1
        except KeyboardInterrupt:
            return 130
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
