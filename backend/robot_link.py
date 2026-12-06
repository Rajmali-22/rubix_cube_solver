"""Send a solution straight to the robot over USB serial - no more copy-paste.

Works with the AutoCube motion firmware v2 (which answers every move with
"OK" and the job with "DONE"); with the old v1 firmware the moves still run,
but progress cannot be tracked.

Port: set the ROBOT_PORT environment variable (e.g. COM5), or leave it unset
and the only USB serial device is used.  Needs pyserial (in requirements.txt);
the rest of the backend works without it.
"""
from __future__ import annotations

import os
import threading
import time

BAUD = 115200
MOVE_TIMEOUT_S = 4.0


class RobotError(RuntimeError):
    pass


class RobotLink:
    def __init__(self):
        self._ser = None
        self._lock = threading.Lock()
        self._status = {"state": "IDLE", "done": 0, "total": 0, "result": "", "port": None}

    # ------------------------------------------------------------------ port
    def _find_port(self) -> str:
        port = os.environ.get("ROBOT_PORT", "").strip()
        if port:
            return port
        from serial.tools import list_ports
        usb = [p.device for p in list_ports.comports() if p.vid is not None]
        if len(usb) == 1:
            return usb[0]
        raise RobotError("set ROBOT_PORT (found %s)" % (", ".join(usb) or "no USB serial device"))

    def _open(self):
        if self._ser is not None and self._ser.is_open:
            return self._ser
        try:
            import serial
        except ImportError as e:
            raise RobotError("pyserial is not installed (pip install pyserial)") from e
        port = self._find_port()
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, BAUD, 0.1
        try:
            s.open()
        except serial.SerialException as e:
            raise RobotError(f"cannot open {port}: {e} (close the Arduino Serial Monitor)") from e
        # Opening the port resets most ESP32 DevKits: wait for the boot banner.
        t0 = time.time()
        while time.time() - t0 < 3.0:
            line = s.readline().decode("ascii", "replace")
            if "BOOT" in line:
                break
        s.reset_input_buffer()
        self._ser = s
        self._status["port"] = port
        return s

    # ---------------------------------------------------------------- public
    def status(self) -> dict:
        return dict(self._status)

    def run(self, moves: list[str]) -> dict:
        moves = [m.strip() for m in moves if m.strip()]
        if not moves:
            raise RobotError("no moves")
        with self._lock:
            if self._status["state"] == "RUNNING":
                raise RobotError("robot is busy")
            ser = self._open()
            self._status.update(state="RUNNING", done=0, total=len(moves), result="")
        threading.Thread(target=self._worker, args=(ser, moves), daemon=True).start()
        return self.status()

    def stop(self) -> dict:
        if self._ser is not None and self._ser.is_open:
            self._ser.write(b"ABORT\n")
        return self.status()

    def _worker(self, ser, moves):
        try:
            ser.write((" ".join(moves) + "\n").encode("ascii"))
            deadline = time.time() + MOVE_TIMEOUT_S
            result = "TIMEOUT"
            while time.time() < deadline:
                line = ser.readline().decode("ascii", "replace").strip()
                if not line or line.startswith("#"):
                    continue
                words = line.split("*")[0].split()
                if "OK" in words:
                    self._status["done"] += 1
                    deadline = time.time() + MOVE_TIMEOUT_S
                elif "ACK" in words:
                    deadline = time.time() + MOVE_TIMEOUT_S
                elif "DONE" in words:
                    result = "DONE"
                    break
                elif "ERR" in words:
                    result = " ".join(words[words.index("ERR") + 1:]) or "ERR"
                    break
        except Exception as e:  # serial unplugged etc.
            result = f"ERROR {e}"
            self._ser = None
        self._status.update(state="IDLE", result=result)


robot = RobotLink()
