"""Ways to drive OpenLIFU from the controller.

All three expose the same four calls: start() / stop() / abort() / close().

  DryRunLifu      logs what it would do. Default; no hardware.
  SlicerLifu      sends "run" / "stop" to the TCP listener that openlifu-closed-loop-eeg
                  adds to SlicerOpenLIFU's OpenLIFUSonicationControl module (port 18946).
                  Slicer owns the transducer, target and solution; we only gate it.
  HardwareLifu    wraps an openlifu LIFUInterface that you have already connected and
                  loaded a solution into (interface.set_solution(...)). start/stop map to
                  interface.txdevice.start_trigger()/stop_trigger(); abort also turns HV off.

Calls into hardware are wrapped so an exception reads as "did not start" / "did not
stop" and gets logged; the controller then fails closed.

Research use only.
"""

from __future__ import annotations

import logging
import socket

log = logging.getLogger("motion_lifu.lifu")


class DryRunLifu:
    def __init__(self):
        self.on = False

    def start(self) -> bool:
        self.on = True
        log.info("[dry-run] LIFU START")
        return True

    def stop(self) -> bool:
        self.on = False
        log.info("[dry-run] LIFU STOP")
        return True

    def abort(self) -> None:
        self.on = False
        log.warning("[dry-run] LIFU ABORT: trigger stopped, HV off")

    def close(self) -> None:
        if self.on:
            self.stop()


class SlicerLifu:
    def __init__(self, host: str = "127.0.0.1", port: int = 18946, timeout: float = 2.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.on = False

    def _send(self, cmd: str) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                sock.sendall(f"{cmd}\n".encode())
                reply = sock.recv(1024).decode("utf-8", errors="ignore").strip()
        except OSError as e:
            log.error("Slicer listener %s:%d unreachable for %r: %s", self.host, self.port, cmd, e)
            return False
        if reply != "ok":
            log.error("Slicer listener replied %r to %r", reply, cmd)
        return reply == "ok"

    def start(self) -> bool:
        self.on = self._send("run")
        return self.on

    def stop(self) -> bool:
        ok = self._send("stop")
        self.on = not ok and self.on
        return ok

    def abort(self) -> None:
        self.stop()
        # The Slicer listener has no HV-off command; a human has to do it.
        log.critical("ABORT: sonication stopped via Slicer. Turn HV off in Slicer / on the console now.")

    def close(self) -> None:
        if self.on:
            self.stop()


class HardwareLifu:
    def __init__(self, interface):
        """interface: a connected openlifu.io.LIFUInterface.LIFUInterface with a solution loaded."""
        self.interface = interface
        self.on = False

    def start(self) -> bool:
        try:
            self.on = bool(self.interface.txdevice.start_trigger())
        except Exception as e:  # noqa: BLE001 -- any failure means "not sonicating"
            log.error("start_trigger failed: %s", e)
            self.on = False
        return self.on

    def stop(self) -> bool:
        try:
            ok = bool(self.interface.txdevice.stop_trigger())
        except Exception as e:  # noqa: BLE001
            log.error("stop_trigger failed: %s", e)
            ok = False
        if ok:
            self.on = False
        else:
            log.critical("Could not stop the LIFU trigger; escalating to abort (HV off).")
            self.abort()
        return ok

    def abort(self) -> None:
        try:
            self.interface.txdevice.stop_trigger()
        except Exception as e:  # noqa: BLE001
            log.error("stop_trigger during abort failed: %s", e)
        try:
            self.interface.hvcontroller.turn_hv_off()
        except Exception as e:  # noqa: BLE001
            log.critical("turn_hv_off failed: %s. Cut power at the console.", e)
        self.on = False

    def close(self) -> None:
        if self.on:
            self.stop()
