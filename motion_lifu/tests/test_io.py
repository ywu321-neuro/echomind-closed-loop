"""The Open-Motion sink adapter and the Slicer TCP backend, against fakes."""

import socket
import threading
from types import SimpleNamespace

import numpy as np

from motion_lifu.lifu import SlicerLifu
from motion_lifu.openmotion_sink import MotionLifuSink


class RecordingController:
    def __init__(self):
        self.frames = []

    def push_frame(self, t, bfi, bvi):
        self.frames.append((t, np.array(bfi), np.array(bvi)))

    def close(self):
        pass


def test_sink_rebuilds_frames_from_row_addressed_batches():
    ctrl = RecordingController()
    sink = MotionLifuSink(ctrl, reorder_frames=1)
    rows = [(fid, s, c) for fid in range(4) for s in range(2) for c in range(8)]
    bfi = np.zeros((len(rows), 2, 8))
    for i, (fid, s, c) in enumerate(rows):
        bfi[i, s, c] = fid * 100 + s * 10 + c
    batch = SimpleNamespace(
        bfi_live=bfi, bvi_live=bfi + 1, timestamp_s=np.array([r[0] * 0.025 for r in rows]),
        side_ids=np.array([r[1] for r in rows]), cam_ids=np.array([r[2] for r in rows]),
        abs_frame_ids=np.array([r[0] for r in rows]), frame_type=np.array(["light"] * len(rows)),
    )
    sink.consume("live", batch)
    sink.on_scan_end()
    assert np.allclose([f[0] for f in ctrl.frames], [0.0, 0.025, 0.05, 0.075])
    assert ctrl.frames[2][1][1, 3] == 213
    assert not np.isnan(ctrl.frames[3][1]).any()


def test_sink_passes_legacy_batches_and_skips_dark():
    ctrl = RecordingController()
    sink = MotionLifuSink(ctrl)
    batch = SimpleNamespace(bfi_live=np.ones((3, 2, 8)), bvi_live=np.ones((3, 2, 8)),
                            timestamp_s=np.array([0.0, 0.025, 0.05]),
                            frame_type=np.array(["light", "dark", "light"]))
    sink.consume("live", batch)
    assert [f[0] for f in ctrl.frames] == [0.0, 0.05]


def fake_slicer(replies):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    got = []

    def serve():
        for reply in replies:
            conn, _ = srv.accept()
            with conn:
                got.append(conn.recv(64).decode().strip())
                conn.sendall(reply.encode())
        srv.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1], got


def test_slicer_backend_sends_run_and_stop():
    port, got = fake_slicer(["ok\n", "ok\n"])
    lifu = SlicerLifu(port=port)
    assert lifu.start() and lifu.on
    assert lifu.stop() and not lifu.on
    assert got == ["run", "stop"]


def test_slicer_backend_unreachable_means_not_started():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    lifu = SlicerLifu(port=port, timeout=0.2)
    assert not lifu.start()
    assert not lifu.on
