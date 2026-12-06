"""Feed the controller from the running Open-Motion app (UNTESTED against live hardware).

Follows the same sink interface as motion_connector._LivePlotSink: it subscribes to
the 'live' pipeline channel and receives FrameBatch objects carrying
bfi_live / bvi_live of shape (n, 2, 8). Batches are either row-addressed (each row is
one side/camera, given by side_ids / cam_ids, grouped by abs_frame_ids) or legacy
(each row is a full 2x8 frame). Either way we rebuild whole 2x8 frames and push them
into MotionLifuController in time order.

Register it next to _LivePlotSink where the scan pipeline is built in
motion_connector.py, e.g.

    from motion_lifu.controller import MotionLifuController
    from motion_lifu.lifu import SlicerLifu
    from motion_lifu.openmotion_sink import MotionLifuSink
    ctrl = MotionLifuController.from_model_file(".../motion_classifier.joblib", SlicerLifu())
    sinks.append(MotionLifuSink(ctrl))
"""

from __future__ import annotations

import numpy as np

_SKIP_FRAME_TYPES = {"stale", "warmup", "dark"}


class MotionLifuSink:
    channels = {"live"}

    def __init__(self, controller, reorder_frames: int = 3):
        self.controller = controller
        self.reorder_frames = reorder_frames   # how many frames to wait for late rows
        self._pending: dict[int, list] = {}    # abs_frame_id -> [t, bfi(2,8), bvi(2,8)]

    def on_scan_start(self, meta) -> None:
        self._pending.clear()

    def on_scan_end(self, meta=None) -> None:
        self._flush(upto=None)
        self.controller.close()

    def consume(self, channel: str, batch) -> None:
        if channel != "live" or getattr(batch, "bfi_live", None) is None:
            return
        side_ids = getattr(batch, "side_ids", None)
        cam_ids = getattr(batch, "cam_ids", None)
        frame_ids = getattr(batch, "abs_frame_ids", None)
        frame_type = getattr(batch, "frame_type", None)
        for i in range(batch.bfi_live.shape[0]):
            if frame_type is not None and str(frame_type[i]) in _SKIP_FRAME_TYPES:
                continue
            t = float(batch.timestamp_s[i])
            if side_ids is None or cam_ids is None:
                self.controller.push_frame(t, batch.bfi_live[i], batch.bvi_live[i])
                continue
            s, c = int(side_ids[i]), int(cam_ids[i])
            if not (0 <= s < 2 and 0 <= c < 8):
                continue
            fid = int(frame_ids[i]) if frame_ids is not None else i
            slot = self._pending.setdefault(fid, [t, np.full((2, 8), np.nan), np.full((2, 8), np.nan)])
            slot[1][s, c] = batch.bfi_live[i, s, c]
            slot[2][s, c] = batch.bvi_live[i, s, c]
        if self._pending:
            self._flush(upto=max(self._pending) - self.reorder_frames)

    def _flush(self, upto: int | None) -> None:
        for fid in sorted(self._pending):
            if upto is not None and fid > upto:
                break
            t, bfi, bvi = self._pending.pop(fid)
            self.controller.push_frame(t, bfi, bvi)
