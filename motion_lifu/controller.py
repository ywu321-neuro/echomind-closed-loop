"""The closed loop: Open-Motion frames in, OpenLIFU start/stop/abort out.

    ctrl = MotionLifuController.from_model_file("motion_lifu/models/motion_classifier.joblib", lifu)
    for t, bfi, bvi in frames:        # bfi, bvi: (2, 8) arrays, 40 Hz
        decision = ctrl.push_frame(t, bfi, bvi)   # a Decision every 0.25 s, else None
    ctrl.close()
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import joblib
import numpy as np

from .features import OnlineFeatureExtractor
from .policy import (
    HOLD_CLEAR_S, HOP_S, P_SEIZURE_ABORT, P_STILL_START, PAUSE_CLEAR_S, SEIZURE_ABORT_S,
    Action, GateState, blocking_conditions, may_sonicate, must_stop,
)

log = logging.getLogger("motion_lifu.controller")
ACTIONS = list(Action)


@dataclass
class Decision:
    t: float
    proba: dict[str, float]     # P(allow / pause / hold / abort)
    predicted: str
    lifu_on: bool
    blocked_by: list[str]
    events: list[str] = field(default_factory=list)  # things that happened this hop


class MotionLifuController:
    def __init__(self, model, lifu, burst_s: float = 10.0, extended: bool = False, brain_state=None):
        """extended: the model uses features.py's extended set (the 5-person state model does).
        brain_state: optional callable t -> bool; when given, a burst may only START while it is True
        (e.g. "workload is high"). It never keeps a burst running: safety stops still apply."""
        self.model = model
        self.lifu = lifu
        self.burst_s = burst_s
        self.brain_state = brain_state
        self.fx = OnlineFeatureExtractor(hop_s=HOP_S, extended=extended)
        self.seconds_still = 0.0
        self.required_still_s = PAUSE_CLEAR_S
        self._retarget_flagged = False
        self.abort_run_s = 0.0
        self.aborted = False
        self.burst_count = 0
        self.burst_started: float | None = None
        self.last_burst_end = -math.inf

    @classmethod
    def from_model_file(cls, path, lifu, **kwargs) -> "MotionLifuController":
        """Either model file: train.py's action model, or states.py's 5-person 4-state model."""
        bundle = joblib.load(path)
        if "states" in bundle:
            from .states import ActionAdapter
            return cls(ActionAdapter(bundle["model"], bundle["states"]), lifu, extended=True, **kwargs)
        return cls(bundle["model"], lifu, **kwargs)

    def push_frame(self, t: float, bfi: np.ndarray, bvi: np.ndarray) -> Decision | None:
        frame = self.fx.push(t, bfi, bvi)
        if frame is None:
            return None
        proba = np.zeros(len(ACTIONS))
        proba[self.model.classes_] = self.model.predict_proba(frame.x[None, :])[0]
        pred = ACTIONS[int(proba.argmax())]
        p_allow = proba[ACTIONS.index(Action.ALLOW)]
        events: list[str] = []

        # Seizure: latch off for the rest of the session. Not during warm-up, when the
        # features are meaningless (and the warmed_up condition keeps LIFU off anyway).
        p_abort = proba[ACTIONS.index(Action.ABORT)]
        self.abort_run_s = self.abort_run_s + HOP_S if frame.ready and p_abort >= P_SEIZURE_ABORT else 0.0
        if self.abort_run_s >= SEIZURE_ABORT_S and not self.aborted:
            self.aborted = True
            self.lifu.abort()
            self.burst_started = None
            events.append("ABORT: seizure-like activity; HV off, session locked")
            log.critical("t=%.2f ABORT (seizure-like activity)", t)

        # How long has the subject been still, and how long do they need to be?
        if not frame.ready:
            pass
        elif pred == Action.ALLOW and p_allow >= P_STILL_START:
            self.seconds_still += HOP_S
        else:
            level = HOLD_CLEAR_S if pred in (Action.HOLD, Action.ABORT) else PAUSE_CLEAR_S
            if self.seconds_still > 0:  # first motion window of a new episode
                self.required_still_s = level
                self._retarget_flagged = False
            else:
                self.required_still_s = max(self.required_still_s, level)
            if pred == Action.HOLD and not self._retarget_flagged:
                self._retarget_flagged = True
                events.append("RETARGET ADVISED: possible transducer displacement")
            self.seconds_still = 0.0

        state = GateState(
            warmed_up=frame.ready,
            nan_frac=frame.nan_frac,
            p_still=float(p_allow),
            seconds_still=self.seconds_still,
            required_still_s=self.required_still_s,
            aborted=self.aborted,
            seconds_since_last_burst=t - self.last_burst_end,
            burst_count=self.burst_count,
            brain_state_ok=True if self.brain_state is None else bool(self.brain_state(t)),
        )

        if self.burst_started is not None:
            if must_stop(state):
                self._stop(t)
                why = "not confidently still" if pred == Action.ALLOW else f"{pred.value} detected"
                events.append(f"STOP: {why} (P(still)={p_allow:.2f})")
            elif t - self.burst_started >= self.burst_s:
                self._stop(t)
                events.append("STOP: burst complete")
        elif may_sonicate(state):
            if self.lifu.start():
                self.burst_started = t
                self.burst_count += 1
                events.append(f"START burst {self.burst_count}")
            else:
                events.append("START failed")

        for e in events:
            log.info("t=%.2f %s", t, e)
        return Decision(
            t=t, proba={a.value: round(float(p), 3) for a, p in zip(ACTIONS, proba)},
            predicted=pred.value, lifu_on=self.burst_started is not None,
            blocked_by=blocking_conditions(state), events=events,
        )

    def _stop(self, t: float) -> None:
        self.lifu.stop()
        self.burst_started = None
        self.last_burst_end = t

    def close(self) -> None:
        self.lifu.close()
