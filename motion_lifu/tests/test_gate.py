"""One test per gate condition, plus the controller's start / stop / abort behaviour."""

from dataclasses import replace

import numpy as np
import pytest

from motion_lifu import policy
from motion_lifu.controller import MotionLifuController
from motion_lifu.policy import Action, GateState

OK = GateState(warmed_up=True, nan_frac=0.0, p_still=0.95, seconds_still=10.0,
               required_still_s=2.0, aborted=False, seconds_since_last_burst=60.0, burst_count=0)


def test_all_conditions_met_allows():
    assert policy.may_sonicate(OK)
    assert policy.blocking_conditions(OK) == []


@pytest.mark.parametrize("change, blocked", [
    ({"warmed_up": False}, "warmed_up"),
    ({"nan_frac": 0.5}, "signal_ok"),
    ({"nan_frac": float("nan")}, "signal_ok"),
    ({"p_still": 0.6}, "subject_still"),
    ({"seconds_still": 1.0}, "settled"),
    ({"seconds_still": 3.0, "required_still_s": policy.HOLD_CLEAR_S}, "settled"),
    ({"aborted": True}, "not_aborted"),
    ({"seconds_since_last_burst": 5.0}, "cooldown_elapsed"),
    ({"burst_count": policy.SESSION_CAP}, "under_session_cap"),
    ({"brain_state_ok": False}, "brain_state_ok"),
])
def test_each_condition_blocks(change, blocked):
    s = replace(OK, **change)
    assert not policy.may_sonicate(s)
    assert policy.blocking_conditions(s) == [blocked]


def test_must_stop():
    assert not policy.must_stop(OK)
    assert policy.must_stop(replace(OK, p_still=0.3))
    assert policy.must_stop(replace(OK, aborted=True))
    assert policy.must_stop(replace(OK, nan_frac=0.5))


class ScriptedModel:
    """Returns P(action) from a function of time, so tests can script a session."""

    classes_ = np.arange(4)

    def __init__(self, script):
        self.script = script
        self.t = 0.0

    def predict_proba(self, X):
        return np.array([self.script(self.t)])


class RecordingLifu:
    def __init__(self):
        self.calls = []
        self.on = False

    def start(self):
        self.calls.append("start")
        self.on = True
        return True

    def stop(self):
        self.calls.append("stop")
        self.on = False
        return True

    def abort(self):
        self.calls.append("abort")
        self.on = False

    def close(self):
        pass


STILL = [0.97, 0.01, 0.01, 0.01]
PAUSE = [0.05, 0.9, 0.04, 0.01]
HOLD = [0.05, 0.04, 0.9, 0.01]
SEIZURE = [0.02, 0.03, 0.05, 0.9]


def run(script, seconds=60.0, **kwargs):
    model, lifu = ScriptedModel(script), RecordingLifu()
    ctrl = MotionLifuController(model, lifu, **kwargs)
    frame = np.full((2, 8), 6.0)
    log = []
    for t in np.arange(0, seconds, 1 / 40):
        model.t = t
        d = ctrl.push_frame(t, frame, frame)
        if d is not None:
            log.append(d)
    return ctrl, lifu, log


def first(log, prefix):
    return next(d.t for d in log if any(e.startswith(prefix) for e in d.events))


def test_no_sonication_during_warmup():
    _, _, log = run(lambda t: STILL, seconds=20)
    assert first(log, "START") >= 15.0


def test_motion_stops_running_burst_immediately():
    _, lifu, log = run(lambda t: PAUSE if 20 <= t < 22 else STILL, seconds=30, burst_s=30)
    assert lifu.calls[:2] == ["start", "stop"]
    assert 20.0 <= first(log, "STOP") <= 20.25


@pytest.mark.parametrize("motion, still_needed", [(PAUSE, policy.PAUSE_CLEAR_S), (HOLD, policy.HOLD_CLEAR_S)])
def test_settling_time_after_motion(motion, still_needed):
    _, _, log = run(lambda t: motion if 20 <= t < 22 else STILL, seconds=35)
    after = [d for d in log if 22 <= d.t < 30]
    settled_at = next(d.t for d in after if "settled" not in d.blocked_by)
    assert settled_at == pytest.approx(22 + still_needed - policy.HOP_S, abs=0.3)


def test_displacement_flags_retarget():
    _, _, log = run(lambda t: HOLD if 20 <= t < 22 else STILL, seconds=30)
    assert sum("RETARGET" in " ".join(d.events) for d in log) == 1


def test_seizure_aborts_and_latches():
    ctrl, lifu, log = run(lambda t: SEIZURE if 20 <= t < 23 else STILL, seconds=60)
    assert "abort" in lifu.calls
    assert ctrl.aborted
    assert not any(d.lifu_on for d in log if d.t > 23)


def test_brief_seizure_blip_does_not_abort():
    ctrl, lifu, _ = run(lambda t: SEIZURE if 20 <= t < 20.5 else STILL, seconds=40)
    assert not ctrl.aborted
    assert "abort" not in lifu.calls


def test_camera_dropout_blocks_and_stops():
    model, lifu = ScriptedModel(lambda t: STILL), RecordingLifu()
    ctrl = MotionLifuController(model, lifu, burst_s=100)
    good, gone = np.full((2, 8), 6.0), np.full((2, 8), np.nan)
    for t in np.arange(0, 30, 1 / 40):
        ctrl.push_frame(t, gone if t >= 20 else good, gone if t >= 20 else good)
    assert lifu.calls == ["start", "stop"]
