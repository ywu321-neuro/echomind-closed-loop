"""Motion-aware sonication gate: the safety-critical part of the loop.

Modelled on openlifu-closed-loop-eeg's triggers/conditions.py: each condition is one
small predicate, a sonication is permitted only when ALL of them hold, and any
missing or out-of-range input makes its condition False (fail-closed).

What the classifier's output means for the ultrasound:

  still                                  -> ALLOW  sonication may run
  sneeze, nod, yawn, talking             -> PAUSE  stop now; resume after 2 s still
  head_turn, body_adjust, headset_adjust -> HOLD   stop now; the transducer may have
                                                   moved off target, so wait 5 s still
                                                   and flag a targeting re-check
  seizure                                -> ABORT  stop, turn HV off, latch for the
                                                   rest of the session

Research use only. These thresholds are for a feasibility demo on three scans of one
subject; they are not validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    ALLOW = "allow"
    PAUSE = "pause"
    HOLD = "hold"
    ABORT = "abort"


EVENT_ACTION = {
    "still": Action.ALLOW,
    "sneeze": Action.PAUSE,
    "nod": Action.PAUSE,
    "yawn": Action.PAUSE,
    "talking": Action.PAUSE,
    "head_turn": Action.HOLD,
    "body_adjust": Action.HOLD,
    "headset_adjust": Action.HOLD,
    "seizure": Action.ABORT,
}

# --- Thresholds ---
HOP_S = 0.25             # one classifier decision per hop
P_STILL_START = 0.80     # P(allow) needed to count a window as still
P_STILL_STOP = 0.50      # below this, a running sonication is stopped immediately
P_SEIZURE_ABORT = 0.50   # P(abort) that counts towards an abort
SEIZURE_ABORT_S = 1.0    # ...sustained this long (3/3 seizures, 0/21 false aborts held out)
PAUSE_CLEAR_S = 2.0      # still time required after a transient (PAUSE) event
HOLD_CLEAR_S = 5.0       # still time required after a displacement (HOLD) event
MAX_NAN_FRAC = 0.10      # more missing camera samples than this = no trustworthy signal
COOLDOWN_S = 15.0        # minimum gap between sonication bursts
SESSION_CAP = 10         # maximum bursts per session


@dataclass(frozen=True)
class GateState:
    """Everything the gate needs for one decision."""

    warmed_up: bool
    nan_frac: float
    p_still: float
    seconds_still: float
    required_still_s: float
    aborted: bool
    seconds_since_last_burst: float
    burst_count: int
    brain_state_ok: bool = True  # optional rule on brain state (e.g. workload); True = no such rule


def warmed_up(s: GateState) -> bool:
    """Feature history is long enough to trust (first 15 s of a scan are excluded)."""
    return bool(s.warmed_up)


def signal_ok(s: GateState) -> bool:
    """The cameras are delivering data (a dropout is treated as possible decoupling)."""
    return 0.0 <= s.nan_frac <= MAX_NAN_FRAC


def subject_still(s: GateState) -> bool:
    """The classifier is confident the subject is still right now."""
    return s.p_still >= P_STILL_START


def settled(s: GateState) -> bool:
    """Still for long enough since the last motion (2 s after PAUSE, 5 s after HOLD)."""
    return s.seconds_still >= s.required_still_s


def not_aborted(s: GateState) -> bool:
    """No seizure-like event this session."""
    return not s.aborted


def cooldown_elapsed(s: GateState) -> bool:
    return s.seconds_since_last_burst >= COOLDOWN_S


def under_session_cap(s: GateState) -> bool:
    return s.burst_count < SESSION_CAP


def brain_state_ok(s: GateState) -> bool:
    """Optional: the brain is in the state the protocol wants to stimulate in (concept only)."""
    return bool(s.brain_state_ok)


CONDITIONS = (
    ("warmed_up", warmed_up),
    ("signal_ok", signal_ok),
    ("subject_still", subject_still),
    ("settled", settled),
    ("not_aborted", not_aborted),
    ("cooldown_elapsed", cooldown_elapsed),
    ("under_session_cap", under_session_cap),
    ("brain_state_ok", brain_state_ok),
)


def may_sonicate(s: GateState) -> bool:
    return all(pred(s) for _name, pred in CONDITIONS)


def blocking_conditions(s: GateState) -> list[str]:
    return [name for name, pred in CONDITIONS if not pred(s)]


def must_stop(s: GateState) -> bool:
    """Stop a running burst now. Looser than starting (hysteresis) but immediate."""
    return s.aborted or not signal_ok(s) or s.p_still < P_STILL_STOP
