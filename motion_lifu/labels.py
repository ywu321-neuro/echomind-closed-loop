"""Turn the 20 s block annotations into per-window training labels.

The annotation says *which* event happens in each 20 s block, but the movement itself
only lasts a few seconds (a sneeze is ~2 s; the seizure ~10 s), and the rest of the
block looks like baseline. Labelling the whole block "sneeze" would mostly teach the
model that quiet signal means sneeze. So inside each block:

  - windows with clear motion (pulse waveform broken up, or BFI derivative energy
    well above its running median)  -> that block's event
  - windows that are clearly quiet  -> "still"
  - anything in between             -> -1 (left out of training and scoring)

The first `warmup_s` seconds of every scan are left out: the processing pipeline is
still settling there (Test Annotations.md warns about the first 15 s).

Caveat: the motion/quiet split uses two of the model's own input features, so how well
the model separates motion from still is partly baked in. Which *event* a burst is
(sneeze vs nod vs seizure) comes only from the annotation.
"""

from __future__ import annotations

import numpy as np

from .data import BLOCK_S, EVENTS, block_event
from .features import ACTIVE_DABS_REL, ACTIVE_PULSE_AC, GAP_FILL_S, feature_names, motion_active

STILL = EVENTS.index("still")

QUIET_DABS_REL = 0.15
QUIET_PULSE_AC = 0.38
STILL_PULSE_AC = 0.48  # typical pulse autocorrelation with no motion

# People did not switch exactly on the 20 s marks. Each switch is moved to the quietest
# moment within SEARCH_S of its mark (the gap between two movement bursts).
SEARCH_S = 7.0
MIN_BLOCK_S = 8.0
SMOOTH_S = 2.0


def motion_score(X: np.ndarray) -> np.ndarray:
    """Continuous version of motion_active: above 1 means moving."""
    names = feature_names()
    dabs = X[:, names.index("bfi_dabs_med_rel")] / ACTIVE_DABS_REL
    pulse = (STILL_PULSE_AC - X[:, names.index("bfi_pulse_ac")]) / (STILL_PULSE_AC - ACTIVE_PULSE_AC)
    return np.maximum(dabs, pulse)


def find_boundaries(t: np.ndarray, X: np.ndarray, hop_s: float = 0.25) -> np.ndarray:
    """Start time of each event block plus the end of the last one (len(EVENTS) + 1 values)."""
    k = max(1, int(SMOOTH_S / hop_s))
    score = np.convolve(motion_score(X), np.ones(k) / k, mode="same")
    bounds = [0.0]
    for i in range(1, len(EVENTS) + 1):
        nominal = i * BLOCK_S
        m = (np.abs(t - nominal) <= SEARCH_S) & (t >= bounds[-1] + MIN_BLOCK_S)
        if not m.any():
            bounds.append(min(nominal, t[-1]))
            continue
        # tiny pull toward the nominal mark breaks ties inside long quiet stretches
        j = np.argmin(score[m] + 0.02 * np.abs(t[m] - nominal))
        bounds.append(float(t[m][j]))
    return np.array(bounds)


def motion_masks(X: np.ndarray, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    names = feature_names()
    dabs = X[:, names.index("bfi_dabs_med_rel")]
    pulse = X[:, names.index("bfi_pulse_ac")]
    active = motion_active(dabs, pulse)
    quiet = (dabs < QUIET_DABS_REL) & (pulse > QUIET_PULSE_AC)
    active = _fill_gaps(active, int(GAP_FILL_S / hop_s))
    return active, quiet & ~active


def refine_labels(t: np.ndarray, X: np.ndarray, ready: np.ndarray,
                  bounds: np.ndarray | None = None) -> np.ndarray:
    """bounds: from find_boundaries(); None uses the fixed 20 s blocks."""
    active, quiet = motion_masks(X)
    if bounds is None:
        block, outside = block_event(t), np.zeros(len(t), bool)
    else:
        block = np.searchsorted(bounds, t, side="right") - 1
        outside = (block < 0) | (block >= len(EVENTS))
        block = np.clip(block, 0, len(EVENTS) - 1)
    y = np.full(len(t), -1)
    y[quiet] = STILL
    moving = active & (block != STILL)
    y[moving] = block[moving]
    y[~ready | outside] = -1
    return y


def _fill_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    idx = np.flatnonzero(mask)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            out[a:b] = True
    return out
