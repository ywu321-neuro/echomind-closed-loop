"""Causal sliding-window features over the 16-camera BFI/BVI stream.

Everything here only looks backwards in time, so the exact same code runs offline
(replaying a CSV, for training) and online (fed frame by frame from the live app).

Each hop (default 0.25 s) we look at the last `window_s` seconds (default 2 s) and
compute, separately for BFI and BVI across the 16 cameras:

  sd / range / mean|d/dt| / max|d/dt|   motion energy (head turns, nods, talking)
  cardiac band power (0.5-2.5 Hz)       the pulse; flattens out during the seizure
  high band power (3-15 Hz)             shaking / tremor
  level shift vs the preceding 10 s     contact change (headset / body adjust)
  derivative correlation across cams    motion hits every camera at once
  left/right asymmetry                  one-sided movements

Each feature is given twice: as is (log), and relative to its own median over
the previous 60 s. The relative copy is what makes the model transfer between
scans, because absolute levels differ with sensor placement.
"""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np

from .data import FS_HZ, Scan

EPS = 1e-6

_POSITIVE = (
    "sd_med", "sd_max", "range_med", "dabs_med", "dmax_med", "dmax_max",
    "cardiac_med", "high_med", "high_ratio_med", "shift_med", "shift_max",
)
_SIGNED = ("dcorr", "lr_asym", "slope", "pulse_ac")

# A window "has motion" when the pulse waveform breaks up or BFI |d/dt| jumps above
# its running median. Picked from the feature traces of all three scans (see README).
ACTIVE_DABS_REL = 0.30   # log-ratio of BFI |d/dt| to its 60 s median (x1.35)
ACTIVE_PULSE_AC = 0.30   # pulse autocorrelation; ~0.48 when still
GAP_FILL_S = 1.0         # dips shorter than this don't end a motion episode

# Slower context: a seizure is told apart from a sneeze mostly by how long it lasts.
CONTEXT_S = 6.0
_CONTEXT_OF = ("bfi_dabs_med_rel", "bfi_pulse_ac", "bfi_high_med_rel", "bvi_sd_med_rel",
               "bvi_shift_med", "bfi_slope", "bfi_dcorr")


# Optional (extended=True): did the level change *and stay changed*? A headset adjustment
# moves the sensors, so each camera settles at a new level (some up, some down); a sneeze
# or nod comes back to where it was. Compared against 12-32 s ago, i.e. before the event.
LONG_REF_S = 30.0
_LONG = ("shift_long_med", "shift_long_max", "shift_long_disagree", "shift_long_lr_asym")


def _base_names() -> list[str]:
    base = [f"{sig}_{f}" for sig in ("bfi", "bvi") for f in _POSITIVE + _SIGNED]
    return base + [f"{n}_rel" for n in base]


def feature_names(extended: bool = False) -> list[str]:
    context = [f"{n}_ctx{CONTEXT_S:g}s" for n in _CONTEXT_OF]
    names = _base_names() + context + ["motion_run_s", "motion_frac_ctx", "nan_frac"]
    if extended:
        names += [f"{sig}_{f}" for sig in ("bfi", "bvi") for f in _LONG] + ["bvi_vs_bfi_dabs"]
    return names


def motion_active(dabs_rel: np.ndarray | float, pulse_ac: np.ndarray | float):
    return (np.asarray(dabs_rel) > ACTIVE_DABS_REL) | (np.asarray(pulse_ac) < ACTIVE_PULSE_AC)


@dataclass
class FeatureFrame:
    t: float              # time of the newest sample in the window
    x: np.ndarray         # (n_features,)
    ready: bool           # False during warm-up (history too short to trust)
    nan_frac: float       # fraction of missing samples in the window, among the cameras that have
                          # delivered data this session (cameras off in the mask don't count)


class OnlineFeatureExtractor:
    """Push one frame at a time; get a FeatureFrame every hop."""

    def __init__(self, fs: float = FS_HZ, window_s: float = 2.0, hop_s: float = 0.25,
                 level_ref_s: float = 10.0, history_s: float = 60.0, warmup_s: float = 15.0,
                 extended: bool = False):
        self.fs = fs
        self.win = int(round(window_s * fs))
        self.hop = int(round(hop_s * fs))
        self.ref = int(round(level_ref_s * fs))
        self.warmup_s = warmup_s
        self.hop_s = hop_s
        self.extended = extended
        self.long = int(round(LONG_REF_S * fs)) if extended else 0
        self._buf: deque[np.ndarray] = deque(maxlen=self.win + self.ref + self.long)
        self._hist: deque[np.ndarray] = deque(maxlen=int(history_s / hop_s))
        self._ctx: deque[np.ndarray] = deque(maxlen=int(CONTEXT_S / hop_s))
        self._last_valid: np.ndarray | None = None
        self._seen = np.zeros(32, bool)  # (signal, side, camera) slots that have delivered data
        self._n = 0
        self._t0: float | None = None
        self._run_s = 0.0      # how long the current motion episode has lasted
        self._quiet_s = 0.0    # how long since motion was last seen
        n_base = 2 * (len(_POSITIVE) + len(_SIGNED))
        self._is_pos = np.array([n.split("_", 1)[1] in _POSITIVE for n in _base_names()[:n_base]])
        base = _base_names()
        self._ctx_idx = [base.index(n) for n in _CONTEXT_OF]
        self._dabs_idx = base.index("bfi_dabs_med_rel")
        self._pulse_idx = base.index("bfi_pulse_ac")
        freqs = np.fft.rfftfreq(self.win, 1 / fs)
        self._cardiac = (freqs >= 0.5) & (freqs <= 2.5)
        self._high = (freqs >= 3.0) & (freqs <= 15.0)
        self._hann = np.hanning(self.win)[:, None]

    def push(self, t: float, bfi: np.ndarray, bvi: np.ndarray) -> FeatureFrame | None:
        """bfi, bvi: (2, 8) arrays for one frame (NaN where a camera has no sample)."""
        if self._t0 is None:
            self._t0 = t
        raw = np.concatenate([np.ravel(bfi), np.ravel(bvi)]).astype(float)
        missing = ~np.isfinite(raw)
        self._seen |= ~missing
        if self._last_valid is None:
            self._last_valid = np.where(missing, np.nan, raw)
        # Carry the last good value forward so a dropout does not look like motion;
        # the dropout itself is reported through nan_frac.
        filled = np.where(missing, self._last_valid, raw)
        self._last_valid = filled
        self._buf.append(np.concatenate([filled, missing.astype(float)]))
        self._n += 1
        if len(self._buf) < self.win or self._n % self.hop:
            return None
        return self._compute(t)

    def _compute(self, t: float) -> FeatureFrame:
        # Flat or missing cameras make some statistics NaN; those become 0 below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._compute_inner(t)

    def _compute_inner(self, t: float) -> FeatureFrame:
        buf = np.asarray(self._buf)
        vals, miss = buf[:, :32], buf[-self.win:, 32:]
        cur, ref = vals[-self.win:], vals[-(self.win + self.ref):-self.win]
        feats = []
        for k in (slice(0, 16), slice(16, 32)):
            feats.append(self._signal_features(cur[:, k], ref[:, k] if len(ref) >= self.fs else None))
        base = np.concatenate(feats)

        logged = np.where(self._is_pos, np.log(np.abs(base) + EPS), base)
        if len(self._hist) >= 8:
            rel = logged - np.nanmedian(np.asarray(self._hist), axis=0)
        else:
            rel = np.zeros_like(logged)
        self._hist.append(logged)
        frame = np.nan_to_num(np.concatenate([logged, rel]), nan=0.0, posinf=0.0, neginf=0.0)

        active = bool(motion_active(frame[self._dabs_idx], frame[self._pulse_idx]))
        if active:
            self._run_s = self._run_s + self.hop_s if self._quiet_s < GAP_FILL_S else self.hop_s
            self._quiet_s = 0.0
        else:
            self._quiet_s += self.hop_s
            if self._quiet_s >= GAP_FILL_S:
                self._run_s = 0.0
        self._ctx.append(np.append(frame[self._ctx_idx], active))
        ctx = np.asarray(self._ctx).mean(0)

        nan_frac = float(miss.mean())  # model input: unchanged definition, over all 16 slots
        x = np.concatenate([frame, ctx[:-1], [self._run_s, ctx[-1], nan_frac]])
        # for the gate's dropout check: only cameras that are switched on (8 of 16 in the app exports)
        gate_nan = float(miss[:, self._seen].mean()) if self._seen.any() else 1.0
        if self.extended:
            old = vals[:-(self.win + self.ref)]
            long = [self._long_shift_features(cur[:, k], old[:, k] if len(old) >= 5 * self.fs else None)
                    for k in (slice(0, 16), slice(16, 32))]
            n = len(_POSITIVE) + len(_SIGNED)
            dabs = _POSITIVE.index("dabs_med")
            # contact changes move the light level (BVI) more than the speckle (BFI)
            ratio = logged[n + dabs] - logged[dabs]
            x = np.concatenate([x, *long, [ratio]])
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return FeatureFrame(t=t, x=x, ready=(t - self._t0) >= self.warmup_s, nan_frac=gate_nan)

    def _long_shift_features(self, x: np.ndarray, old: np.ndarray | None) -> np.ndarray:
        """x: (win, 16) now; old: 12-32 s ago. Per-camera shift in units of that camera's spread."""
        if old is None:
            return np.zeros(len(_LONG))
        with np.errstate(invalid="ignore", divide="ignore"):
            med = np.nanmedian(old, axis=0)
            mad = np.nanmedian(np.abs(old - med), axis=0) * 1.4826
            s = (np.nanmean(x, axis=0) - med) / (mad + 0.05)
            a = np.abs(s)
            big = np.isfinite(s) & (a > 1)
            # 0 when every shifted camera moved the same way, 1 when split evenly
            disagree = 1 - abs(np.mean(np.sign(s[big]))) if big.sum() >= 2 else 0.0
            lr = np.log((np.nanmedian(a[:8]) + EPS) / (np.nanmedian(a[8:]) + EPS))
        return np.array([np.log1p(np.nanmedian(a)), np.log1p(np.nanmax(a)), disagree, lr])

    def _signal_features(self, x: np.ndarray, ref: np.ndarray | None) -> np.ndarray:
        """x: (win, 16) one signal (BFI or BVI) across cameras, cols 0-7 left, 8-15 right."""
        with np.errstate(invalid="ignore", divide="ignore"):
            xd = x - np.nanmean(x, axis=0)
            sd = np.nanstd(xd, axis=0)
            rng = np.nanmax(x, axis=0) - np.nanmin(x, axis=0)
            d = np.diff(x, axis=0)
            dabs = np.abs(d)
            p = np.abs(np.fft.rfft(np.nan_to_num(xd) * self._hann, axis=0)) ** 2
            cardiac = p[self._cardiac].sum(0)
            high = p[self._high].sum(0)
            if ref is not None:
                ref_med = np.nanmedian(ref, axis=0)
                ref_mad = np.nanmedian(np.abs(ref - ref_med), axis=0) * 1.4826
                shift = np.abs(np.nanmean(x, axis=0) - ref_med) / (ref_mad + 0.05)
            else:
                shift = np.zeros(x.shape[1])
            cc = np.corrcoef(np.nan_to_num(d).T)
            dcorr = np.nanmean(cc[np.triu_indices_from(cc, 1)])
            lr_asym = np.log((np.nanmedian(sd[:8]) + EPS) / (np.nanmedian(sd[8:]) + EPS))
            m = np.nanmean(x, axis=1)
            slope = np.polyfit(np.arange(len(m)) / self.fs, m, 1)[0] / (np.nanstd(m) + 0.05)
            pulse_ac = _pulse_autocorr(m - m.mean(), self.fs)
        return np.array([
            np.nanmedian(sd), np.nanmax(sd), np.nanmedian(rng),
            np.nanmedian(dabs.mean(0)), np.nanmedian(dabs.max(0)), np.nanmax(dabs.max(0)),
            np.nanmedian(cardiac), np.nanmedian(high), np.nanmedian(high / (cardiac + EPS)),
            np.nanmedian(shift), np.nanmax(shift),
            dcorr, lr_asym, slope, pulse_ac,
        ])


def _pulse_autocorr(m: np.ndarray, fs: float) -> float:
    """Peak autocorrelation at heart-rate lags (0.5-1.25 s): high when the pulse is clean."""
    denom = float(m @ m)
    if denom <= EPS:
        return 0.0
    lags = range(int(0.5 * fs), min(int(1.25 * fs), len(m) - 10))
    return max((float(m[:-k] @ m[k:]) / denom for k in lags), default=0.0)


def extract_scan(scan: Scan, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay a whole scan through the online extractor. Returns (t, X, ready)."""
    fx = OnlineFeatureExtractor(**kwargs)
    ts, xs, ready = [], [], []
    for i in range(len(scan.t)):
        f = fx.push(scan.t[i], scan.bfi[i], scan.bvi[i])
        if f is not None:
            ts.append(f.t)
            xs.append(f.x)
            ready.append(f.ready)
    return np.array(ts), np.array(xs), np.array(ready)
