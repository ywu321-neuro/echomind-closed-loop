"""Loading Open-Motion scans and the event annotations from Test Annotations.md."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FS_HZ = 40.0
SIDES = ("left", "right")
N_CAMS = 8

# Test Annotations.md: every scan runs the same protocol, one event per 20 s block.
EVENTS = (
    "still",           # 0-20 s  BASELINE (STILL)
    "sneeze",          # 20-40
    "head_turn",       # 40-60
    "nod",             # 60-80
    "seizure",         # 80-100
    "yawn",            # 100-120
    "body_adjust",     # 120-140
    "headset_adjust",  # 140-160
    "talking",         # 160-180
)
BLOCK_S = 20.0

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "owDANMOVEMENT022526"


@dataclass
class Scan:
    name: str          # e.g. "S1"
    t: np.ndarray      # (T,) seconds
    bfi: np.ndarray    # (T, 2, 8)  [time, side, camera]
    bvi: np.ndarray    # (T, 2, 8)


def load_scan(path: str | Path) -> Scan:
    """Read a *_bfi_results.csv into (time, side, camera) arrays."""
    path = Path(path)
    df = pd.read_csv(path)
    times = np.sort(df["time_s"].unique())
    t_idx = np.searchsorted(times, df["time_s"].to_numpy())
    s_idx = df["side"].map({s: i for i, s in enumerate(SIDES)}).to_numpy()
    c_idx = df["camera"].to_numpy().astype(int)
    bfi = np.full((len(times), 2, N_CAMS), np.nan)
    bvi = np.full((len(times), 2, N_CAMS), np.nan)
    bfi[t_idx, s_idx, c_idx] = df["BFI"].to_numpy()
    bvi[t_idx, s_idx, c_idx] = df["BVI"].to_numpy()
    m = re.search(r"(S\d+)_\d{8}_\d{6}", path.name)
    return Scan(name=m.group(1) if m else path.stem, t=times, bfi=bfi, bvi=bvi)


def find_scans(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[Path]:
    return sorted(Path(data_dir).glob("*_bfi_results.csv"))


# Same motion protocol (Test Annotations.md), five people. The Oct 24 recordings are
# app exports (corrected CSV, cameras 2/3/6/7 per side); Dan's are older bfi_results files.
EXPORT_DIR = DEFAULT_DATA_DIR.parent / "openmotion data collection"
SUBJECTS = {
    "eliza": [EXPORT_DIR / "20261024_191222_owELIZA_export.csv"],
    "bruno": [EXPORT_DIR / "20261024_191653_owELIZA_export.csv"],  # notes: "final for Burno"
    "sophie": [EXPORT_DIR / "20261024_192256_owSOPHIE_export.csv"],
    "amy": [EXPORT_DIR / "20261024_192856_owAMY_export.csv"],
    "dan": find_scans(),
}
# Cameras recorded in the exports (0-based; l2/l3/l6/l7 in the CSV = mask 0x66). Every
# subject is restricted to these so the features mean the same thing across people.
SHARED_CAMS = (1, 2, 5, 6)
MIN_LIGHT = 10.0  # mean counts below this: too dark for usable BFI (see cog vs scroll analysis)


def load_export(path: str | Path, name: str | None = None, min_light: float = MIN_LIGHT) -> Scan:
    """Read an app export (frame_id, timestamp_s, {bfi,bvi,mean,...}_{l,r}{1..8}) into a Scan.

    Cameras that are not recorded, or whose mean light is below min_light, are left as NaN.
    """
    path = Path(path)
    df = pd.read_csv(path)
    t = (df["timestamp_s"] - df["timestamp_s"].iloc[0]).to_numpy()
    bfi = np.full((len(t), 2, N_CAMS), np.nan)
    bvi = np.full((len(t), 2, N_CAMS), np.nan)
    for s, side in enumerate("lr"):
        for c in range(N_CAMS):
            col = f"{side}{c + 1}"
            if f"bfi_{col}" not in df or df[f"bfi_{col}"].isna().all():
                continue
            if df[f"mean_{col}"].mean() < min_light:
                print(f"  {path.name}: {col} dropped, mean light {df[f'mean_{col}'].mean():.1f}")
                continue
            bfi[:, s, c] = df[f"bfi_{col}"].to_numpy()
            bvi[:, s, c] = df[f"bvi_{col}"].to_numpy()
    return Scan(name=name or path.stem, t=t, bfi=bfi, bvi=bvi)


def load_any(path: str | Path, name: str | None = None, cams: tuple[int, ...] | None = SHARED_CAMS,
             min_light: float = MIN_LIGHT) -> Scan:
    """Load either file format, keeping only `cams` (None = all)."""
    path = Path(path)
    scan = load_scan(path) if path.name.endswith("_bfi_results.csv") else load_export(path, min_light=min_light)
    if name:
        scan.name = name
    if cams is not None:
        drop = [c for c in range(N_CAMS) if c not in cams]
        scan.bfi[:, :, drop] = np.nan
        scan.bvi[:, :, drop] = np.nan
    return scan


def block_event(t: np.ndarray) -> np.ndarray:
    """Annotated event index for each time (which 20 s block it falls in)."""
    return np.clip((np.asarray(t) // BLOCK_S).astype(int), 0, len(EVENTS) - 1)
