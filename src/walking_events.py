"""Gait events and Clark (2010) gait regions for Gait120 level-walking strides.

Gait120 gives each level-walking stride as a ``StepXX.TargetFrame`` pair
(right heel-strike to the next right heel-strike, detected from the force
plate with a 20 N vertical-GRF threshold; Boo et al. 2025 p.5). It does
not store toe-off or contralateral events in ``RawData.mat``, but Clark
et al. (2010) p.846 test VAF in six regions of the gait cycle:

    1) first double support, 2) first half of ipsilateral single leg
    stance, 3) second half of ipsilateral single leg stance, 4) second
    double support, 5) first half of ipsilateral swing, and 6) second
    half of ipsilateral swing.

Those boundaries need three events inside each right stride: left
toe-off, left heel-strike and right toe-off. They are detected here from
the per-stride ``.trc`` marker files with the coordinate-based method of
Zeni et al. (2008): heel-strike is the frame where the heel marker is
most anterior relative to the pelvis, toe-off the frame where the toe
marker is most posterior. The force plate ``.mot`` files (S011-S020
only; Boo 2025 p.6) are used to check the right toe-off independently.

Regions are given as integer labels 1..6 on the ``n_points`` time base
of a resampled stride (0 % ... 100 %).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Search windows (fraction of the stride) for each event. Wide enough to
#: cover normal walking (left toe-off ~10 %, left heel-strike ~50 %,
#: right toe-off ~60 %) while keeping the three windows ordered.
LEFT_TO_WINDOW = (0.0, 0.35)
LEFT_HS_WINDOW = (0.30, 0.70)
RIGHT_TO_WINDOW = (0.45, 0.85)

PELVIS_MARKERS = ("LASI", "RASI", "LPSI", "RPSI")
#: TRC vertical axis is Y (OpenSim convention, Boo 2025 p.5); X and Z are
#: horizontal and the walking direction is whichever moves the pelvis most.
VERTICAL_AXIS = 1
FORCE_THRESHOLD_N = 20.0   # Boo 2025 p.5: heel-strike / toe-off at 20 N vGRF
N_REGIONS = 6


@dataclass(frozen=True)
class TrcData:
    """Marker trajectories of one stride: ``markers[name]`` is (n_frames, 3)."""

    start_frame: int
    rate: float
    markers: dict

    @property
    def n_frames(self) -> int:
        return next(iter(self.markers.values())).shape[0]


@dataclass(frozen=True)
class StrideEvents:
    """Event times inside one right stride, as fractions of the stride (0..1)."""

    left_toe_off: float
    left_heel_strike: float
    right_toe_off: float

    def is_ordered(self) -> bool:
        return 0.0 < self.left_toe_off < self.left_heel_strike < self.right_toe_off < 1.0


def read_trc(path: Path | str) -> TrcData:
    """Parse a Gait120 ``.trc`` file (tab separated, 5 header lines).

    Missing marker samples are returned as NaN.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 6 or not lines[0].startswith("PathFileType"):
        raise ValueError(f"{path}: not a TRC file")
    keys = lines[1].split("\t")
    vals = lines[2].split("\t")
    header = dict(zip(keys, vals))
    rate = float(header["DataRate"])
    start_frame = int(float(header["OrigDataStartFrame"]))
    names = [n for n in lines[3].split("\t")[2:] if n.strip()]
    rows = []
    for ln in lines[5:]:
        if not ln.strip():
            continue
        fields = ln.split("\t")
        nums = [float(f) if f.strip() else np.nan for f in fields[2:2 + 3 * len(names)]]
        nums += [np.nan] * (3 * len(names) - len(nums))
        rows.append(nums)
    if not rows:
        raise ValueError(f"{path}: no data rows")
    data = np.asarray(rows, dtype=np.float64)
    markers = {n: data[:, 3 * i:3 * i + 3] for i, n in enumerate(names)}
    return TrcData(start_frame=start_frame, rate=rate, markers=markers)


def walking_direction(pelvis: np.ndarray) -> np.ndarray:
    """Unit horizontal vector of pelvis progression over the stride."""
    disp = pelvis[-1] - pelvis[0]
    disp[VERTICAL_AXIS] = 0.0
    horiz = [a for a in range(3) if a != VERTICAL_AXIS]
    axis = max(horiz, key=lambda a: abs(disp[a]))
    if disp[axis] == 0.0:
        raise ValueError("pelvis did not move; cannot define walking direction")
    out = np.zeros(3)
    out[axis] = np.sign(disp[axis])
    return out


def _arg_in_window(x: np.ndarray, window: tuple, mode: str) -> float:
    """Fractional index (0..1) of the max/min of x inside a fractional window."""
    n = x.size
    lo = int(np.floor(window[0] * (n - 1)))
    hi = int(np.ceil(window[1] * (n - 1)))
    seg = x[lo:hi + 1]
    if np.all(np.isnan(seg)):
        raise ValueError("marker data missing in event window")
    idx = np.nanargmax(seg) if mode == "max" else np.nanargmin(seg)
    return (lo + int(idx)) / (n - 1)


def detect_stride_events(trc: TrcData) -> StrideEvents:
    """Zeni et al. (2008) coordinate events inside one right stride.

    The TRC file must span exactly one right heel-strike to the next
    (Gait120 segments it that way), so frame 0 and the last frame are
    the two right heel-strikes.
    """
    m = trc.markers
    missing = [k for k in (*PELVIS_MARKERS, "LHEE", "LTOE", "RTOE") if k not in m]
    if missing:
        raise ValueError(f"TRC lacks markers {missing}")
    pelvis = np.nanmean(np.stack([m[k] for k in PELVIS_MARKERS]), axis=0)
    d = walking_direction(pelvis)

    def rel(name: str) -> np.ndarray:
        return (m[name] - pelvis) @ d

    ev = StrideEvents(
        left_toe_off=_arg_in_window(rel("LTOE"), LEFT_TO_WINDOW, "min"),
        left_heel_strike=_arg_in_window(rel("LHEE"), LEFT_HS_WINDOW, "max"),
        right_toe_off=_arg_in_window(rel("RTOE"), RIGHT_TO_WINDOW, "min"),
    )
    if not ev.is_ordered():
        raise ValueError(f"events out of order: {ev}")
    return ev


def stride_speed(trc: TrcData) -> float:
    """Mean pelvis progression speed over the stride (m/s; TRC is in mm)."""
    pelvis = np.nanmean(np.stack([trc.markers[k] for k in PELVIS_MARKERS]), axis=0)
    d = walking_direction(pelvis)
    dist_mm = float((pelvis[-1] - pelvis[0]) @ d)
    dur_s = (trc.n_frames - 1) / trc.rate
    return dist_mm / 1000.0 / dur_s


def region_labels(events: StrideEvents, n_points: int = 101) -> np.ndarray:
    """Clark (2010) p.846 six-region label (1..6) for each of n_points samples.

    Sample i sits at fraction i / (n_points - 1). Boundaries: left
    toe-off ends region 1; the midpoint of single stance splits 2/3;
    left heel-strike starts region 4; right toe-off starts region 5;
    the midpoint of swing splits 5/6.
    """
    if not events.is_ordered():
        raise ValueError(f"events out of order: {events}")
    t = np.arange(n_points) / (n_points - 1)
    mid_stance = 0.5 * (events.left_toe_off + events.left_heel_strike)
    mid_swing = 0.5 * (events.right_toe_off + 1.0)
    edges = [events.left_toe_off, mid_stance, events.left_heel_strike,
             events.right_toe_off, mid_swing]
    return 1 + np.searchsorted(np.asarray(edges), t, side="right")


def read_mot_vertical(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Return (time, vGRF) from a Gait120 ``.mot``; vGRF shape (n, n_plates).

    OpenSim convention: vertical force is ``ground_force<i>_vy``.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        h = next(i for i, ln in enumerate(lines) if ln.strip() == "endheader")
    except StopIteration as exc:
        raise ValueError(f"{path}: no 'endheader' line") from exc
    cols = lines[h + 1].split()
    data = np.loadtxt(lines[h + 2:], dtype=np.float64, ndmin=2)
    vy = [i for i, c in enumerate(cols) if c.endswith("_vy") and "force" in c]
    if not vy:
        raise ValueError(f"{path}: no vertical force columns")
    return data[:, 0], data[:, vy]


def force_plate_right_toe_off(
    vgrf: np.ndarray, thr: float = FORCE_THRESHOLD_N
) -> float | None:
    """Right toe-off (fraction of stride) from the plate loaded at stride start.

    The right plate is the one loaded within the first 2 % of the stride;
    if both plates are loaded (left foot still on the other plate), the
    one with the lower force at the first sample (just struck) is taken.
    Returns None when no plate is loaded at stride start (right foot not
    on a plate) or when the load never drops below ``thr`` afterwards.
    """
    head = vgrf[: max(1, vgrf.shape[0] // 50)]
    loaded = np.flatnonzero(head.max(axis=0) > thr)
    if loaded.size == 0:
        return None
    plate = loaded[np.argmin(vgrf[0, loaded])]
    f = vgrf[:, plate]
    peak = int(np.argmax(f))
    below = np.flatnonzero(f[peak:] < thr)
    if below.size == 0:
        return None
    return float(peak + below[0]) / (vgrf.shape[0] - 1)
