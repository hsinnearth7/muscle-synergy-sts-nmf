"""Gait120 level-walking strides for comparison with Clark et al. (2010).

A separate analysis track from the sit-to-stand pipeline: it reuses the
MCOS decoder, ``preprocess_emg`` and ``normalize_by_subject`` unchanged
and adds only what walking needs.

Stride definition
-----------------
Each ``LevelWalking/TrialXX/StepYY.TargetFrame`` pair is one right
heel-strike to the next right heel-strike (force-plate 20 N threshold,
Boo et al. 2025 p.5). Gait120 gives 1-2 strides per trial, 5 trials.

**Frame offset.** ``EMGs_raw`` of a trial is cropped to the trial's
``TotalFrame`` window: its length is always ``(TotalFrame[1] -
TotalFrame[0] + 1) * 20`` samples, and Boo's own segmented
``EMGs_filt`` (ProcessedData.mat) lines up with the raw EMG at
``(TargetFrame[0] - TotalFrame[0]) * 20`` samples (checked on S001,
S002, S011, S014). A stride therefore starts at sample
``(TargetFrame[0] - TotalFrame[0]) * 20``, not ``(TargetFrame[0] - 1) * 20``.

Time base
---------
Clark 2010 p.845: EMG "resampled at each 1% of the gait cycle" with
"t = no. of strides x 101". Here each stride envelope is sampled at
101 points from heel-strike (0 %) to the next heel-strike (100 %)
inclusive, by linear interpolation of the 2000 Hz envelope. The STS
pipeline uses 100 points and ``resample_poly``; the walking track
follows Clark instead.

Muscle mapping
--------------
Clark 2010 p.845 recorded TA, SO, MG, VM, RF, MH, LH and GM (gluteus
medius). Gait120 equivalents: TA=TA, SO=mean of the two soleus sites
(Gait120 SM, SL), MG=Gait120 GM (gastrocnemius medialis), VM=VM, RF=RF,
MH=ST (semitendinosus, one of the medial hamstrings), LH=BF. Gluteus
medius has no Gait120 channel, so the overlap set has 7 muscles.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from . import MUSCLE_NAMES
from .gait120 import EMG_TO_MOCAP, _extract_table_columns, _ref_id_from_opaque, _table_first_cell
from .gait120_mcos import load_function_workspace, parse_subsystem
from .normalize import normalize_by_subject

WALK_TASK = "LevelWalking"
WALK_CYCLE_POINTS = 101   # Clark 2010 p.845: "t = no. of strides x 101"

#: Clark 2010 muscle order as plotted in Fig. 4 (p.848).
CLARK_MUSCLES = ("TA", "SO", "MG", "VM", "RF", "LH", "MH", "GMED")
#: Clark muscle -> Gait120 channels (averaged when more than one).
CLARK_TO_GAIT120: dict[str, tuple[str, ...]] = {
    "TA": ("TA",),
    "SO": ("SM", "SL"),     # Gait120 SM/SL = soleus medialis / lateralis
    "MG": ("GM",),          # Gait120 GM = gastrocnemius medialis
    "VM": ("VM",),
    "RF": ("RF",),
    "LH": ("BF",),
    "MH": ("ST",),
    "GMED": (),             # gluteus medius: not recorded in Gait120
}
CLARK_OVERLAP = tuple(m for m in CLARK_MUSCLES if CLARK_TO_GAIT120[m])
NORMALIZATIONS = ("peak", "mvc")


@dataclass(frozen=True)
class WalkingTrial:
    subject_id: str
    trial_idx: int
    emg_raw: np.ndarray            # (n_samples, 12), cropped to total_frame
    total_frame: tuple             # (first, last) mocap frame, inclusive
    strides: tuple                 # ((hs_frame, next_hs_frame), ...) per step

    def stride_samples(self, step: int) -> tuple[int, int]:
        """Half-open EMG sample range covering heel-strike .. next heel-strike.

        The end includes the sample at the second heel-strike, so the
        slice spans 0 %..100 % of the stride inclusive.
        """
        s, e = self.strides[step]
        f0 = self.total_frame[0]
        if not (f0 <= s < e <= self.total_frame[1]):
            raise ValueError(
                f"[{self.subject_id} T{self.trial_idx} step {step + 1}] stride "
                f"frames {(s, e)} outside TotalFrame {self.total_frame}"
            )
        start = (s - f0) * EMG_TO_MOCAP
        end = (e - f0) * EMG_TO_MOCAP + 1
        if end > self.emg_raw.shape[0]:
            raise ValueError(
                f"[{self.subject_id} T{self.trial_idx}] stride end {end} beyond "
                f"EMG length {self.emg_raw.shape[0]}"
            )
        return start, end


@dataclass
class WalkingSubject:
    subject_id: str
    trials: list[WalkingTrial] = field(default_factory=list)
    mvc_per_muscle: np.ndarray | None = None

    @property
    def n_strides(self) -> int:
        return sum(len(t.strides) for t in self.trials)


def _frames(arr) -> tuple[int, int]:
    """MATLAB uint16 frame pair -> python ints (avoids uint16 overflow)."""
    a = np.asarray(arr).ravel().astype(np.int64)
    if a.size != 2:
        raise ValueError(f"expected a frame pair, got {a.tolist()}")
    return int(a[0]), int(a[1])


def _load_mvc(proc_path: Path, subject_id: str) -> np.ndarray | None:
    """Max over trials of ``LevelWalking.TrialXX.MVCs`` (same convention as STS)."""
    if not proc_path.exists():
        return None
    try:
        proc = loadmat(str(proc_path), squeeze_me=True, struct_as_record=False)
        task = proc[WALK_TASK]
        per_trial = [
            np.asarray(getattr(task, f"Trial0{t}").MVCs, dtype=np.float64).ravel()
            for t in range(1, 6) if hasattr(task, f"Trial0{t}")
        ]
        per_trial = [m for m in per_trial if m.size == len(MUSCLE_NAMES)]
        return np.max(np.stack(per_trial), axis=0) if per_trial else None
    except Exception as exc:
        warnings.warn(f"[{subject_id}] ProcessedData.mat MVC parse failed: {exc!r}",
                      RuntimeWarning, stacklevel=2)
        return None


def load_walking_subject(subject_dir: Path | str) -> WalkingSubject:
    """Load all level-walking trials, stride frames and MVCs for one subject."""
    subject_dir = Path(subject_dir)
    sid = subject_dir.name
    raw_path = subject_dir / "EMG" / "RawData.mat"
    pool = parse_subsystem(load_function_workspace(raw_path))
    top = loadmat(str(raw_path), squeeze_me=True, struct_as_record=False)
    task = top[WALK_TASK]
    trials = []
    for t_idx in range(1, 6):
        tr = getattr(task, f"Trial0{t_idx}", None)
        if tr is None:
            continue
        ref_id = _ref_id_from_opaque(tr.EMGs_raw[0])
        cell = _table_first_cell(ref_id)
        if cell >= len(pool.data_cells):
            raise IndexError(f"[{sid} T{t_idx}] ref_id={ref_id} beyond cell pool")
        emg = _extract_table_columns(pool.data_cells[cell], ref_id=ref_id)
        total = _frames(tr.TotalFrame)
        if emg.shape[0] != (total[1] - total[0] + 1) * EMG_TO_MOCAP:
            raise ValueError(
                f"[{sid} T{t_idx}] EMG length {emg.shape[0]} does not match "
                f"TotalFrame {total}; frame-offset assumption broken"
            )
        n_steps = int(np.asarray(tr.nSteps).ravel()[0])
        strides = tuple(_frames(getattr(tr, f"Step0{k}").TargetFrame)
                        for k in range(1, n_steps + 1))
        trials.append(WalkingTrial(sid, t_idx, emg, total, strides))
    mvc = _load_mvc(subject_dir / "EMG" / "ProcessedData.mat", sid)
    return WalkingSubject(subject_id=sid, trials=trials, mvc_per_muscle=mvc)


def resample_stride(envelope: np.ndarray, n_points: int = WALK_CYCLE_POINTS) -> np.ndarray:
    """Linear resampling of a (n_samples, C) stride to n_points, endpoints kept."""
    env = np.asarray(envelope, dtype=np.float64)
    if env.ndim != 2 or env.shape[0] < 2:
        raise ValueError(f"stride must be (n>=2, C); got {env.shape}")
    x_old = np.linspace(0.0, 1.0, env.shape[0])
    x_new = np.linspace(0.0, 1.0, n_points)
    return np.stack([np.interp(x_new, x_old, env[:, c]) for c in range(env.shape[1])], axis=1)


def map_to_clark(x: np.ndarray, names: tuple | list = tuple(MUSCLE_NAMES)) -> np.ndarray:
    """Map the last axis from Gait120 channels to ``CLARK_OVERLAP`` (7 muscles).

    Multi-channel equivalents (soleus) are averaged.
    """
    names = list(names)
    if x.shape[-1] != len(names):
        raise ValueError(f"last axis {x.shape[-1]} != {len(names)} channel names")
    cols = [np.mean(np.stack([x[..., names.index(g)] for g in CLARK_TO_GAIT120[m]]), axis=0)
            for m in CLARK_OVERLAP]
    return np.stack(cols, axis=-1)


def map_mvc_to_clark(mvc: np.ndarray) -> np.ndarray:
    """MVC vector in Clark-overlap order (soleus = mean of the two sites)."""
    return map_to_clark(np.asarray(mvc, dtype=np.float64)[None, :])[0]


def normalize_walking(
    cycles12: np.ndarray,
    method: str,
    muscle_set: str,
    mvc: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple]:
    """Amplitude-normalize one subject's strides and select the muscle set.

    Parameters
    ----------
    cycles12 : (n_strides, T, 12) raw-envelope strides in Gait120 order.
    method : 'peak' -- Clark 2010 p.845, each muscle divided by its peak
             over this subject's self-selected walking strides
             (``normalize_by_subject(method='max')``); applied after the
             muscle mapping so the averaged soleus also peaks at 1.
             'mvc' -- the STS pipeline's MVC normalization, applied to
             the 12 channels before mapping.
    muscle_set : 'all12' or 'clark7'.

    Returns (normalized cycles, muscle names).
    """
    if muscle_set not in ("all12", "clark7"):
        raise ValueError(f"unknown muscle_set {muscle_set!r}")
    if method not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {method!r}")
    if method == "mvc":
        if mvc is None:
            raise ValueError("method='mvc' requires an MVC vector")
        x = normalize_by_subject(cycles12, method="mvc", mvc=mvc)
        if muscle_set == "clark7":
            x = map_to_clark(x)
    else:
        x = map_to_clark(cycles12) if muscle_set == "clark7" else cycles12
        x = normalize_by_subject(x, method="max")
    names = CLARK_OVERLAP if muscle_set == "clark7" else tuple(MUSCLE_NAMES)
    return np.clip(x, 0.0, None), names


def cycles_to_V(cycles: np.ndarray) -> np.ndarray:
    """(n_strides, T, C) -> NMF matrix (C, n_strides * T), strides in order."""
    n, t, c = cycles.shape
    return cycles.reshape(n * t, c).T
