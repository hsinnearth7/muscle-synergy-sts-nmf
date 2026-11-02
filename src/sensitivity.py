"""Helpers for the sensitivity analyses (per-subject fits, unit-variance scaling).

Reuses ``fit_nmf_sweep`` / ``select_k_clark_dual`` / VAF from the main
pipeline; this module only adds the data-splitting, row-scaling, and
summary logic needed to ask whether the pooled result is an artifact of
(a) pooling subjects or (b) amplitude weighting of the VAF.
"""

from __future__ import annotations

import numpy as np

from . import CYCLE_POINTS
from .align import _cosine, align_synergies
from .nmf_fit import NMFResult
from .vaf import global_vaf, per_muscle_vaf

CLARK_IMPROVEMENT_THR = 0.05  # Clark 2010: stop when an added module improves VAF < 5%
DEFAULT_REPORT_K = 4  # fixed order of the original sensitivity outputs


def report_suffix(k: int) -> str:
    """File-name suffix for sensitivity outputs reported at fixed order k.

    k = 4 keeps the original, unsuffixed file names; any other k is
    written alongside them (e.g. ``sensitivity_per_subject_k3.txt``).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return "" if k == DEFAULT_REPORT_K else f"_k{k}"


def split_by_subject(
    V: np.ndarray,
    subject_ids: list[str] | np.ndarray,
    cycle_points: int = CYCLE_POINTS,
) -> dict[str, np.ndarray]:
    """Split the pooled V (n_muscles, n_cycles * cycle_points) per subject.

    ``subject_ids`` has one entry per cycle, in the column order of V.
    """
    ids = np.asarray(subject_ids)
    if V.shape[1] != len(ids) * cycle_points:
        raise ValueError(
            f"V has {V.shape[1]} columns but {len(ids)} cycles x "
            f"{cycle_points} points = {len(ids) * cycle_points}"
        )
    out: dict[str, np.ndarray] = {}
    for sid in dict.fromkeys(ids.tolist()):  # preserves first-seen order
        cols = np.concatenate([
            np.arange(i * cycle_points, (i + 1) * cycle_points)
            for i in np.flatnonzero(ids == sid)
        ])
        out[str(sid)] = V[:, cols]
    return out


def row_scale_factors(V: np.ndarray, method: str = "std") -> np.ndarray:
    """Per-muscle scale factors: 'std' (unit variance, data kept
    non-negative, i.e. not centered) or 'rms' (unit root-mean-square)."""
    if method == "std":
        s = V.std(axis=1)
    elif method == "rms":
        s = np.sqrt(np.mean(V ** 2, axis=1))
    else:
        raise ValueError(f"unknown scaling method {method!r}")
    if np.any(s <= 0):
        raise ValueError("a muscle row has zero scale; cannot normalize")
    return s


def scale_rows(V: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Return V with each row divided by its scale factor (no centering)."""
    return V / scale[:, None]


def unscale_W(W: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Map W fitted on scaled data back to original amplitude units."""
    return W * scale[:, None]


def dominant_component(W: np.ndarray, H: np.ndarray) -> np.ndarray:
    """For each muscle, index of the component contributing the most
    energy, W[m, c] * ||H[c]||. Removes the W/H scale ambiguity."""
    contrib = W * np.linalg.norm(H, axis=1)[None, :]
    return np.argmax(contrib, axis=1)


def vl_vm_separated(W: np.ndarray, H: np.ndarray, vl: int, vm: int) -> bool:
    """True if VL and VM have different dominant components."""
    dom = dominant_component(W, H)
    return bool(dom[vl] != dom[vm])


def component_cosines(
    W_ref: np.ndarray, W_other: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian-match W_other to W_ref; return (matched cosines, permutation)."""
    permuted, col_ind = align_synergies(W_ref, W_other)
    cos = np.array(
        [_cosine(W_ref[:, c], permuted[:, c]) for c in range(W_ref.shape[1])]
    )
    return cos, col_ind


def clark_improvement_k(
    values_by_k: dict[int, float],
    thr: float = CLARK_IMPROVEMENT_THR,
) -> int:
    """Smallest k whose next module improves the metric by < thr (absolute).

    The metric is compared as a whole between k and k + 1 (for the
    per-muscle variant, the minimum per-muscle VAF at each k, whichever
    muscle holds it). This differs from
    ``walking_analysis.select_k_clark_literal``, which tracks the muscle
    or region that is worst at k and stops on a gain <= 0.05. Falls back
    to the largest k when every step improves by >= thr.
    """
    ks = sorted(values_by_k)
    for a, b in zip(ks[:-1], ks[1:]):
        if values_by_k[b] - values_by_k[a] < thr:
            return a
    return ks[-1]


def rescaled_metrics(
    V: np.ndarray, res: NMFResult, scale: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Global and per-muscle VAF of a scaled-space fit, evaluated in the
    original amplitude space. Returns (global, per_muscle, W_original)."""
    W0 = unscale_W(res.W, scale)
    return global_vaf(V, W0, res.H), per_muscle_vaf(V, W0, res.H), W0
