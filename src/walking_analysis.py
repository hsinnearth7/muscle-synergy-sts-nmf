"""k selection, region VAF and Clark-module matching for the walking track.

Clark et al. (2010) p.846, number of modules:

    "VAF was calculated for each muscle across all gait cycles. To
    ensure that EMG was adequately reconstructed within each region of
    the gait cycle, VAF was also calculated as the cumulative of all
    muscles within each of six regions for all gait cycles. ... If VAF
    was >=90% for each of the eight muscles and six regions, it was
    concluded that additional modules were not needed. Otherwise, the
    number of modules assumed was increased until all muscles and
    regions achieved 90% VAF or until adding an additional module did
    not increase VAF by >5% for the muscle(s) and/or region(s) with the
    lowest VAF."

Clark ran NNMF with one to five modules (p.846). ``select_k_clark_literal``
implements that rule; "5%" is read as 0.05 absolute VAF. It follows the
muscle or region that is worst at k and stops when one more module raises
that same value by <= 0.05. ``sensitivity.clark_improvement_k`` (used for
the STS sensitivity analysis) reads the clause differently: it compares
the minimum at k with the minimum at k + 1, whichever muscle that is, and
stops on a gain < 0.05. The two can disagree when the worst muscle
changes between k and k + 1 or when the gain is exactly 0.05.

Clark's four healthy modules (p.847) are represented as binary templates
built only from the muscles the text names for each module, because the
numeric weights exist only as bar charts (Fig. 4A):

    C1  GM (gluteus medius), VM, and to a lesser extent RF; early stance
    C2  SO, MG; late stance
    C3  TA, RF; around heel strike and early swing
    C4  MH, LH; late swing and early stance

Gluteus medius has no Gait120 channel, so C1 reduces to {VM, RF}.
"""

from __future__ import annotations

import numpy as np

from .nmf_fit import NMFResult, fit_nmf_with_restarts
from .sensitivity import CLARK_IMPROVEMENT_THR, component_cosines
from .walking import CLARK_TO_GAIT120

CLARK_VAF_THR = 0.90
CLARK_K_MAX = 5        # Clark 2010 p.846: one to five modules
#: Clark 2010 p.847 (and Fig. 2): % of the 40 healthy control legs needing
#: each number of modules; mean +/- SD 3.6 +/- 0.6 (right), 3.7 +/- 0.7 (left).
CLARK_CONTROL_K_PCT = {1: 0.0, 2: 2.5, 3: 37.5, 4: 55.0, 5: 5.0}
CLARK_CONTROL_N_LEGS = 40
CLARK_MODULES: dict[str, tuple[str, ...]] = {
    "C1": ("GMED", "VM", "RF"),
    "C2": ("SO", "MG"),
    "C3": ("TA", "RF"),
    "C4": ("MH", "LH"),
}
CLARK_MODULE_PHASE = {
    "C1": "early stance (weight acceptance)",
    "C2": "late stance (propulsion, swing initiation)",
    "C3": "around heel strike and early swing (dorsiflexion)",
    "C4": "late swing and early stance (hamstrings)",
}


def fit_sweep(V: np.ndarray, k_range: range, n_random_restarts: int) -> dict[int, NMFResult]:
    """``fit_nmf_with_restarts`` for every k (restart count exposed)."""
    return {k: fit_nmf_with_restarts(V, k, n_random_restarts=n_random_restarts)
            for k in k_range}


def region_vaf(V: np.ndarray, W: np.ndarray, H: np.ndarray, labels: np.ndarray,
               n_regions: int = 6) -> np.ndarray:
    """VAF of all muscles pooled within each region label 1..n_regions.

    ``labels`` gives the region of every column of V (all strides).
    """
    if labels.shape != (V.shape[1],):
        raise ValueError(f"labels shape {labels.shape} != ({V.shape[1]},)")
    resid = (V - W @ H) ** 2
    sq = V ** 2
    out = np.empty(n_regions)
    for r in range(1, n_regions + 1):
        cols = labels == r
        if not cols.any():
            raise ValueError(f"region {r} has no samples")
        den = sq[:, cols].sum()
        out[r - 1] = 1.0 - resid[:, cols].sum() / den if den > 0 else 0.0
    return out


def select_k_clark_literal(
    muscle_vaf: dict[int, np.ndarray],
    region_vafs: dict[int, np.ndarray] | None = None,
    thr: float = CLARK_VAF_THR,
    min_gain: float = CLARK_IMPROVEMENT_THR,
    k_max: int = CLARK_K_MAX,
) -> tuple[int, str]:
    """Clark 2010 p.846 rule. Returns (k, reason).

    reason is 'all>=thr' (every muscle and region reached thr),
    'gain<5%' (the next module raised the lowest-VAF muscle/region by
    <= min_gain), or 'k_max' (neither happened up to k_max).
    Pass ``region_vafs=None`` for the per-muscle-only variant.
    """
    ks = sorted(k for k in muscle_vaf if k <= k_max)
    if not ks:
        raise ValueError("no k values within k_max")

    def vals(k: int) -> np.ndarray:
        parts = [np.asarray(muscle_vaf[k])]
        if region_vafs is not None:
            parts.append(np.asarray(region_vafs[k]))
        return np.concatenate(parts)

    for k, k_next in zip(ks, ks[1:] + [None]):
        v = vals(k)
        if np.all(v >= thr):
            return k, "all>=thr"
        if k_next is not None:
            worst = int(np.argmin(v))
            if vals(k_next)[worst] - v[worst] <= min_gain:
                return k, "gain<5%"
    return ks[-1], "k_max"


def clark_templates(muscle_names: tuple | list) -> tuple[np.ndarray, tuple]:
    """Binary (n_muscles, 4) templates of C1..C4 in the given channel space.

    ``muscle_names`` may be Clark-overlap names (TA, SO, MG, ...) or
    Gait120 names (VL, RF, ..., SM, SL, ...). A Clark muscle maps to its
    Gait120 channel(s) through ``CLARK_TO_GAIT120``.
    """
    names = list(muscle_names)
    T = np.zeros((len(names), len(CLARK_MODULES)))
    for c, members in enumerate(CLARK_MODULES.values()):
        for m in members:
            targets = (m,) if m in names else CLARK_TO_GAIT120[m]
            for g in targets:
                if g in names:
                    T[names.index(g), c] = 1.0
    if np.any(T.sum(axis=0) == 0):
        raise ValueError("a Clark module has no channel in this muscle set")
    return T, tuple(CLARK_MODULES)


def match_to_clark(W: np.ndarray, muscle_names: tuple | list) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian-match the 4 columns of W to C1..C4 by cosine.

    Returns (cosines in C1..C4 order, perm) with ``W[:, perm]`` in C1..C4 order.
    """
    T, _ = clark_templates(muscle_names)
    if W.shape[1] != T.shape[1]:
        raise ValueError(f"W must have {T.shape[1]} columns, got {W.shape[1]}")
    return component_cosines(T, W)


def mean_stride_activation(H: np.ndarray, n_points: int) -> np.ndarray:
    """(k, n_strides * n_points) -> mean over strides, (k, n_points)."""
    k, n = H.shape
    if n % n_points:
        raise ValueError(f"H has {n} columns, not a multiple of {n_points}")
    return H.reshape(k, n // n_points, n_points).mean(axis=1)


def pairwise_cosine(vectors: np.ndarray) -> float:
    """Mean cosine over all pairs of rows of (n, m); NaN for n < 2."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.shape[0] < 2:
        return float("nan")
    u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    s = u @ u.T
    iu = np.triu_indices(v.shape[0], 1)
    return float(s[iu].mean())


def region_share(profile: np.ndarray, labels: np.ndarray, n_regions: int = 6) -> np.ndarray:
    """Fraction of a non-negative activation profile falling in each region."""
    tot = profile.sum()
    if tot <= 0:
        return np.zeros(n_regions)
    return np.array([profile[labels == r].sum() / tot for r in range(1, n_regions + 1)])
