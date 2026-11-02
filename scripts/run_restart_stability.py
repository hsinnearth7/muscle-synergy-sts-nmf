"""Restart stability of the pooled k = 3 STS solution.

Refits the pooled V matrix at k = 3 with the main pipeline's restart
policy (nndsvda seed 0 + random seeds 1-49) and with three further,
disjoint batches of 50 random seeds. Each batch keeps its
lowest-error run, as ``fit_nmf_with_restarts`` does. W columns are
matched to ``results/W_final.npy`` by Hungarian assignment on cosine
similarity.

Reads only ``data/processed/V_matrix.npy`` and ``results/W_final.npy``;
writes ``results/restart_stability_k3.txt``. No other output changes.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import MUSCLE_NAMES
from src.nmf_fit import N_RANDOM_RESTARTS, fit_nmf_once
from src.sensitivity import component_cosines
from src.vaf import global_vaf, per_muscle_vaf

K = 3
EXTRA_BATCHES = ((50, 100), (100, 150), (150, 200))  # random seeds [a, b)
TOP_N = 5


def _fit_all(V: np.ndarray, candidates: list[tuple[str, int]]) -> list[dict]:
    runs = []
    for init, rs in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            W, H, err = fit_nmf_once(V, k=K, init=init, random_state=rs)
        runs.append(dict(W=W, H=H, err=err, init=init, seed=rs))
    return runs


def _best(runs: list[dict]) -> dict:
    # Same tie rule as fit_nmf_with_restarts: first run with the lowest error.
    best = runs[0]
    for r in runs[1:]:
        if r["err"] < best["err"]:
            best = r
    return best


def _dominant(W: np.ndarray, col: int) -> str:
    order = np.argsort(-W[:, col])[:3]
    return "/".join(MUSCLE_NAMES[i] for i in order)


def main() -> None:
    V = np.load(ROOT / "data" / "processed" / "V_matrix.npy")
    W_ref = np.load(ROOT / "results" / "W_final.npy")
    if W_ref.shape[1] != K:
        raise SystemExit(f"W_final.npy has k = {W_ref.shape[1]}, expected {K}")

    lines = [
        f"Restart stability of the pooled STS NMF at k = {K}",
        f"V matrix: {V.shape}; reference W: results/W_final.npy",
        "Cosine = matched-column cosine similarity to the reference W "
        "(Hungarian assignment).",
        "",
    ]

    main_cands = [("nndsvda", 0)] + [
        ("random", i) for i in range(1, N_RANDOM_RESTARTS + 1)
    ]
    main_runs = _fit_all(V, main_cands)
    best = _best(main_runs)
    same = np.array_equal(best["W"], W_ref)
    lines.append(
        f"Main batch (nndsvda seed 0 + random seeds 1-{N_RANDOM_RESTARTS}): best = "
        f"{best['init']} seed {best['seed']}, err {best['err']:.4f}; "
        f"identical to W_final.npy: {same}"
    )
    lines.append(
        "Reference components: "
        + "; ".join(f"col {c}: {_dominant(W_ref, c)}" for c in range(K))
    )
    errs = np.array([r["err"] for r in main_runs])
    lines.append(
        f"Frobenius error over the 50 runs: min {errs.min():.4f}, "
        f"median {np.median(errs):.4f}, max {errs.max():.4f}"
    )
    lines.append(f"Top {TOP_N} runs of the main batch by error:")
    for r in sorted(main_runs, key=lambda r: r["err"])[:TOP_N]:
        cos, _ = component_cosines(W_ref, r["W"])
        lines.append(
            f"  {r['init']:>7s} seed {r['seed']:>3d}  err {r['err']:.4f}  "
            f"global VAF {global_vaf(V, r['W'], r['H']):.4f}  "
            f"cosine {np.array2string(cos, precision=4)}"
        )

    lines.append("")
    lines.append("Independent batches (50 random seeds each, lowest error kept):")
    batch_cos = []
    for a, b in EXTRA_BATCHES:
        runs = _fit_all(V, [("random", s) for s in range(a, b)])
        r = _best(runs)
        cos, _ = component_cosines(W_ref, r["W"])
        batch_cos.append(cos)
        pm = per_muscle_vaf(V, r["W"], r["H"])
        lines.append(
            f"  seeds {a}-{b - 1}: best seed {r['seed']}, err {r['err']:.4f}, "
            f"global VAF {global_vaf(V, r['W'], r['H']):.4f}, "
            f"min per-muscle VAF {pm.min():.4f}, "
            f"cosine {np.array2string(cos, precision=4)}"
        )
    lines.append(
        f"Minimum matched cosine across the independent batches: "
        f"{np.min(batch_cos):.4f}"
    )

    out = ROOT / "results" / "restart_stability_k3.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
