"""Four-panel walking figure, laid out like ``figures/figure1_main``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .walking_analysis import CLARK_CONTROL_K_PCT, CLARK_VAF_THR  # noqa: E402

_REGION_NAMES = ("DS1", "SS1", "SS2", "DS2", "SW1", "SW2")


def make_walking_figure(
    W_mean: np.ndarray,                 # (n_muscles, 4), C1..C4 order, col max = 1
    W_sd: np.ndarray,
    timing: np.ndarray,                 # (n_subjects, 4, T), each row max = 1
    region_edges: Sequence[float],      # mean event boundaries, % stride (5 values)
    vaf_curves: dict[str, np.ndarray],  # label -> (n_subjects, n_k) values
    ks: Sequence[int],
    k_counts: dict[int, int],           # selected k -> n subjects (Clark literal rule)
    muscle_names: Sequence[str],
    title: str,
    out_png: Path | str,
) -> Path:
    """Render W (A), activation timing (B), VAF vs k (C), k distribution (D)."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    mosaic = [["A", "A", "B", "B"], ["A", "A", "B", "B"],
              ["C", "C", "D", "D"], ["C", "C", "D", "D"]]
    fig, axd = plt.subplot_mosaic(mosaic, figsize=(14, 11), constrained_layout=True)
    mods = [f"C{i + 1}" for i in range(W_mean.shape[1])]

    annot = np.array([[f"{m:.2f}\n±{s:.2f}" for m, s in zip(rm, rs)]
                      for rm, rs in zip(W_mean, W_sd)])
    sns.heatmap(W_mean, annot=annot, fmt="", cmap="viridis", vmin=0, vmax=1,
                xticklabels=[f"matched {m}" for m in mods], yticklabels=list(muscle_names),
                ax=axd["A"], cbar_kws={"label": "Weight (column max = 1), mean ± SD"})
    axd["A"].set_title("A. Per-subject W at k = 4, matched to Clark C1-C4")

    t = np.linspace(0, 100, timing.shape[2])
    colors = plt.cm.tab10(np.arange(len(mods)))
    edges = [0.0, *region_edges, 100.0]
    for r in range(len(edges) - 1):
        if r % 2 == 0:
            axd["B"].axvspan(edges[r], edges[r + 1], color="0.92", zorder=0)
        axd["B"].text(0.5 * (edges[r] + edges[r + 1]), 1.32, _REGION_NAMES[r],
                      ha="center", fontsize=8, color="0.35")
    for i, m in enumerate(mods):
        mu, sd = timing[:, i].mean(axis=0), timing[:, i].std(axis=0)
        axd["B"].plot(t, mu, color=colors[i], lw=2, label=f"matched {m}")
        axd["B"].fill_between(t, np.clip(mu - sd, 0, None), mu + sd, color=colors[i], alpha=0.15)
    axd["B"].set_xlim(0, 100)
    axd["B"].set_ylim(0, 1.4)
    axd["B"].set_xlabel("Gait cycle (% from right heel-strike)")
    axd["B"].set_ylabel("Activation (per-subject max = 1)")
    axd["B"].set_title("B. Activation timing, mean ± SD across subjects "
                       "(shading: Clark regions)")
    axd["B"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=9, ncol=4,
                    framealpha=0.9)
    axd["B"].grid(alpha=0.3)

    styles = ["o-", "s--", "^:", "d-."]
    for (label, vals), st in zip(vaf_curves.items(), styles):
        med = np.median(vals, axis=0)
        q1, q3 = np.percentile(vals, [25, 75], axis=0)
        axd["C"].plot(ks, med, st, lw=2, ms=7, label=f"{label} (median)")
        axd["C"].fill_between(ks, q1, q3, alpha=0.15)
    axd["C"].axhline(CLARK_VAF_THR, ls=":", color="gray",
                     label="0.90 (Clark 2010: each muscle and region)")
    axd["C"].set_xticks(list(ks))
    axd["C"].set_ylim(0, 1.02)
    axd["C"].set_xlabel("Number of synergies (k)")
    axd["C"].set_ylabel("VAF")
    axd["C"].set_title("C. VAF vs k, per-subject fits (band = IQR)")
    axd["C"].legend(loc="lower right", fontsize=9)
    axd["C"].grid(alpha=0.3)

    kk = np.arange(1, 9)
    n = sum(k_counts.values())
    ours = [100.0 * k_counts.get(int(k), 0) / n for k in kk]
    clark = [CLARK_CONTROL_K_PCT.get(int(k), 0.0) for k in kk]
    axd["D"].bar(kk - 0.2, clark, 0.4, color="0.6",
                 label="Clark 2010 controls (40 legs, p.847)")
    axd["D"].bar(kk + 0.2, ours, 0.4, color="#264653",
                 label=f"Gait120 right leg (n = {n}), Clark rule")
    axd["D"].set_xticks(kk)
    axd["D"].set_xlabel("Number of modules selected")
    axd["D"].set_ylabel("% of legs")
    axd["D"].set_title("D. Selected k: Gait120 vs Clark 2010 healthy controls")
    axd["D"].legend(fontsize=9)
    axd["D"].grid(alpha=0.3, axis="y")

    fig.suptitle(title, fontsize=11)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_png
