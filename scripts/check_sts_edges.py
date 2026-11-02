"""Report where the STS cycles sit inside their EMG trials.

Prints, and writes to ``results/sts_cycle_edges.txt``:

* how many cycles start or end close to the edge of the cropped EMG
  trial, where the zero-lag filters depend on edge padding;
* what the pre-2026-10-15 slicing ``[(TargetFrame[0] - 1) * 20,
  TargetFrame[1] * 20)`` (clipped to the EMG length) did to each cycle,
  i.e. the numbers quoted in the README section "Frame alignment of the
  STS cycle";
* the mean envelope at the first and last time points of the
  time-normalized cycles in ``data/processed/V_cycles.npy``.

Needs the raw Gait120 folders next to this repository's README. Reads
only; the analysis outputs are not touched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gait120 import EMG_TO_MOCAP, MOCAP_FS, discover_subjects, load_subject

DATA_ROOTS = [ROOT / "Gait120_001_to_010", ROOT / "Gait120_011_to_020"]
EDGE_S = 0.25


def main() -> None:
    rows = []
    for sdir in discover_subjects(DATA_ROOTS):
        subj = load_subject(sdir)
        for tr in subj.trials:
            s, e = tr.target_frame
            f0, f1 = tr.total_frame
            n = tr.emg_raw.shape[0]
            a, b = tr.cycle_samples
            old_a = max(0, (s - 1) * EMG_TO_MOCAP)
            old_b = min(n, e * EMG_TO_MOCAP)
            rows.append(dict(
                sid=subj.subject_id, trial=tr.trial_idx,
                lead_in=(s - f0) / MOCAP_FS, lead_out=(f1 - e) / MOCAP_FS,
                offset=f0 - 1, cut=e * EMG_TO_MOCAP > n,
                old_len=old_b - old_a, new_len=b - a,
            ))
    if not rows:
        raise SystemExit("No Gait120 subjects found next to the README.")

    lead_in = np.array([r["lead_in"] for r in rows])
    lead_out = np.array([r["lead_out"] for r in rows])
    near = (lead_in < EDGE_S) | (lead_out < EDGE_S)
    shifted = [r for r in rows if r["offset"] > 0]
    cut = [r for r in rows if r["cut"]]

    L = [
        f"STS cycles: {len(rows)} from "
        f"{len({r['sid'] for r in rows})} subjects",
        "",
        "Position of the cycle inside the cropped EMG trial:",
        f"  cycle starts at EMG sample 0 (TargetFrame[0] == TotalFrame[0]): "
        f"{int((lead_in == 0).sum())}",
        f"  lead-in < {EDGE_S} s: {int((lead_in < EDGE_S).sum())}; "
        f"lead-out < {EDGE_S} s: {int((lead_out < EDGE_S).sum())}; "
        f"either: {int(near.sum())}",
        f"  median lead-in {np.median(lead_in):.2f} s, "
        f"median lead-out {np.median(lead_out):.2f} s",
        "",
        "Pre-2026-10-15 slicing [(TargetFrame[0] - 1) * 20, TargetFrame[1] * 20):",
        f"  cycles with TotalFrame[0] != 1 (start shifted late): {len(shifted)}; "
        f"shift {min(r['offset'] for r in shifted)} to "
        f"{max(r['offset'] for r in shifted)} mocap frames",
        f"  of those, window ran past the end of the EMG (cut short): {len(cut)}",
    ]
    for r in sorted(cut, key=lambda r: r["old_len"] / r["new_len"])[:3]:
        L.append(
            f"    {r['sid']} T{r['trial']}: old slice {r['old_len']} of "
            f"{r['new_len']} samples"
        )

    V = np.load(ROOT / "data" / "processed" / "V_cycles.npy")
    m = V.mean(axis=(0, 2))
    L += [
        "",
        "Mean envelope of data/processed/V_cycles.npy (all cycles, all muscles):",
        f"  t=0 {m[0]:.4f}, t=1 {m[1]:.4f}, t=2 {m[2]:.4f}, "
        f"t=98 {m[-2]:.4f}, t=99 {m[-1]:.4f}",
        f"  cycles in which every muscle is lower at t=0 than at t=1: "
        f"{int((V[:, 0, :] < V[:, 1, :]).all(axis=1).sum())} of {V.shape[0]}",
    ]

    out = ROOT / "results" / "sts_cycle_edges.txt"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
