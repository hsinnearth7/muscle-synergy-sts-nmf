"""Sensitivity analyses for the pooled NMF result.

(a) Per-subject factorization (Clark 2010 fit each subject separately).
(b) Unit-variance / unit-RMS row scaling of the pooled V before NMF,
    rescaled afterwards (Ting & Chvatal 2010 apply unit-variance scaling
    before NMF).
(c) Per-subject check of whether VL and VM load on different components.

Uses the same NMF settings as the main pipeline (nndsvda + 49 random
restarts, lowest error kept; seeds fixed inside ``fit_nmf_with_restarts``).
Writes results/sensitivity_*.{txt,csv}. Fixed-order values are reported at
``--k-report`` (default 4, unsuffixed files); another k, e.g. 3, writes
suffixed files (``sensitivity_per_subject_k3.txt``) next to the k = 4 ones.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import MUSCLE_NAMES
from src.nmf_fit import fit_nmf_sweep, select_k_clark_dual
from src.sensitivity import (
    clark_improvement_k,
    component_cosines,
    DEFAULT_REPORT_K,
    dominant_component,
    report_suffix,
    rescaled_metrics,
    row_scale_factors,
    scale_rows,
    split_by_subject,
    vl_vm_separated,
)

K_RANGE = range(1, 9)
THR = 0.90
IDX_VL = MUSCLE_NAMES.index("VL")
IDX_VM = MUSCLE_NAMES.index("VM")


def per_subject_analysis(V, subject_ids, k_rep):
    rows, vaf_k4 = [], []
    for sid, Vs in split_by_subject(V, subject_ids).items():
        res = fit_nmf_sweep(Vs, K_RANGE)
        k_dual = select_k_clark_dual(res)
        k_glob = min(
            (k for k in K_RANGE if res[k].global_vaf >= THR), default=max(K_RANGE)
        )
        full_k = [
            k for k in K_RANGE
            if res[k].global_vaf >= THR and res[k].min_muscle_vaf >= THR
        ]
        k5_glob = clark_improvement_k({k: res[k].global_vaf for k in K_RANGE})
        k5_min = clark_improvement_k({k: res[k].min_muscle_vaf for k in K_RANGE})
        r4 = res[k_rep]
        vaf_k4.append(r4.per_muscle_vaf)
        rows.append(dict(
            subject=sid, n_cycles=Vs.shape[1] // 100,
            k_dual_rule=k_dual, k_global_only=k_glob,
            full_criterion_met=bool(full_k),
            min_k_full_criterion=full_k[0] if full_k else np.nan,
            global_vaf_at_dual_k=res[k_dual].global_vaf,
            min_muscle_vaf_at_dual_k=res[k_dual].min_muscle_vaf,
            **{f"global_vaf_k{k_rep}": r4.global_vaf,
               f"min_muscle_vaf_k{k_rep}": r4.min_muscle_vaf},
            min_muscle_vaf_k8=res[max(K_RANGE)].min_muscle_vaf,
            clark5_k_global=k5_glob, clark5_k_minmuscle=k5_min,
            **{f"vl_vm_separate_k{k_rep}": vl_vm_separated(r4.W, r4.H, IDX_VL, IDX_VM)},
            **{f"vaf_k{k_rep}_{m}": v for m, v in zip(MUSCLE_NAMES, r4.per_muscle_vaf)},
            **{f"vaf_at_dual_k_{m}": v
               for m, v in zip(MUSCLE_NAMES, res[k_dual].per_muscle_vaf)},
        ))
        print(f"  {sid}: dual k={k_dual} global-only k={k_glob} "
              f"full={bool(full_k)} VL/VM sep@{k_rep}="
              f"{rows[-1][f'vl_vm_separate_k{k_rep}']}",
              flush=True)
    return pd.DataFrame(rows), np.array(vaf_k4)


def quartiles(x):
    return np.percentile(x, [25, 50, 75])


def write_per_subject(df, vaf_k4, out_dir, seed_note, k_rep):
    sfx = report_suffix(k_rep)
    df.to_csv(out_dir / f"sensitivity_per_subject{sfx}.csv", index=False,
              float_format="%.4f")
    lines = [f"Per-subject NMF sensitivity ({len(df)} subjects). {seed_note}", ""]

    def line(label, x):
        a, b, c = quartiles(x)
        lines.append(
            f"  {label:38s} median {b:.3f}  IQR [{a:.3f}, {c:.3f}]  "
            f"range [{np.min(x):.3f}, {np.max(x):.3f}]"
        )

    def counts(s):
        return s.value_counts().sort_index().to_dict()

    lines.append("k chosen (smallest k within 1..8):")
    line("project dual rule (w/ fallback)", df.k_dual_rule)
    line("global VAF >= 0.90 only", df.k_global_only)
    line("Clark 5% clause on global VAF", df.clark5_k_global)
    line("Clark 5% clause on min per-muscle VAF", df.clark5_k_minmuscle)
    lines.append(f"  dual-rule k counts: {counts(df.k_dual_rule)}")
    lines.append(f"  global-only k counts: {counts(df.k_global_only)}")
    lines.append(f"  Clark5%-global k counts: {counts(df.clark5_k_global)}")
    lines.append(f"  Clark5%-min-muscle k counts: {counts(df.clark5_k_minmuscle)}")
    n_full = int(df.full_criterion_met.sum())
    lines.append("")
    lines.append("Subjects meeting global>=0.90 AND all per-muscle>=0.90 at "
                 f"some k<=8: {n_full}/{len(df)}")
    if n_full:
        ks = df.min_k_full_criterion.dropna().astype(int).tolist()
        lines.append(f"  smallest such k per subject: {ks}")
    lines.append("")
    lines.append("At the dual-rule k:")
    line("global VAF", df.global_vaf_at_dual_k)
    line("min per-muscle VAF", df.min_muscle_vaf_at_dual_k)
    lines.append(f"At k={k_rep}:")
    line("global VAF", df[f"global_vaf_k{k_rep}"])
    line("min per-muscle VAF", df[f"min_muscle_vaf_k{k_rep}"])
    n_full_k = int(((df[f"global_vaf_k{k_rep}"] >= THR)
                    & (df[f"min_muscle_vaf_k{k_rep}"] >= THR)).sum())
    if k_rep != DEFAULT_REPORT_K:
        lines.append(f"  subjects meeting global and all per-muscle >= 0.90 at "
                     f"k={k_rep}: {n_full_k}/{len(df)}")
    lines.append("At k=8:")
    line("min per-muscle VAF", df.min_muscle_vaf_k8)
    lines.append("")
    lines.append(f"Per-muscle VAF at k={k_rep} across subjects "
                 "(median [IQR]; # subjects >= 0.90):")
    for i, m in enumerate(MUSCLE_NAMES):
        a, b, c = quartiles(vaf_k4[:, i])
        n_ok = int((vaf_k4[:, i] >= THR).sum())
        lines.append(f"  {m:3s}  {b:.3f}  [{a:.3f}, {c:.3f}]   {n_ok}/{len(df)}")
    sep = int(df[f"vl_vm_separate_k{k_rep}"].sum())
    lines.append("")
    lines.append(f"VL and VM have different dominant components at k={k_rep}: "
                 f"{sep}/{len(df)} subjects")
    (out_dir / f"sensitivity_per_subject{sfx}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def unit_variance_analysis(V, out_dir, W_ref, seed_note, k_rep):
    sfx = report_suffix(k_rep)
    lines = [
        f"Unit-scaling sensitivity on pooled V {V.shape}. {seed_note}",
        "Rows scaled before NMF; W mapped back (W*scale); VAF evaluated in "
        "ORIGINAL amplitude space.",
        "Component matching: Hungarian on cosine of W columns vs original "
        f"pooled k={k_rep} W (results/nmf_k1_to_8.pkl).",
        "",
    ]
    for method in ("std", "rms"):
        scale = row_scale_factors(V, method)
        res = fit_nmf_sweep(scale_rows(V, scale), K_RANGE)
        lines.append(f"[{method}] scale factors: " + " ".join(
            f"{m}={s:.4f}" for m, s in zip(MUSCLE_NAMES, scale)))
        lines.append(f"[{method}] k | global VAF (orig space) | "
                     "global VAF (scaled space) | min per-muscle")
        metrics = {k: rescaled_metrics(V, res[k], scale) for k in K_RANGE}
        for k in K_RANGE:
            g, pm, _ = metrics[k]
            lines.append(f"  k={k}  {g:.4f}  {res[k].global_vaf:.4f}  {pm.min():.4f}")
        _, pm4, W4 = metrics[k_rep]
        H4 = res[k_rep].H
        lines.append(f"[{method}] per-muscle VAF at k={k_rep} (same in scaled and "
                     "original space):")
        lines.append("  " + "  ".join(
            f"{m}:{v:.3f}" for m, v in zip(MUSCLE_NAMES, pm4)))
        lines.append(
            f"[{method}] # muscles >= 0.90 at k={k_rep}: {int((pm4 >= THR).sum())}/12; "
            f"dual-rule k on scaled-space VAF: {select_k_clark_dual(res)}")
        cos, perm = component_cosines(W_ref, W4)
        lines.append(f"[{method}] cosine of matched components vs original "
                     "pooled W (reference order): "
                     + " ".join(f"{c:.3f}" for c in cos))
        dom = dominant_component(W4, H4)
        lines.append(f"[{method}] dominant component per muscle (new index): "
                     + " ".join(f"{m}:{d}" for m, d in zip(MUSCLE_NAMES, dom)))
        lines.append(f"[{method}] VL/VM separated at k={k_rep}: "
                     f"{vl_vm_separated(W4, H4, IDX_VL, IDX_VM)}")
        lines.append(f"[{method}] W at k={k_rep} in original units, columns ordered "
                     "to match the reference, each column normalized to sum 1:")
        Wp = W4[:, perm]
        Wn = Wp / Wp.sum(axis=0, keepdims=True)
        lines.append("  muscle  " + "  ".join(f"C{c}   " for c in range(Wn.shape[1])))
        for m, row in zip(MUSCLE_NAMES, Wn):
            lines.append(f"  {m:4s}   " + "  ".join(f"{v:.3f}" for v in row))
        lines.append("")
        pd.DataFrame(
            Wn, index=MUSCLE_NAMES, columns=[f"C{c}" for c in range(Wn.shape[1])]
        ).to_csv(out_dir / f"sensitivity_unit_{method}_W_k{k_rep}.csv",
                 float_format="%.4f")
    (out_dir / f"sensitivity_unit_variance{sfx}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-report", type=int, default=DEFAULT_REPORT_K,
                    help="fixed order for the per-k summaries (default 4)")
    k_rep = ap.parse_args().k_report
    if k_rep not in K_RANGE:
        raise SystemExit(f"--k-report must be in {K_RANGE.start}..{K_RANGE.stop - 1}")
    sfx = report_suffix(k_rep)
    processed = ROOT / "data" / "processed"
    out_dir = ROOT / "results"
    V = np.load(processed / "V_matrix.npy")
    meta = pd.read_csv(processed / "cycle_metadata.csv")
    # Reference is the pooled fit at k_rep from the sweep pickle, so the
    # matching does not depend on which k the selection rule wrote to W_final.
    with open(out_dir / "nmf_k1_to_8.pkl", "rb") as f:
        W_ref = pickle.load(f)[k_rep].W
    seed_note = ("NMF: nndsvda (seed 0) + 49 random restarts (seeds 1-49), "
                 "lowest Frobenius error kept; deterministic.")
    t0 = time.time()
    print("Per-subject fits:")
    df, vaf_k4 = per_subject_analysis(V, meta["subject_id"].to_numpy(), k_rep)
    write_per_subject(df, vaf_k4, out_dir, seed_note, k_rep)
    t1 = time.time()
    unit_variance_analysis(V, out_dir, W_ref, seed_note, k_rep)
    t2 = time.time()
    for name, secs in ((f"sensitivity_per_subject{sfx}.txt", t1 - t0),
                       (f"sensitivity_unit_variance{sfx}.txt", t2 - t1)):
        with open(out_dir / name, "a", encoding="utf-8") as f:
            f.write(f"\nRuntime: {secs:.0f} s\n")
    print(f"Runtime: per-subject {t1 - t0:.0f} s, unit-scaling {t2 - t1:.0f} s")


if __name__ == "__main__":
    main()
