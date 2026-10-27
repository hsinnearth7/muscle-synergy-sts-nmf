"""Level-walking NMF for comparison with Clark et al. (2010) healthy controls.

Separate from the sit-to-stand pipeline (whose outputs are not touched).
Same EMG preprocessing (``preprocess_emg``) and NMF settings (nndsvda +
49 random restarts, lowest Frobenius error kept). Walking specifics:
right-stride heel-strike to heel-strike, 101 points, Clark's
peak-from-walking normalization (MVC as comparison), Clark's six gait
regions from marker events, Clark's k rule, matching to Clark C1-C4.

Configurations: normalization {peak, mvc} x muscle set {clark7, all12}.
Primary = peak + clark7, fitted per subject (Clark fitted each leg).

Writes data/processed/walking_*.npy|csv, results/walking_*.txt|csv,
figures/walking_main.png|pdf and figures/walking_all12.png|pdf.

Usage: python scripts/run_walking.py [--restarts N] [--rebuild] [--figures-only]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import MUSCLE_NAMES
from src.gait120 import EMG_FS, discover_subjects
from src.nmf_fit import N_RANDOM_RESTARTS, select_k_clark_dual
from src.preprocess import preprocess_emg
from src.walking import (
    WALK_CYCLE_POINTS, cycles_to_V, load_walking_subject, normalize_walking, resample_stride,
)
from src.walking_analysis import (
    CLARK_CONTROL_K_PCT, CLARK_MODULE_PHASE, CLARK_MODULES, CLARK_VAF_THR, fit_sweep,
    match_to_clark, mean_stride_activation, pairwise_cosine, region_share, region_vaf,
    select_k_clark_literal,
)
from src.walking_events import (
    StrideEvents, detect_stride_events, force_plate_right_toe_off, read_mot_vertical, read_trc,
    region_labels, stride_speed,
)
from src.walking_figure import make_walking_figure

DATA_ROOTS = [ROOT / "Gait120_001_to_010", ROOT / "Gait120_011_to_020"]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"
T = WALK_CYCLE_POINTS
K_REPORT = 4
CONFIGS = [("peak", "clark7"), ("peak", "all12"), ("mvc", "clark7"), ("mvc", "all12")]
NORM_LABELS = {"peak": "peak-normalized", "mvc": "MVC-normalized"}
MUSCLE_SET_LABELS = {"clark7": "7 Clark muscles", "all12": "all 12 muscles"}


def config_label(tag: str) -> str:
    """Readable figure label for a config tag such as 'peak_clark7'."""
    norm, mset = tag.split("_", 1)
    return f"{MUSCLE_SET_LABELS[mset]}, {NORM_LABELS[norm]}"
REGION_NAMES = ("DS1", "SS1", "SS2", "DS2", "SW1", "SW2")


# --------------------------------------------------------------------------- data

def build_strides() -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Preprocess every walking trial, cut strides, detect events."""
    cycles, rows, mvcs = [], [], {}
    for sdir in discover_subjects(DATA_ROOTS):
        subj = load_walking_subject(sdir)
        mvcs[subj.subject_id] = subj.mvc_per_muscle
        base = sdir / "MotionCapture" / "LevelWalking"
        for tr in subj.trials:
            env = preprocess_emg(tr.emg_raw, fs=EMG_FS, notch_freq=60.0)
            for step in range(len(tr.strides)):
                s, e = tr.stride_samples(step)
                trc_p = base / "TRC" / f"Trial0{tr.trial_idx}" / f"Step0{step + 1}.trc"
                row = dict(subject_id=subj.subject_id, trial_idx=tr.trial_idx,
                           step=step + 1, hs_frame=tr.strides[step][0],
                           next_hs_frame=tr.strides[step][1],
                           stride_s=(e - 1 - s) / EMG_FS,
                           lead_in_s=s / EMG_FS,
                           lead_out_s=(tr.emg_raw.shape[0] - e) / EMG_FS)
                try:
                    trc = read_trc(trc_p)
                    if trc.start_frame != tr.strides[step][0]:
                        raise ValueError(f"TRC start {trc.start_frame} != HS frame")
                    ev = detect_stride_events(trc)
                    row.update(left_to=ev.left_toe_off, left_hs=ev.left_heel_strike,
                               right_to=ev.right_toe_off, speed_mps=stride_speed(trc))
                except (OSError, ValueError, KeyError) as exc:
                    print(f"  drop {subj.subject_id} T{tr.trial_idx} S{step + 1}: {exc}")
                    continue
                mot = base / "MOT" / f"Trial0{tr.trial_idx}" / f"Step0{step + 1}.mot"
                if mot.exists():
                    _, vgrf = read_mot_vertical(mot)
                    row["fp_right_to"] = force_plate_right_toe_off(vgrf)
                cycles.append(resample_stride(env[s:e]))
                rows.append(row)
        print(f"  {subj.subject_id}: {sum(r['subject_id'] == subj.subject_id for r in rows)} strides")
    return np.clip(np.stack(cycles), 0.0, None), pd.DataFrame(rows), mvcs


def load_or_build(rebuild: bool):
    c_p, m_p, v_p = (PROC / "walking_cycles12.npy", PROC / "walking_strides.csv",
                     PROC / "walking_mvc.csv")
    if not rebuild and c_p.exists() and m_p.exists() and v_p.exists():
        mv = pd.read_csv(v_p, index_col=0)
        return np.load(c_p), pd.read_csv(m_p), {s: mv.loc[s].to_numpy() for s in mv.index}
    PROC.mkdir(parents=True, exist_ok=True)
    cycles, meta, mvcs = build_strides()
    np.save(c_p, cycles)
    meta.to_csv(m_p, index=False)
    pd.DataFrame(mvcs, index=MUSCLE_NAMES).T.to_csv(v_p)
    return cycles, meta, mvcs


def sts_mvc_max_reldiff(mvcs: dict) -> float:
    """Largest relative difference between walking- and STS-file MVCs."""
    worst = 0.0
    for sdir in discover_subjects(DATA_ROOTS):
        proc = loadmat(str(sdir / "EMG" / "ProcessedData.mat"), squeeze_me=True,
                       struct_as_record=False)["SitToStand"]
        sts = np.max(np.stack([np.asarray(getattr(proc, f"Trial0{t}").MVCs, float).ravel()
                               for t in range(1, 6) if hasattr(proc, f"Trial0{t}")]), axis=0)
        w = mvcs[sdir.name]
        worst = max(worst, float(np.max(np.abs(w - sts) / sts)))
    return worst


# --------------------------------------------------------------------------- fits

def labels_for(meta: pd.DataFrame) -> np.ndarray:
    return np.concatenate([
        region_labels(StrideEvents(r.left_to, r.left_hs, r.right_to), T)
        for r in meta.itertuples()])


def analyse(V, labels, names, k_range, restarts):
    """Sweep k and collect every metric the report needs."""
    res = fit_sweep(V, k_range, restarts)
    pm = {k: res[k].per_muscle_vaf for k in k_range}
    rg = {k: region_vaf(V, res[k].W, res[k].H, labels) for k in k_range}
    k_lit, why = select_k_clark_literal(pm, rg)
    k_mus, _ = select_k_clark_literal(pm, None)
    full = [k for k in k_range if np.all(pm[k] >= CLARK_VAF_THR) and np.all(rg[k] >= CLARK_VAF_THR)]
    r4 = res[K_REPORT]
    cos, perm = match_to_clark(r4.W, names)
    return dict(res=res, pm=pm, rg=rg, k_clark=k_lit, k_clark_reason=why, k_clark_muscle=k_mus,
                k_dual=select_k_clark_dual(res), k_full=full[0] if full else np.nan,
                cos4=cos, W4=r4.W[:, perm], H4=r4.H[perm])


def vaf_rows(tag, sid, out, names, k_range):
    rows = []
    for k in k_range:
        r = out["res"][k]
        rows.append(dict(config=tag, subject=sid, k=k, global_vaf=r.global_vaf,
                         min_muscle_vaf=r.min_muscle_vaf, min_region_vaf=out["rg"][k].min(),
                         **{f"vaf_{m}": v for m, v in zip(names, out["pm"][k])},
                         **{f"vaf_{g}": v for g, v in zip(REGION_NAMES, out["rg"][k])}))
    return rows


def run_config(norm, mset, cycles12, meta, mvcs, restarts):
    tag = f"{norm}_{mset}"
    k_range = range(1, 8) if mset == "clark7" else range(1, 9)
    per_cyc, subj_rows, vrows, Ws, timings = [], [], [], [], []
    for sid, idx in meta.groupby("subject_id", sort=True).indices.items():
        x, names = normalize_walking(cycles12[idx], norm, mset, mvcs.get(sid))
        per_cyc.append(x)
        sub = meta.iloc[idx]
        out = analyse(cycles_to_V(x), labels_for(sub), names, k_range, restarts)
        prof = mean_stride_activation(out["H4"], T)
        timings.append(prof / (prof.max(axis=1, keepdims=True) + 1e-12))
        Ws.append(out["W4"] / (out["W4"].max(axis=0, keepdims=True) + 1e-12))
        lab_mean = region_labels(_mean_events(sub), T)
        shares = [region_share(p, lab_mean) for p in prof]
        subj_rows.append(dict(
            subject=sid, n_strides=len(idx), speed_mps=sub.speed_mps.mean(),
            k_clark_literal=out["k_clark"], k_clark_reason=out["k_clark_reason"],
            k_clark_muscle_only=out["k_clark_muscle"], k_repo_dual_rule=out["k_dual"],
            min_k_all_muscles_regions_090=out["k_full"],
            global_vaf_k4=out["res"][4].global_vaf, min_muscle_vaf_k4=out["res"][4].min_muscle_vaf,
            min_region_vaf_k4=out["rg"][4].min(),
            **{f"cos_{c}": v for c, v in zip(CLARK_MODULES, out["cos4"])},
            **{f"peak_pct_{c}": float(np.argmax(p)) * 100 / (T - 1)
               for c, p in zip(CLARK_MODULES, prof)},
            **{f"share_{c}_{g}": s for c, sh in zip(CLARK_MODULES, shares)
               for g, s in zip(REGION_NAMES, sh)}))
        vrows += vaf_rows(tag, sid, out, names, k_range)
        print(f"  [{tag}] {sid}: k_clark={out['k_clark']} ({out['k_clark_reason']}) "
              f"k_dual={out['k_dual']} cos={np.round(out['cos4'], 2)}", flush=True)
    pooled = analyse(cycles_to_V(np.concatenate(per_cyc)), labels_for(meta), names,
                     k_range, restarts)
    vrows += vaf_rows(tag, "POOLED", pooled, names, k_range)
    return dict(tag=tag, names=names, k_range=k_range, subj=pd.DataFrame(subj_rows),
                vaf=pd.DataFrame(vrows), W=np.stack(Ws), timing=np.stack(timings),
                pooled=pooled)


def _mean_events(sub: pd.DataFrame):
    return StrideEvents(sub.left_to.mean(), sub.left_hs.mean(), sub.right_to.mean())


# --------------------------------------------------------------------------- report

def q(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return "n/a"
    a, b, c = np.percentile(x, [25, 50, 75])
    return f"median {b:.3f} [IQR {a:.3f}, {c:.3f}] range [{x.min():.3f}, {x.max():.3f}]"


def counts(s):
    return {int(k): int(v) for k, v in pd.Series(s).dropna().value_counts().sort_index().items()}


def summarize(o) -> list[str]:
    s, names, tag = o["subj"], o["names"], o["tag"]
    L = [f"=== {tag}: {len(s)} subjects, muscles {', '.join(names)} ===", ""]
    L.append("Selected k per subject:")
    for col in ("k_clark_literal", "k_clark_muscle_only", "k_repo_dual_rule",
                "min_k_all_muscles_regions_090"):
        c = counts(s[col])
        n = len(s)
        pct = {k: f"{100 * v / n:.0f}%" for k, v in c.items()}
        L.append(f"  {col:32s} counts {c}  {pct}  mean {np.nanmean(s[col]):.2f} "
                 f"+/- {np.nanstd(s[col], ddof=1):.2f}")
    L.append(f"  Clark-literal stopping reason: {counts_str(s.k_clark_reason)}")
    L.append(f"  subjects reaching every muscle AND region >= 0.90 at some k in sweep: "
             f"{int(s.min_k_all_muscles_regions_090.notna().sum())}/{len(s)}")
    L.append("")
    v = o["vaf"]
    sub = v[v.subject != "POOLED"]
    L.append("VAF by k across subjects (median [IQR]):")
    for k in o["k_range"]:
        r = sub[sub.k == k]
        L.append(f"  k={k}  global {q(r.global_vaf)}")
        L.append(f"       min muscle {q(r.min_muscle_vaf)}")
        L.append(f"       min region {q(r.min_region_vaf)}")
    L.append("")
    L.append("Per-muscle VAF at k=4 across subjects (median [IQR]; # >= 0.90):")
    r4 = sub[sub.k == 4]
    for m in names:
        x = r4[f"vaf_{m}"]
        a, b, c = np.percentile(x, [25, 50, 75])
        L.append(f"  {m:4s} {b:.3f} [{a:.3f}, {c:.3f}]  {int((x >= CLARK_VAF_THR).sum())}/{len(x)}")
    L.append("Per-region VAF at k=4 (median [IQR]; # >= 0.90):")
    for g in REGION_NAMES:
        x = r4[f"vaf_{g}"]
        a, b, c = np.percentile(x, [25, 50, 75])
        L.append(f"  {g:4s} {b:.3f} [{a:.3f}, {c:.3f}]  {int((x >= CLARK_VAF_THR).sum())}/{len(x)}")
    L.append("")
    L.append("k=4 modules matched to Clark C1-C4 (binary templates from Clark p.847 text):")
    W = o["W"]
    for i, c in enumerate(CLARK_MODULES):
        cos = s[f"cos_{c}"]
        L.append(f"  {c} [{', '.join(CLARK_MODULES[c])}] Clark phase: {CLARK_MODULE_PHASE[c]}")
        L.append(f"     cosine to template: {q(cos)}; inter-subject mean pairwise cosine "
                 f"{pairwise_cosine(W[:, :, i]):.3f}")
        top = np.argsort(-W[:, :, i].mean(axis=0))[:4]
        L.append("     mean weights (col max=1): " + ", ".join(
            f"{names[j]} {W[:, j, i].mean():.2f}" for j in top))
        L.append(f"     peak of mean activation: {q(s[f'peak_pct_{c}'])} % stride")
        L.append("     activation share by region (median): " + ", ".join(
            f"{g} {np.median(s[f'share_{c}_{g}']):.2f}" for g in REGION_NAMES))
    p = o["pooled"]
    L.append("")
    L.append(f"POOLED ({len(s)} subjects concatenated, secondary): k_clark_literal="
             f"{p['k_clark']} ({p['k_clark_reason']}), k_clark_muscle_only={p['k_clark_muscle']}, "
             f"k_repo_dual_rule={p['k_dual']}, min k all muscles+regions>=0.90={p['k_full']}")
    for k in o["k_range"]:
        r = p["res"][k]
        L.append(f"  k={k} global {r.global_vaf:.4f}  min muscle {r.min_muscle_vaf:.4f}  "
                 f"min region {p['rg'][k].min():.4f}")
    L.append("  pooled k=4 cosine to C1..C4: " + " ".join(f"{c:.3f}" for c in p["cos4"]))
    L.append("")
    return L


def counts_str(s):
    return {k: int(v) for k, v in pd.Series(s).value_counts().items()}


def write_outputs(outs, meta, mvc_note, restarts, runtime):
    RES.mkdir(parents=True, exist_ok=True)
    fp = meta.fp_right_to.dropna() if "fp_right_to" in meta else pd.Series(dtype=float)
    d = (meta.loc[fp.index, "right_to"] - fp) * 100
    ev = meta[["left_to", "left_hs", "right_to"]] * 100
    edge = (meta.lead_in_s < 0.25) | (meta.lead_out_s < 0.25)
    per_subj_speed = meta.groupby("subject_id").speed_mps.mean()
    L = ["Gait120 level walking vs Clark et al. (2010) - per-subject NMF on the right leg.",
         f"NMF: nndsvda (seed 0) + {restarts} random restarts (seeds 1-{restarts}), lowest "
         "Frobenius error kept; deterministic.",
         f"Strides: {len(meta)} from {meta.subject_id.nunique()} subjects "
         f"(per subject {counts(meta.groupby('subject_id').size())} -> n strides: n subjects).",
         f"Stride duration {q(meta.stride_s)} s; speed per subject {q(per_subj_speed)} m/s.",
         f"Strides starting or ending < 0.25 s from the EMG trial edge: {int(edge.sum())}/{len(meta)}.",
         "Marker events (% stride, mean +/- SD): " + ", ".join(
             f"{c} {ev[c].mean():.1f} +/- {ev[c].std():.1f}" for c in ev),
         f"Right toe-off, markers minus force plate (S011-S020 strides with a usable plate, "
         f"n={len(d)}): median {d.median():.2f} %, MAE {d.abs().mean():.2f} %, "
         f"|diff| > 5 %: {int((d.abs() > 5).sum())}",
         mvc_note, ""]
    for o in outs:
        L += summarize(o)
    L.append("Clark 2010 controls for reference (p.847): 3.6 +/- 0.6 (R) / 3.7 +/- 0.7 (L) "
             "modules; % of 40 legs " + str(CLARK_CONTROL_K_PCT))
    L.append(f"\nRuntime: {runtime:.0f} s")
    (RES / "walking_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    pd.concat([o["subj"].assign(config=o["tag"]) for o in outs]).to_csv(
        RES / "walking_per_subject.csv", index=False, float_format="%.4f")
    pd.concat([o["vaf"] for o in outs]).to_csv(RES / "walking_vaf_by_k.csv", index=False,
                                               float_format="%.4f")
    rows = []
    for o in outs:
        for j, m in enumerate(o["names"]):
            rows.append(dict(config=o["tag"], muscle=m, **{
                f"{c}_{stat}": f(o["W"][:, j, i]) for i, c in enumerate(CLARK_MODULES)
                for stat, f in (("mean", np.mean), ("sd", np.std))}))
    pd.DataFrame(rows).to_csv(RES / "walking_modules_k4.csv", index=False, float_format="%.4f")


def figure(o, meta, fname):
    s = o["subj"]
    ev = meta[["left_to", "left_hs", "right_to"]].mean() * 100
    edges = [ev.left_to, 0.5 * (ev.left_to + ev.left_hs), ev.left_hs, ev.right_to,
             0.5 * (ev.right_to + 100)]
    v = o["vaf"]
    sub = v[v.subject != "POOLED"]
    piv = {lab: sub.pivot(index="subject", columns="k", values=col).to_numpy()
           for lab, col in (("global VAF", "global_vaf"), ("min per-muscle VAF", "min_muscle_vaf"),
                            ("min per-region VAF", "min_region_vaf"))}
    make_walking_figure(
        W_mean=o["W"].mean(axis=0), W_sd=o["W"].std(axis=0), timing=o["timing"],
        region_edges=edges, vaf_curves=piv, ks=list(o["k_range"]),
        k_counts=counts(s.k_clark_literal), muscle_names=o["names"],
        title=f"Gait120 level walking, right leg, {len(s)} subjects, {config_label(o['tag'])}",
        out_png=FIG / fname)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--restarts", type=int, default=N_RANDOM_RESTARTS)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw figures from data/processed/walking_fits.pkl")
    args = ap.parse_args()
    t0 = time.time()
    cycles12, meta, mvcs = load_or_build(args.rebuild)
    print(f"strides {cycles12.shape}")
    fits = PROC / "walking_fits.pkl"
    if args.figures_only:
        with open(fits, "rb") as f:
            outs = pickle.load(f)
    else:
        rd = sts_mvc_max_reldiff(mvcs)
        mvc_note = (f"MVC: max over trials of ProcessedData LevelWalking MVCs; max relative "
                    f"difference to the SitToStand-file MVCs used by the STS pipeline = "
                    f"{rd:.2e}.")
        outs = [run_config(n, m, cycles12, meta, mvcs, args.restarts) for n, m in CONFIGS]
        with open(fits, "wb") as f:
            pickle.dump(outs, f)
        write_outputs(outs, meta, mvc_note, args.restarts, time.time() - t0)
    figure(outs[0], meta, "walking_main.png")
    figure(outs[1], meta, "walking_all12.png")


if __name__ == "__main__":
    main()
