# Muscle Synergy Extraction from Sit-to-Stand EMG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)

A Python NMF muscle synergy pipeline adapted from Clark et al. (2010,
*J Neurophysiol*), applied to the openly released Gait120 dataset
(Boo et al., 2025, *Sci Data*) and focused specifically on sit-to-stand
(STS) transitions.

> **For reviewers**: headline numbers are in [§ Key Result](#key-result);
> two methodological issues I am currently working through are documented
> in [§ Open Methodological Questions](#open-methodological-questions).

## Motivation

A self-study implementation of a muscle synergy protocol adapted from
Clark et al. (2010), done as preparation for computational research in Parkinson's
disease (PD) rehabilitation. The pipeline focuses on sit-to-stand (STS)
transitions, since STS is a clinically sensitive task for identifying
motor impairment (Yang & An, 2019), and uses non-negative matrix
factorization as the dimensionality-reduction step following the
conventions of the muscle synergy literature.

## Key Result

At **k = 3** on **20 healthy male adults** (Gait120 subjects S001–S020,
99 sit-to-stand cycles, 12 right lower-limb muscles):

- **Global VAF = 0.904**, the smallest k meeting the
  global side of this project's dual rule (global ≥ 0.90 and per-muscle
  ≥ 0.90, with a global-only fallback; 0.849 at k = 2). The per-muscle
  side is met at no k, so the fallback selects k = 3, which clears the threshold
  by only 0.004 (0.9043), so the choice of k depends on the exact
  software versions (see [Reproduce](#reproduce)). The global threshold
  is a local choice adapted from Clark et al. (2010); Clark set no
  global threshold.
- **Minimum per-muscle VAF = 0.299** on the medial soleus site (SM),
  far below the 0.90 that Clark et al. (2010) required of every muscle
  over the whole gait cycle. Clark also required 0.90 for each of six
  gait regions, pooled across muscles (p.846: *"If VAF was 90% for each
  of the eight muscles and six regions"*). Only VL (0.991), VM (0.998)
  and TA (0.986) reach 0.90.
  The per-muscle gap is discussed in
  [Open Methodological Questions](#open-methodological-questions) below.
- Three NMF components distribute across the STS cycle as follows:

| Component                  | Dominant muscles | Peak time (% cycle) |
|----------------------------|------------------|---------------------|
| Anterolateral compartment  | TA, PB, PL       | 37%                 |
| Lateral quadriceps         | VL, RF           | 41%                 |
| Medial quadriceps          | VM (BF minor)    | 43%                 |

At k = 3 there is no late-phase posterior-chain component; the
plantarflexors and hamstrings are left mostly unexplained (SL 0.495,
GM 0.477, ST 0.459, SM 0.299).

**Secondary result at k = 4** (not the rule's choice; reported for
comparison with the four STS synergies of Yang & An 2019): global VAF
0.941, minimum per-muscle VAF 0.594 on GM. The three components above
keep their muscle groupings and a fourth, late-phase component appears:

| Component                  | Dominant muscles | Peak time (% cycle) |
|----------------------------|------------------|---------------------|
| Anterolateral compartment  | TA, PB, PL       | 37%                 |
| Lateral quadriceps         | VL, RF           | 41%                 |
| Medial quadriceps          | VM               | 42%                 |
| Late-phase posterior chain | PB, BF, SL, SM   | 78%                 |

> **Note (2026-10-15): STS frame-offset fix.** Earlier versions of this
> README reported k = 4 (global VAF 0.934) from cycles sliced with a
> frame-offset bug that misaligned 67 of the 99 cycles (see
> [Frame alignment of the STS cycle](#frame-alignment-of-the-sts-cycle)).
> All STS numbers here come from the corrected rerun; with aligned cycles
> the same rule selects k = 3.

*Note on the k = 4 "Late-phase posterior chain" row*: with Gait120's convention
(see Dataset section below), `SL` and `SM` here are the soleus lateral
and medial electrode sites (both over the soleus, a plantarflexor; not
anatomical heads, see the Dataset section), `PB` is peroneus brevis (foot
eversion, weak plantarflexion), and `BF` is biceps femoris (a hamstring,
knee flexor). Three of the four are plantarflexor-side muscles; BF is
grouped in by the NMF allocation despite being mechanically a hamstring,
which is why this component is labelled by *phase* ("late-phase
posterior chain") rather than by function ("plantarflexor chain").

*Note on the "Anterolateral compartment" row*: this component loads on
tibialis anterior (TA, anterior compartment, an ankle dorsiflexor)
together with peroneus longus and brevis (PL/PB, lateral/fibular
compartment, foot evertors). It is labelled *anterolateral* rather than
*anterior* because the peronei sit in the lateral compartment, not the
anterior compartment; the three muscles share an early seat-off
dorsiflexion/eversion role rather than a single anatomical compartment.

NMF component ordering is permutation-ambiguous; the labels above are
assigned post hoc from the dominant-muscle structure of this particular
decomposition. **These labels are not the same as the Synergy 1–4
numbering used in Yang & An (2019).** Yang & An also extracted synergies
per trial and chose four from R² (88.7% in healthy controls), so their
model order is not directly comparable with the pooled VAF rule here.
Yang's Synergy 2, for example, groups TA, RF, VM, and VL together as a
single forward-body / hip-rise module, whereas the tables above show
TA, VL/RF and VM in separate components at both k = 3 and k = 4 (see
[Open Methodological Questions](#open-methodological-questions)).

![Figure 1](figures/figure1_main.png)

*Figure 1. (A) Spatial weight matrix W (12 muscles × 3 components).
(B) Mean ± SD temporal activation H across 99 sit-to-stand cycles.
(C) Global and minimum per-muscle VAF vs. k, with a 0.90 reference line
(Clark et al. 2010 apply 0.90 to each muscle over the whole cycle and to
each of six gait regions pooled across muscles, not to global VAF). (D) NMF reconstruction quality for 4 representative muscles
(VL, TA, BF, GM). This figure, rendered by `scripts/make_figure1.py`,
appears as Figure 2 in the accompanying review manuscript.*

## Open Methodological Questions

Two aspects of the current decomposition are held open and are discussed
as methodological questions rather than findings.

### Provisional VL/VM split observation

At both k = 3 and k = 4, the NMF decomposition allocates the vasti to two
distinct components (lateral quadriceps dominated by VL/RF peaking at
41%; medial quadriceps dominated by VM peaking at 42-43%), rather than
grouping VL and VM in a single synergy. This is treated as a
**provisional methodological observation rather than a biological
finding**, since both directly
relevant prior works group VL and VM together:

- Clark et al. (2010) group VL and VM in a single early-stance
  "weight-acceptance" module in healthy treadmill walking.
- Yang & An (2019) group TA, RF, VM, and VL in a single Synergy 2
  (forward-body / hip-rise module) in sit-to-stand in both healthy and
  stroke subjects.

The cohort used here (20 healthy adult males; Gait120 spans ages 20-59)
is also not a population in which a frontal-plane knee-stability
explanation would be biomechanically plausible, since healthy adults
without musculoskeletal disorders have minimal valgus/varus collapse
risk during standard sit-to-stand. Three candidate methodological
explanations are currently being worked through:

1. **NMF solution non-uniqueness**: each fit keeps the lowest-error run
   out of 1 `nndsvda` + 49 random initializations (see Method step 7).
   At k = 3 the retained W is stable across restarts: the five
   lowest-error runs of the main batch and the best runs of three
   further batches of 50 random seeds (seeds 50-199) all match it: the
   minimum matched cosine is 0.9967 among the five main-batch runs and
   0.9991 across the three independent batches (`scripts/run_restart_stability.py`,
   `results/restart_stability_k3.txt`). Restart stability at k = 4 has
   not been tested.
2. **Preprocessing asymmetry**: VL and VM MVC normalization, envelope
   cutoff choice, or surface-electrode cross-talk could induce apparent
   spatial separation without reflecting neural control.
3. **Cohort-level variance accommodation**: individual subjects may have
   slightly different VL/VM relative timing, and NMF may allocate a
   separate component to absorb this variance rather than reflecting a
   population-level biological signal.

Distinguishing these would require (a) a restart-stability test at
k = 4 (the k = 3 test above argues against explanation 1 at k = 3) and
(b) a preprocessing audit. The pooled fit at k = 3, which is now the
rule's chosen order, already answers the forced-ablation question: VL and
VM do not recombine when given fewer components; the posterior-chain
component is dropped instead. What *has* also been run is the
row-scaling and per-subject sensitivity analysis in
[Sensitivity analyses](#sensitivity-analyses) below, which bears on
explanations 2 and 3: the VL/VM split is **not robust** to unit-variance
or unit-RMS row scaling of the pooled data, and appears in 8 of 20
individual subjects at k = 4 and in 1 of 20 at k = 3. The split should therefore not be read as a stable
property of the cohort.

### Biarticular per-muscle VAF gap

**All five biarticular muscles fall below the 0.90 threshold at both
k = 3 and k = 4, but at k = 3 they are not the weakest group.**

At k = 4, four of the five lowest values are biarticular (GM, RF, ST, GL);
the monoarticular medial soleus site (SM, 0.649) is third lowest, and BF
(0.707) is sixth:

| Muscle | VAF k = 4 | VAF k = 3 | Joints spanned   | Region            |
|--------|-----------|-----------|------------------|-------------------|
| GM     | 0.594     | 0.477     | knee + ankle     | posterior calf    |
| RF     | 0.636     | 0.568     | hip + knee       | anterior thigh    |
| ST     | 0.672     | 0.459     | hip + knee       | posterior thigh   |
| GL     | 0.689     | 0.563     | knee + ankle     | posterior calf    |
| BF     | 0.707     | 0.540     | hip + knee       | posterior thigh   |

Monoarticular sub-threshold muscles at k = 4: SM 0.649, SL 0.797,
PL 0.813, PB 0.830; at k = 3: SM 0.299, SL 0.495, PB 0.654, PL 0.659.
Only VL, VM and TA reach 0.90 per-muscle VAF at either k (over the whole
cycle, as in Clark et al. 2010, who additionally tested six gait regions
pooled across muscles).
At k = 3 the lowest value is a monoarticular muscle (SM) and only three of
the five lowest are biarticular (ST, GM, BF), so the deficit tracks the
missing posterior-chain component at least as much as joint count.

At k = 4, RF is the **second-highest weight in the Lateral quadriceps
component** (W = 1.24, after VL at 3.90), yet its reconstruction VAF is
the second-lowest in the set. A biarticular muscle can sit heavily
inside one component and still carry significant residual variance that
no single component absorbs.

The mechanism and the two working hypotheses below were written for the
k = 4 pattern and should be read as applying to it.

The biarticular mechanism is the same for all five: the same muscle
contraction produces different mechanical effects depending on joint
configuration, and different subjects configure hip, knee, and ankle
differently during STS, so cross-subject variance rises. Two working
hypotheses are being considered:

1. **Biarticular intrinsic difficulty**: the 4-component decomposition
   may be structurally insufficient to capture the joint-configuration-
   dependent variance of biarticular muscles within a single shared
   template set. This has been discussed informally in the synergy
   literature but has not yet been traced to a specific reference.
2. **Preprocessing gap**: the choice of envelope cutoff frequency or MVC
   normalization may be underestimating the true activation range of
   the biarticular muscles.

A k-sweep from k = 1 to k = 8 (see `results/vaf_summary.txt`) shows that
even at k = 8 the minimum per-muscle VAF only reaches 0.676, well below
the 0.90 threshold. The per-muscle side of the project's k-selection
rule is therefore not satisfied at any k in the sweep, and **k = 3 is
selected via the global-side fallback** (smallest k meeting global
VAF ≥ 0.90). This fallback is the project's own rule, not Clark's.
Clark's rule taken literally (every muscle ≥ 0.90 over the whole cycle
and each of six regions, pooled across muscles, ≥ 0.90, or stop when an
added module improves the lowest of these values by < 5%) would stop at
k = 1 here. The STS cycle has no defined regions, so only the muscle side
can be evaluated, and the worst per-muscle VAF (SM at both k) rises only
from 0.283 to 0.284 between k = 1 and k = 2; neither Clark clause is
therefore applied.

## Sensitivity analyses

Script: `scripts/run_sensitivity.py` (helpers in `src/sensitivity.py`).
Same NMF settings as the main pipeline (1 `nndsvda` + 49 random restarts,
lowest error kept, fixed seeds 0-49); runtime about 4 min (175 s
per-subject, 75 s unit-scaling). Outputs: `results/sensitivity_*.txt|csv`.
Fixed-order summaries are written at k = 4 by default (unsuffixed files,
for comparability with earlier versions and the four synergies of
Yang & An 2019) and at the rule-selected k = 3 with
`--k-report 3` (files `results/sensitivity_*_k3.*`). The k sweeps and
k choices are the same in both runs; only the fixed-order summaries
differ. The reference W for component matching is the pooled fit at the
same k from `results/nmf_k1_to_8.pkl` (pooled k = 3: global VAF 0.9043,
min per-muscle 0.2993; pooled k = 4: 0.9411 and 0.5937).

**Per-subject factorization** (each subject fit alone, 4-5 cycles =
400-500 time points x 12 muscles, k = 1..8). This addresses the
pooling question raised by Clark et al. (2010) fitting each subject
separately. Median [IQR] across 20 subjects:

| Quantity | Median [IQR] |
|----------|--------------|
| k, project dual rule (with global-only fallback) | 6 [2.75, 6.25] (range 1-8) |
| k, global VAF >= 0.90 only | 2 [2, 2] (17/20 at k = 2, two at k = 1, one at k = 3) |
| k, Clark 5% clause on global VAF | 2 [2, 2] (17/20 at 2, one at 1, two at 3) |
| k, Clark 5% clause on min per-muscle VAF | 3 [3, 3] (range 1-4) |
| Global VAF at k = 4 | 0.992 [0.989, 0.995] |
| Min per-muscle VAF at k = 4 | 0.861 [0.827, 0.892] |

- **15 of 20 subjects** reach global >= 0.90 and every muscle >= 0.90 at
  some k <= 8 (smallest such k: 3-8, median 6; 3 of the 15 at k = 4). The
  other five (S003, S006, S010, S011, S019) fall back to global-only.
  In the pooled data this criterion is never met, which is consistent
  with pooling being a major contributor to the low per-muscle VAF.
- Per-muscle VAF at k = 4, median across subjects: VL 0.998, RF 0.943,
  VM 0.999, TA 0.999, BF 0.951, ST 0.947, GM 0.901, GL 0.957, SM 0.952,
  SL 0.967, PL 0.967, PB 0.961. The pooled biarticular deficit largely
  disappears within subject. GM (median 0.901) remains the weakest, and
  the number of subjects with VAF >= 0.90 at k = 4 is lowest for GM
  (10/20), then RF and SM (14/20 each) and GL (15/20).
- At the selected k = 3 (`results/sensitivity_per_subject_k3.txt`):
  median global VAF 0.984 [0.979, 0.989], median min per-muscle VAF
  0.807 [0.768, 0.857], and 1 of 20 subjects meets global and every
  per-muscle VAF >= 0.90. GM is again the weakest (median 0.892, 9/20
  subjects >= 0.90), followed by RF (11/20) and ST (12/20); BF, GL and
  SM have 13/20 each.
- The Clark 5%-improvement clause is evaluated here as an absolute gain
  < 0.05 in the metric when adding one module (my operationalization;
  Clark does not give more detail). For the per-muscle variant the
  minimum at k is compared with the minimum at k + 1, whichever muscle
  holds it (`sensitivity.clark_improvement_k`). The walking track reads
  the clause more literally: it follows the muscle or region that is
  worst at k and stops on a gain <= 0.05
  (`walking_analysis.select_k_clark_literal`). The two readings can
  differ; on the pooled STS data they agree because SM is the worst
  muscle at both k = 1 and k = 2. On global VAF it selects k = 2 in
  17/20 subjects. On the *minimum per-muscle* VAF it selects k = 1-4
  (k = 3 in 12/20). Applied to the pooled data, the same clause on
  min per-muscle VAF gives k = 1 (0.283 to 0.284, as noted above) and on
  global VAF gives k = 3 (the step from k = 3 to k = 4 adds 0.037), which
  coincides with the project rule.
- Caveat: a per-subject fit has only 400-500 columns, so a given k can
  fit more of the noise than in the 9900-column pooled fit; per-subject
  VAF at equal k is expected to be higher for that reason alone. The
  per-subject k values are not directly comparable to the pooled k.

**Unit-variance / unit-RMS row scaling of the pooled data** (each muscle
row divided by its SD or RMS before NMF, W rescaled afterwards, VAF
evaluated in original amplitude units; unit-variance scaling before NMF
follows Ting & Chvatal 2010):

| k = 4 | Original pooled | Unit variance | Unit RMS |
|-------|-----------------|---------------|----------|
| Global VAF (original units) | 0.941 | 0.844 | 0.840 |
| Min per-muscle VAF | 0.594 (GM) | 0.694 (SM) | 0.780 (GL) |
| Muscles >= 0.90 | 3/12 | 3/12 | 2/12 |
| VL, VM, TA per-muscle VAF | 0.992, 0.999, 0.996 | 0.829, 0.846, 0.847 | 0.811, 0.824, 0.866 |
| VL and VM in separate components | yes | **no** | **no** |

- After scaling, VL, RF and VM share one dominant component and the
  near-perfect VL/VM/TA reconstruction disappears. Matched-component
  cosine similarity to the original pooled W (Hungarian) is 0.77, 0.93,
  0.70, 0.77 (unit variance) and 0.78, 0.93, 0.73, 0.79 (unit RMS), so
  the four-component structure is only partly preserved.
- The high VL/VM/TA VAF and the VL/VM split in the original solution
  therefore depend at least partly on those channels having the largest
  amplitudes. The global VAF in original units first reaches 0.90 at
  k = 8 with unit variance (0.925) and at k = 7 with unit RMS (0.930).
- With scaling, the min per-muscle VAF at k = 8 is 0.85-0.88, still
  below 0.90 pooled.

The same comparison at the rule-selected k = 3
(`results/sensitivity_unit_variance_k3.txt`):

| k = 3 | Original pooled | Unit variance | Unit RMS |
|-------|-----------------|---------------|----------|
| Global VAF (original units) | 0.904 | 0.836 | 0.827 |
| Min per-muscle VAF | 0.299 (SM) | 0.661 (SM) | 0.668 (SM) |
| Muscles >= 0.90 | 3/12 | 1/12 | 0/12 |
| VL, VM, TA per-muscle VAF | 0.991, 0.998, 0.986 | 0.843, 0.859, 0.842 | 0.819, 0.826, 0.852 |
| VL and VM in separate components | yes | **no** | **no** |

Matched-component cosines to the original pooled k = 3 W are 0.96,
0.78, 0.61 (unit variance) and 0.96, 0.76, 0.65 (unit RMS).

**VL/VM per subject**: VL and VM have different dominant components at
k = 4 in **8 of 20** subjects (S003, S006, S007, S011, S014, S017, S019,
S020) and at k = 3 in **1 of 20** (S017); "dominant" means the component with the largest W x ||H||
contribution to that muscle. This is a fixed convention of mine, and a
muscle sharing two components would still be counted by its largest one.

**What these results do and do not show.** They show that pooling and
amplitude weighting both materially shape the pooled result, and that
the VL/VM split is fragile. They do not identify a cause for the split
(cross-talk, normalization, or biology) and do not replace a
preprocessing audit, which has not been run, or a restart-stability
test at k = 4 (at k = 3 the pooled W is stable across restarts; see
explanation 1 above). Whether the per-subject STS components match each other
across subjects has also not been examined here.

## Validation on level walking (Clark et al. 2010 setting)

The pipeline follows Clark et al. (2010), whose healthy-control analysis
was done on walking. To check the method in the setting it was designed
for, `scripts/run_walking.py` reruns it on Gait120 **level walking** for
the same 20 subjects (S001-S020, right leg). Clark's raw data are not
public, so this is the same method on the same task in a different
healthy cohort, not a reproduction of Clark's numbers. In the review
manuscript this is Section 8.2 and Figure 3.

What is done the way Clark did it:

- one right stride = heel-strike to next heel-strike (Gait120
  `StepXX.TargetFrame`), 101 points per stride (Clark 2010 p.845);
- each muscle normalized to its peak over the subject's self-selected
  walking strides (p.845);
- NMF fitted per subject (per leg), k = 1-5 for the selection rule;
- k chosen by Clark's rule: VAF >= 0.90 for every muscle **and** for each
  of the six gait regions (first double support, two halves of single
  stance, second double support, two halves of swing), or stop when one
  more module raises the lowest muscle/region VAF by <= 0.05 (p.846).
  Regions come from marker-based gait events (`src/walking_events.py`,
  coordinate method after Zeni et al. 2008: heel-strike where the heel
  marker is most anterior relative to the pelvis, toe-off where the toe
  marker is most posterior); right toe-off agrees with the force plate to
  a median 0.55 % of the stride (MAE 3.9 %, n = 50 strides, S011-S020).

Clark's 8 muscles map to 7 Gait120 channels: TA, SO (mean of Gait120 SM
and SL), MG (Gait120 GM), VM, RF, LH (BF), MH (ST). **Gluteus medius has
no Gait120 channel.** All 12 Gait120 muscles are run as a second
variant, and MVC normalization as a comparison. The walking MVC
comparison uses the MVC values stored with the level-walking trials,
which are not the values the STS pipeline uses for S001 (see Method
step 5).

Primary result (7 Clark muscles, peak normalization, per subject;
185 strides, 5-10 per subject, median speed 1.27 m/s):

| | Gait120 (this repo, right leg, n = 20) | Clark 2010 controls (40 legs) |
|---|---|---|
| Modules selected, mean +/- SD | 4.05 +/- 0.76 | 3.6 +/- 0.6 (R), 3.7 +/- 0.7 (L) |
| 2 / 3 / 4 / 5 modules | 0 / 25 / 45 / 30 % | 2.5 / 37.5 / 55 / 5 % |
| Global VAF at k = 4, median [IQR] | 0.971 [0.963, 0.983] | bar chart only (Fig. 3) |
| Self-selected speed | 1.27 m/s (median of subjects, overground) | 1.25 +/- 0.15 m/s |

In 17 of 20 subjects the rule stopped because every muscle and region
reached 0.90, in the other 3 because of the 5% clause. At k = 4 the four
modules match Clark's C2 (SO + MG, late stance, template cosine median
0.97), C4 (MH + LH, late swing / early stance, 0.92), C1 (VM + RF, early
stance, 0.88) and C3 (TA with some RF, around heel-strike and early
swing, 0.83). C1 is the least stable across subjects (inter-subject
cosine 0.71), and in this cohort RF weighs more than VM in C1, the
reverse of Clark's description.

The comparison depends on preprocessing choices. With MVC normalization
the Clark rule picks fewer modules (mean 3.35; 30 % at k = 2) and C1
is no longer recovered (template cosine median 0.42), because MVC
scaling leaves the quadriceps and hamstrings small relative to the
calf and TA. With all 12 Gait120 muscles the selected k spreads from 1
to 5 (mean 3.45). Pooling all subjects into one fit (not Clark's
procedure; 7 Clark muscles, peak normalization) gives k = 3 under
Clark's rule. Across the four combinations
of normalization and muscle set, the mean selected k ranges from 2.65 to
4.05. Results: `results/walking_summary.txt`, `results/walking_*.csv`,
`figures/walking_main.png`, `figures/walking_all12.png`.

Differences from Clark that remain: overground walking with 5-10
strides per subject instead of 30-s treadmill trials; one leg only;
male adults (Gait120 range 20-59) instead of 16 women and 4 men aged
51-83; no gluteus medius; band-pass 40-450 Hz plus 60 Hz notch (as in
the STS pipeline); 57 of 185 strides start or end within 0.25 s of the
EMG trial edge, where filter edge effects are larger.

## Method

EMG pipeline — described as implemented in `src/preprocess.py`,
`src/normalize.py`, and `src/segment.py`, with every deviation from
Clark et al. (2010) annotated explicitly. Clark 2010 p.845 (right
column) specifies the reference pipeline as *"Muscle activation signals
(EMGs) were high-pass filtered (40 Hz) with a zero lag fourth-order
Butterworth filter, demeaned, rectified, and smoothed with a zero lag
fourth-order low-pass (4 Hz) Butterworth filter. To facilitate
comparisons between subjects and among different walking speeds, the
EMG from each muscle was normalized to its peak value from self-selected
walking and resampled at each 1% of the gait cycle. ... (t = no. of
strides × 101)"*. This repository deviates in five places (labelled
`Deviation #1`, `#2`, `#3`, `#5`, `#6` below, with the gap at #4 because
step 4 matches Clark exactly).

1. **Band-pass 40–450 Hz** (zero-lag 4th-order Butterworth via
   `filtfilt`). **Deviation #1 from Clark 2010**: Clark specifies only
   a 40 Hz high-pass with no explicit upper cutoff. The upper cutoff
   at 450 Hz is added here to suppress additional motion artifact in
   the STS task where trunk acceleration is high. Because the
   downstream 4 Hz envelope low-pass (step 4) dominates the final
   smoothed output, this deviation is functionally near-equivalent in
   the envelope domain.
2. **Notch 60 Hz** (Q = 30). **Deviation #2 from Clark 2010**: not in
   Clark's spec; added for the Gait120 dataset, which was recorded in
   South Korea on a 60 Hz power grid.
3. **Full-wave rectification**. **Deviation #3 from Clark 2010**: Clark
   p.845 specifies *demean before rectification*; the current pipeline
   omits the explicit demean step. Because the preceding zero-lag
   band-pass at 40 Hz already removes the DC component, the explicit
   demean is usually a no-op in practice, but for strict Clark
   alignment it should be added.
4. **Low-pass 4 Hz envelope** (zero-lag 4th-order Butterworth), matching
   Clark 2010 p.845 exactly: *"smoothed with a zero lag fourth-order
   low-pass (4 Hz) Butterworth filter"*.
5. **Per-subject amplitude normalization using Gait120 MVCs**.
   **Deviation #5 from Clark 2010**: Clark normalizes each muscle to
   its *peak value from self-selected walking* (p.845). The STS
   pipeline does not use the Gait120 level-walking trials for
   normalization (the separate walking validation track below uses
   Clark's peak normalization on walking). MVC-based normalization
   is a principled adaptation: Gait120 provides per-muscle MVC
   recordings as a separate protocol, which gives an equally
   subject-invariant scale factor. An alternative peak-from-STS
   normalization (the ``'max'`` method in `src/normalize.py`) is also
   implemented and is closer to Clark 2010's principle, though still a
   deviation because the task is sit-to-stand rather than walking.
   The Gait120 "MVC" is not a pure MVC: Boo et al. (2025) define each
   muscle's MVC as the larger of the MVC-trial envelope and the
   task-specific envelope, so the reference value can depend on the
   task. The STS pipeline uses the values stored with the SitToStand
   trials (`ProcessedData.mat`, maximum over trials). For 19 of the 20
   subjects these equal the values stored with the level-walking trials.
   For S001 they differ by up to 186 % of the STS value (largest for SM;
   per muscle the walking value is 0.55 to 2.86 times the STS value),
   which is the `1.86e+00` printed in `results/walking_summary.txt`.
   The STS results have not been rerun with S001 normalized by its
   walking values.
6. Time normalization to **100 points per cycle**
   (`scipy.signal.resample_poly`). **Deviation #6 from Clark 2010**:
   Clark uses 101 points covering 0–100% of the cycle (verbatim from
   Clark 2010 p.845: *"t = no. of strides × 101"*); this pipeline uses
   100 points (off-by-one convention). This is a minor discretization
   choice with negligible impact on NMF decomposition, but it is a
   real off-by-one relative to Clark's spec. `resample_poly` treats the
   samples outside each cycle as zeros, so both ends of every cycle are
   distorted: the first sample is attenuated and the samples next to it
   and at the end overshoot. The mean envelope over all cycles and
   muscles is 0.0093 at t = 0 against 0.0200 at t = 1, and 0.0437 at
   t = 98 against 0.0494 at t = 99 (`results/sts_cycle_edges.txt`).
   The dip at 0 % in Figure 1 B and D is the visible part. The results
   have not been rerun with an edge-preserving resampler.
7. NMF decomposition via `sklearn.decomposition.NMF`
   (`init='nndsvda'`, `max_iter=1000`, with a 1 nndsvda + 49 random
   restart policy keeping the lowest-Frobenius-error run). **Note**:
   the restart count is a defensive local choice, not a Clark 2010
   protocol — Clark 2010 does not specify a restart count and cites
   *Lee and Seung 1999* + *Ting and Macpherson 2005* for the NNMF
   algorithm itself.
8. k selection by this project's rule adapted from Clark 2010 (global
   VAF ≥ 0.90 AND per-muscle VAF ≥ 0.90, each muscle over the whole
   cycle). The per-muscle test matches Clark's. The rule departs from
   Clark in two ways: Clark set no global threshold, and Clark also
   required each of six gait regions, pooled across muscles, to reach
   0.90, or accepted a model order beyond which one more module improved
   the worst muscle or region by less than 5%; neither the region test
   nor the 5% clause is applied here.
   When the rule is not satisfied at any k in the sweep, the global-side
   fallback (smallest k meeting global ≥ 0.90) is used and the per-muscle shortfall is
   documented as an open question
   (see [Open Methodological Questions](#open-methodological-questions)).
   VAF is computed using the uncentered formulation described by
   Ting & Chvatal (2010). With a centered denominator the same k = 3
   fit gives 0.862 (centered on the grand mean of V) or 0.820 (centered
   on each muscle's mean), both below 0.90, so selecting k = 3 depends
   on the uncentered convention. VL, VM and TA carry 79.8% of the
   squared signal, and keeping only those three rows, with no synergy
   at all, already gives an uncentered global VAF of 0.798. Computed
   from `data/processed/V_matrix.npy`, `results/W_final.npy` and
   `results/H_final.npy`.

*Note*: cross-subject synergy alignment via Hungarian matching
(`src/align.py`) is implemented as an auxiliary tool for exploratory
cross-subject analysis (`notebooks/05_cross_subject.py`) and is not
part of the main k-selection pipeline described above.

## Dataset

- **Source**: Gait120 (Boo et al., *Sci Data* 2025, CC BY 4.0)
- **Download**: https://springernature.figshare.com/articles/dataset/27677016
- **Subjects used**: 20 healthy male adults (S001–S020)
- **EMG**: 12 right lower-limb muscles at **2000 Hz**
  (VL, RF, VM, TA, BF, ST, GM, GL, SM, SL, PL, PB)

  > **⚠️ Abbreviation disambiguation (important)**: Gait120 uses
  > non-standard soleus labels. Boo et al. (2025) p.4 verbatim:
  > *"soleus medialis (SM), soleus lateralis (SL), peroneus longus
  > (PL), and peroneus brevis (PB)"*. In this repository, following
  > Boo 2025 exactly:
  > - `GM` = gastrocnemius medialis, `GL` = gastrocnemius lateralis
  > - **`SM` = soleus medialis (medial portion of the soleus), `SL` =
  >   soleus lateralis (lateral portion of the soleus)**. Note: the
  >   soleus is strictly a single muscle and does not anatomically have
  >   two distinct "heads" the way gastrocnemius does; Boo 2025 uses
  >   `medialis`/`lateralis` to refer to two electrode sites over the
  >   medial and lateral portions of the soleus belly, not two separate
  >   heads.
  > - `SM` here is **not** semimembranosus, and `SL` here is **not**
  >   semitendinosus or any other muscle — both labels refer to soleus
  >   electrode sites.
  > - Standard EMG convention would use `SOL` (or `SO`) for soleus and
  >   reserve `SM` for semimembranosus; readers familiar with that
  >   convention should re-parse this repository's tables accordingly.

- **Task**: Sit-to-stand with marker-based STS cycle boundaries (the
  `Step01.TargetFrame` marker within each `Trial0X` defines the cycle endpoint)
- **MVC**: Gait120 provides per-muscle MVC reference values, used
  directly for per-subject amplitude normalization (Gait120 defines them
  as the larger of the MVC-trial and task envelopes; see Method step 5)

### Frame alignment of the STS cycle

`EMGs_raw` of each Gait120 trial is cropped to that trial's `TotalFrame`
window (its length is always `(TotalFrame[1] - TotalFrame[0] + 1) * 20`
samples), while `Step01.TargetFrame` is given in absolute mocap frames.
The cycle is therefore sliced as
`[(TargetFrame[0] - TotalFrame[0]) * 20, (TargetFrame[1] - TotalFrame[0] + 1) * 20)`.
Versions before 2026-10-15 used `(TargetFrame[0] - 1) * 20`, which is only
correct when `TotalFrame` starts at frame 1. That held for 32 of the 99
cycles. The other 67 started 6 to 144 mocap frames (0.06 to 1.44 s) too late,
and 19 of those were also cut short at the end of the recording (for example S013 T1:
960 of 2740 samples). These counts are printed by `scripts/check_sts_edges.py`
(`results/sts_cycle_edges.txt`). `StsTrial.cycle_samples` now raises if `TargetFrame`
lies outside `TotalFrame` or if the EMG length does not match
`TotalFrame`. The walking track (`src/walking.py`) uses the same offset.
Fixed and rerun on 2026-10-15; all STS numbers in this README come from
the rerun (tests: `TestCycleSamples` in `tests/test_gait120.py`).

Many STS cycles sit close to the edge of the cropped EMG trial. 44 of the
99 cycles start or end within 0.25 s of it (42 with less than 0.25 s
before the cycle, 7 with less than 0.25 s after it), and 24 start at EMG
sample 0 (median lead-in 0.29 s; `results/sts_cycle_edges.txt`). There
the zero-lag band-pass and 4 Hz envelope filters depend on the edge
padding in `src/preprocess.py`, so the envelope at the start of these
cycles is less reliable. The walking track has the same issue (57 of 185
strides). No sensitivity rerun without these cycles has been done.

### Note on the `.mat` format

Gait120 stores EMG matrices as MATLAB `table` objects serialized via the
`MCOS` / `FileWrapper__` subsystem. Neither `scipy.io.loadmat` nor
`pymatreader` decodes this format automatically. This repository implements
a minimal parser in `src/gait120_mcos.py` that walks the
`__function_workspace__` cell pool, and `src/gait120.py` uses object
reference IDs (ref_id 1–70) to map each trial back to its data cell.

## Repository layout

```
muscle-synergy-sts-nmf/
|-- README.md
|-- LICENSE
|-- environment.yml
|-- requirements.txt
|-- requirements-lock.txt     # exact versions that produced results/
|-- data/
|   |-- processed/            # V matrix cache written by build_v_matrix.py
|-- src/
|   |-- __init__.py
|   |-- gait120.py            # trial loader and ref-id mapping
|   |-- gait120_mcos.py       # minimal MATLAB MCOS / FileWrapper__ parser
|   |-- preprocess.py         # EMG pipeline adapted from Clark 2010
|   |-- segment.py            # STS cycle extraction + time normalization
|   |-- normalize.py          # amplitude normalization helpers
|   |-- nmf_fit.py            # NMF k=1..8 driver with restart logic
|   |-- vaf.py                # global and per-muscle VAF (uncentered)
|   |-- align.py              # cross-subject synergy alignment (Hungarian)
|   |-- sensitivity.py        # per-subject split, row scaling, VL/VM checks
|   |-- visualize.py          # Figure 1 (4-panel composite)
|   |-- walking.py            # level-walking loader, stride slicing, Clark muscle map
|   |-- walking_events.py     # marker-based gait events and Clark regions
|   |-- walking_analysis.py   # region VAF, Clark k rule, C1-C4 template matching
|   |-- walking_figure.py     # walking validation figure (4 panels)
|-- scripts/
|   |-- build_v_matrix.py     # preprocess + segment + MVC normalize
|   |-- run_nmf.py            # NMF sweep + dual-rule k selection (global fallback)
|   |-- make_figure1.py       # render figures/figure1_main.png
|   |-- run_sensitivity.py    # per-subject + unit-variance sensitivity analyses
|   |-- run_walking.py        # level-walking validation against Clark 2010
|   |-- run_restart_stability.py  # k = 3 W across restart batches
|   |-- check_sts_edges.py    # STS cycle position in the EMG trial
|   |-- probe_one.m           # MATLAB utility for manual dataset inspection
|-- notebooks/                # .py files with `# %%` cell markers
|   |-- 01_eda.py
|   |-- 02_preprocess_demo.py
|   |-- 03_nmf_fit.py
|   |-- 04_figure1.py
|   |-- 05_cross_subject.py   # exploratory, not part of the main pipeline
|-- tests/                    # pytest suite for src/ modules
|   |-- __init__.py
|   |-- test_gait120.py       # Gait120 subject loader tests
|   |-- test_preprocess.py    # EMG pipeline tests
|   |-- test_segment.py       # STS cycle extraction tests
|   |-- test_normalize.py     # amplitude normalization tests
|   |-- test_nmf_fit.py       # NMF fit and k-selection tests
|   |-- test_vaf.py           # VAF computation tests
|   |-- test_align.py         # synergy alignment tests
|   |-- test_sensitivity.py   # sensitivity helper tests
|   |-- test_walking.py       # walking validation tests
|-- results/
|-- figures/
```

## Reproduce

The committed results were produced with CPython 3.14.0 on Windows 11
with numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, pandas 2.3.3 and
matplotlib 3.10.8 (full list in `requirements-lock.txt`, also pinned in
`environment.yml`). On that setup the scripts reproduce the committed
numeric outputs exactly (apart from PDF date stamps and `Runtime:`
lines). Other versions were not tested. Because NMF uses random
initializations and k = 3 clears the 0.90 global-VAF threshold by only
0.004, other versions may give slightly different VAF values and, in
principle, a different k.

```bash
conda env create -f environment.yml
conda activate synergy-sts
# or: pip install -r requirements-lock.txt

# Download Gait120 S001-S020 from Figshare and place the extracted
# Gait120_001_to_010/ and Gait120_011_to_020/ folders next to this README.
# https://springernature.figshare.com/articles/dataset/27677016

# Run the pipeline end-to-end
python scripts/build_v_matrix.py   # preprocess + segment + MVC normalize
python scripts/run_nmf.py          # NMF sweep + dual-rule k selection (global fallback)
python scripts/make_figure1.py     # render figures/figure1_main.png
python scripts/run_sensitivity.py  # per-subject + unit-variance sensitivity (~4 min)
python scripts/run_sensitivity.py --k-report 3  # same, summaries at k = 3 (*_k3 files)
python scripts/run_walking.py      # level-walking validation (~18 min)
python scripts/run_restart_stability.py  # k = 3 restart check (< 1 min)
python scripts/check_sts_edges.py  # STS cycle edge counts (needs raw data)

# Run the test suite (tests that need the raw Gait120 files are
# skipped when the folders are absent)
pytest tests/
```

Outputs land in `data/processed/`, `results/`, and `figures/`.

## Limitations

- Healthy male adults only (no female subjects, older adults, or clinical
  populations)
- Right limb only (no bilateral asymmetry)
- No longitudinal sessions (cross-sectional single-visit data only)
- Two open methodological questions are documented separately under
  [Open Methodological Questions](#open-methodological-questions): the
  provisional VL/VM split observation, and the biarticular per-muscle
  VAF gap
- Implementation polish exceeds the author's current ability to write from
  first principles unaided (see Acknowledgments below)

## Acknowledgments

This pipeline was built as a learning project by an applicant transitioning
from the humanities into computational biomechanics, with substantial help
from generative-AI coding assistants (Claude, ChatGPT) used as a learning
partner and pair programmer, alongside online tutorials and the published
methods of Clark et al. (2010) and Yang & An (2019). The design decisions,
the choice of methods (Clark 2010-adapted protocol, dual-rule k
selection with global fallback, Hungarian alignment), and the interpretation of the results are the author's own;
the implementation polish reflects AI tooling, and the author is still
working hands-on to consolidate her understanding of every design choice.

## Future Work

This pipeline is a preliminary step toward a Master's thesis extending
muscle synergy analysis to Parkinson's disease (PD) longitudinal cohorts.
The planned working hypothesis is **temporal-before-structural degradation**,
informed by Braak staging and Cheung et al.'s (2012) three
**upper-limb post-stroke** synergy reorganization modes (preservation,
merging, and fractionation; Cheung et al. derived this framework from
upper-limb EMG of 31 stroke patients spanning acute to chronic
post-stroke durations, with the fractionation subset restricted to n
= 18 chronic patients per their Fig. 4D, and its direct applicability
to lower-limb STS reorganization in PD is itself one of the empirical
questions this thesis would test). Following Allen et al. (2017, as cited
in Lanzani et al. 2025), the structural features tracked will be **module
distinctness and inter-synergy cosine similarity** rather than synergy
count itself, which Allen showed to be an unreliable marker of
neuromuscular control change in PD.

A first-order prediction, cautiously extrapolated from Yang & An (2019)'s
stroke findings, is that the temporal features of the hip-raising synergy
(Yang & An 2019's Synergy 2, containing TA + RF + VM + VL as a single
forward-body / hip-rise module) will decline earliest in PD due to
bradykinesia. Whether this extrapolation holds across disease mechanisms
(cortical damage in stroke versus basal ganglia dysfunction in PD) is
itself an empirical question the thesis would test.

### Transfer learning note

This Gait120 pipeline will **not** serve as a pretraining substrate for
the planned three-level transfer learning (healthy → stroke → PD),
because Gait120's 12 right lower-limb muscles do not cover the 15-muscle
configuration used by Yang & An (2019). Yang & An (p.2120) measure five
trunk and hip muscles that Gait120 omits entirely — RA (rectus
abdominis), EO (abdominal external oblique), ES (erector spine,
Yang's spelling), GMAX (gluteus maximus), and GMED (gluteus medius) —
while Gait120 adds one distal lower-limb channel (PB, peroneus
brevis) that Yang & An do not use and splits its soleus measurement
into two electrodes (`SM` soleus medialis + `SL` soleus lateralis)
where Yang & An use a single `SOL` channel.

**Medial hamstring mismatch (important)**: Yang & An's `SEMI`
explicitly denotes **semimembranosus** (p.2120, verbatim:
*"biceps femoris long head (BF), semimembranosus (SEMI)"*), whereas
Gait120's `ST` denotes **semitendinosus**. These are two distinct
muscles of the medial hamstring group, adjacent but anatomically
separate; they cannot be treated as interchangeable. Yang & An also
specify `BF` as the **long head** of biceps femoris, whereas Gait120's
`BF` is unspecified (surface EMG typically accesses the long head, so
the overlap is plausible but not guaranteed).

Counting strictly: **nine muscles are shared** across both sets — VL,
RF, VM, TA, BF (Gait120 unspecified ≈ Yang long head), GM/GASM,
GL/GASL, PL/PER, and soleus (Gait120's SM+SL averaged against Yang's
single SOL). Medial hamstring is **not** a shared channel (Yang
records semimembranosus, Gait120 records semitendinosus). Yang-only
(6): RA, EO, ES, GMED, GMAX, SEMI. Gait120-only (3): ST, PB, and the
second soleus electrode. The channel mismatch makes direct encoder
transfer impractical even before the hamstring disambiguation.
Gait120 instead serves as this preliminary self-study substrate, and
the laboratory's own 15-muscle healthy data will be used for Level 1
pretraining.

## Citations

- Clark DJ, Ting LH, Zajac FE, Neptune RR, Kautz SA. Merging of healthy
  motor modules predicts reduced locomotor performance and muscle
  coordination complexity post-stroke. *J Neurophysiol* 2010;
  103:844–857.
- Yang N, An Q, Kogami H, et al. Temporal features of muscle synergies
  in sit-to-stand motion reflect the motor impairment of post-stroke
  patients. *IEEE Trans Neural Syst Rehabil Eng* 2019; 27(10):2118–2127.
- Cheung VCK, Turolla A, Agostini M, et al. Muscle synergy patterns as
  physiological markers of motor cortical damage. *PNAS* 2012;
  109(36):14652–14656.
- Ting LH, Chvatal SA. Decomposing muscle activity in motor tasks:
  methods and interpretation. In: Danion F, Latash M (eds.), *Motor
  Control: Theories, Experiments, and Applications*. Oxford University
  Press, 2010, p. 102-138. (Source of the uncentered VAF formulation used
  in `src/vaf.py` and of the unit-variance scaling convention.)
- Allen JL, et al. *J Neurophysiol* 2017. (Encountered via Lanzani et al.
  2025; cited for the warning that synergy count alone is not a reliable
  marker of neuromuscular control change in Parkinson's disease.)
- Lanzani V, Brambilla C, Scano A. A methodological scoping review on
  EMG processing and synergy-based results in muscle synergy studies
  in Parkinson's disease. *Front Bioeng Biotechnol* 2025; 12:1445447.
- Boo J, Seo D, Kim M, Koo S. Comprehensive human locomotion and
  electromyography dataset: Gait120. *Sci Data* 2025; 12:1023.
  doi:10.1038/s41597-025-05391-0. Dataset: doi:10.6084/m9.figshare.27677016
- Zeni JA Jr, Richards JG, Higginson JS. Two simple methods for
  determining gait events during treadmill and overground walking using
  kinematic data. *Gait Posture* 2008; 27(4):710-714.
  doi:10.1016/j.gaitpost.2007.07.007

## License

The code in this repository is released under the MIT License (see
`LICENSE`).

The files in `data/processed/` and the numeric outputs in `results/` are
derived from the Gait120 dataset (Boo et al., 2025,
doi:10.6084/m9.figshare.27677016), which is distributed under CC BY 4.0.
These derived data remain under CC BY 4.0, not the MIT License; reuse
them with attribution to Boo et al. (2025). The raw Gait120 files are
not included.
