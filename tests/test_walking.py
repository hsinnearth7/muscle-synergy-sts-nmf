"""Tests for the level-walking track (stride assembly, mapping, events, k rule)."""

from pathlib import Path

import numpy as np
import pytest

from src import MUSCLE_NAMES
from src.normalize import stack_subjects_to_V
from src.walking import (
    CLARK_OVERLAP, WalkingTrial, cycles_to_V, load_walking_subject, map_mvc_to_clark,
    map_to_clark, normalize_walking, resample_stride,
)
from src.walking_analysis import (
    clark_templates, match_to_clark, mean_stride_activation, pairwise_cosine, region_share,
    region_vaf, select_k_clark_literal,
)
from src.walking_events import (
    StrideEvents, TrcData, detect_stride_events, force_plate_right_toe_off, read_mot_vertical,
    read_trc, region_labels, stride_speed,
)

ROOT = Path(__file__).resolve().parent.parent
S001_DIR = ROOT / "Gait120_001_to_010" / "S001"


def _trial(total=(100, 199), strides=((120, 170),)):
    n = (total[1] - total[0] + 1) * 20
    return WalkingTrial("SX", 1, np.zeros((n, 12)), total, strides)


class TestStrideAssembly:
    def test_offset_uses_total_frame_start(self):
        s, e = _trial().stride_samples(0)
        assert (s, e) == ((120 - 100) * 20, (170 - 100) * 20 + 1)

    def test_stride_outside_trial_raises(self):
        with pytest.raises(ValueError):
            _trial(strides=((90, 150),)).stride_samples(0)
        with pytest.raises(ValueError):
            _trial(strides=((150, 120),)).stride_samples(0)

    def test_resample_keeps_endpoints_and_is_linear(self):
        ramp = np.linspace(0.0, 1.0, 2001)[:, None] * np.array([1.0, 2.0])
        out = resample_stride(ramp, 101)
        assert out.shape == (101, 2)
        assert np.allclose(out[:, 0], np.linspace(0, 1, 101))
        assert out[0, 1] == 0.0 and out[-1, 1] == pytest.approx(2.0)

    def test_resample_rejects_bad_shape(self):
        with pytest.raises(ValueError):
            resample_stride(np.ones(10), 101)

    def test_cycles_to_v_matches_sts_layout(self):
        x = np.random.RandomState(0).rand(3, 101, 7)
        assert np.array_equal(cycles_to_V(x), stack_subjects_to_V([x]))


class TestMuscleMapping:
    def test_overlap_set_excludes_gluteus_medius(self):
        assert CLARK_OVERLAP == ("TA", "SO", "MG", "VM", "RF", "LH", "MH")

    def test_map_to_clark_channels(self):
        x = np.arange(12, dtype=float)[None, :]   # value = Gait120 channel index
        out = map_to_clark(x)[0]
        idx = {m: MUSCLE_NAMES.index(m) for m in MUSCLE_NAMES}
        expected = [idx["TA"], 0.5 * (idx["SM"] + idx["SL"]), idx["GM"], idx["VM"],
                    idx["RF"], idx["BF"], idx["ST"]]
        assert np.allclose(out, expected)

    def test_map_works_on_3d_and_mvc(self):
        x = np.random.RandomState(1).rand(2, 5, 12)
        assert map_to_clark(x).shape == (2, 5, 7)
        assert map_mvc_to_clark(np.ones(12)).shape == (7,)

    def test_wrong_channel_count_raises(self):
        with pytest.raises(ValueError):
            map_to_clark(np.ones((4, 11)))


class TestNormalization:
    def _cyc(self):
        return np.random.RandomState(2).rand(4, 101, 12) * np.arange(1, 13)

    def test_peak_gives_unit_max_per_muscle(self):
        for mset, m in (("all12", 12), ("clark7", 7)):
            x, names = normalize_walking(self._cyc(), "peak", mset)
            assert len(names) == m
            assert np.allclose(x.max(axis=(0, 1)), 1.0, atol=1e-5)

    def test_mvc_divides_before_mapping(self):
        cyc, mvc = self._cyc(), np.arange(1, 13, dtype=float) * 2
        x, _ = normalize_walking(cyc, "mvc", "clark7", mvc)
        assert np.allclose(x, map_to_clark(cyc / (mvc + 1e-7)))

    def test_bad_arguments_raise(self):
        with pytest.raises(ValueError):
            normalize_walking(self._cyc(), "mvc", "all12", None)
        with pytest.raises(ValueError):
            normalize_walking(self._cyc(), "rms", "all12")
        with pytest.raises(ValueError):
            normalize_walking(self._cyc(), "peak", "eight")

    def test_does_not_mutate_input(self):
        cyc = self._cyc()
        before = cyc.copy()
        normalize_walking(cyc, "peak", "clark7")
        assert np.array_equal(cyc, before)


def _synthetic_trc(direction=(1.0, 0.0, 0.0), n=101, lto=0.12, lhs=0.5, rto=0.62):
    t = np.linspace(0, 1, n)
    d = np.asarray(direction)
    pelvis = np.outer(1200.0 * t, d) + np.array([0.0, 900.0, 0.0])

    def foot(extreme_at, sign):   # relative position with one extreme at extreme_at
        rel = sign * (300.0 - 400.0 * (t - extreme_at) ** 2)
        return pelvis + np.outer(rel, d)

    markers = {k: pelvis.copy() for k in ("LASI", "RASI", "LPSI", "RPSI")}
    markers["LTOE"] = foot(lto, -1.0)    # min of relative position at lto
    markers["LHEE"] = foot(lhs, +1.0)    # max at lhs
    markers["RTOE"] = foot(rto, -1.0)    # min at rto
    return TrcData(start_frame=1, rate=100.0, markers=markers)


class TestEvents:
    @pytest.mark.parametrize("direction", [(1, 0, 0), (0, 0, -1)])
    def test_detects_synthetic_events(self, direction):
        ev = detect_stride_events(_synthetic_trc(direction))
        assert ev.left_toe_off == pytest.approx(0.12)
        assert ev.left_heel_strike == pytest.approx(0.5)
        assert ev.right_toe_off == pytest.approx(0.62)

    def test_stride_speed(self):
        assert stride_speed(_synthetic_trc()) == pytest.approx(1.2)

    def test_region_labels(self):
        lab = region_labels(StrideEvents(0.1, 0.5, 0.6), 101)
        assert lab[0] == 1 and lab[-1] == 6
        assert np.all(np.diff(lab) >= 0)
        assert [int((lab == r).sum()) for r in range(1, 7)] == [10, 20, 20, 10, 20, 21]

    def test_region_labels_reject_unordered(self):
        with pytest.raises(ValueError):
            region_labels(StrideEvents(0.5, 0.4, 0.6))

    def test_read_trc(self, tmp_path):
        names = ["LASI", "RASI"]
        lines = [
            "PathFileType\t4\t(X/Y/Z)\tx.trc",
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
            "OrigDataStartFrame\tOrigNumFrames",
            "100.00\t100.00\t2\t2\tmm\t100.00\t478\t2",
            "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t\t",
            "\t\tX1\tY1\tZ1\tX2\tY2\tZ2",
            "",
            "478\t4.77\t1\t2\t3\t4\t5\t6",
            "479\t4.78\t1.5\t2\t3\t\t5\t6",
        ]
        p = tmp_path / "s.trc"
        p.write_text("\n".join(lines) + "\n")
        trc = read_trc(p)
        assert trc.start_frame == 478 and trc.rate == 100.0 and trc.n_frames == 2
        assert np.allclose(trc.markers["LASI"][1], [1.5, 2, 3])
        assert np.isnan(trc.markers["RASI"][1, 0])

    def test_read_mot_and_force_plate_toe_off(self, tmp_path):
        n = 201
        right = np.where(np.arange(n) < 120, 600.0, 0.0)          # off at 120/200 = 0.6
        left = np.where(np.arange(n) < 20, 300.0, 0.0)            # unloading at start
        right[0] = 25.0                                           # just struck
        rows = [f"{i / 2000:.4f}\t0\t{right[i]}\t0\t0\t{left[i]}\t0" for i in range(n)]
        p = tmp_path / "s.mot"
        p.write_text("Step01\nversion=1\nendheader\ntime\tground_force1_vx\tground_force1_vy\t"
                     "ground_force1_vz\tground_force2_vx\tground_force2_vy\tground_force2_vz\n"
                     + "\n".join(rows) + "\n")
        _, vgrf = read_mot_vertical(p)
        assert vgrf.shape == (n, 2)
        assert force_plate_right_toe_off(vgrf) == pytest.approx(0.6)
        assert force_plate_right_toe_off(np.zeros((n, 2))) is None


class TestRegionVaf:
    def test_perfect_and_known_values(self):
        rng = np.random.RandomState(3)
        W, H = rng.rand(3, 2), rng.rand(2, 12)
        V = W @ H
        lab = np.repeat(np.arange(1, 7), 2)
        assert np.allclose(region_vaf(V, W, H, lab), 1.0)
        assert np.allclose(region_vaf(V, W * 0, H, lab), 0.0)

    def test_label_mismatch_raises(self):
        with pytest.raises(ValueError):
            region_vaf(np.ones((2, 6)), np.ones((2, 1)), np.ones((1, 6)), np.ones(5))


class TestClarkRule:
    def test_stops_when_all_muscles_and_regions_pass(self):
        pm = {1: [0.5, 0.6], 2: [0.8, 0.85], 3: [0.95, 0.92], 4: [0.99, 0.99]}
        rg = {k: [0.95] * 6 for k in pm}
        assert select_k_clark_literal(pm, rg) == (3, "all>=thr")

    def test_region_failure_blocks_selection(self):
        pm = {k: [0.95, 0.95] for k in (1, 2, 3)}
        rg = {1: [0.5] * 6, 2: [0.7] * 6, 3: [0.95] * 6}
        assert select_k_clark_literal(pm, rg) == (3, "all>=thr")
        assert select_k_clark_literal(pm, None) == (1, "all>=thr")

    def test_five_percent_clause_on_lowest(self):
        pm = {1: [0.5, 0.9], 2: [0.53, 0.99], 3: [0.95, 0.99]}
        assert select_k_clark_literal(pm, None) == (1, "gain<5%")

    def test_k_max_cap(self):
        pm = {k: [0.1 * k] for k in range(1, 9)}
        assert select_k_clark_literal(pm, None) == (5, "k_max")


class TestClarkModules:
    def test_templates_in_both_spaces(self):
        T7, mods = clark_templates(CLARK_OVERLAP)
        assert mods == ("C1", "C2", "C3", "C4")
        col = {m: set(np.array(CLARK_OVERLAP)[T7[:, i] > 0]) for i, m in enumerate(mods)}
        assert col == {"C1": {"VM", "RF"}, "C2": {"SO", "MG"}, "C3": {"TA", "RF"},
                       "C4": {"MH", "LH"}}
        T12, _ = clark_templates(MUSCLE_NAMES)
        assert set(np.array(MUSCLE_NAMES)[T12[:, 1] > 0]) == {"GM", "SM", "SL"}
        assert set(np.array(MUSCLE_NAMES)[T12[:, 3] > 0]) == {"BF", "ST"}

    def test_match_recovers_permutation(self):
        T, _ = clark_templates(CLARK_OVERLAP)
        cos, perm = match_to_clark(T[:, [2, 0, 3, 1]] * 3.0, CLARK_OVERLAP)
        assert np.allclose(cos, 1.0)
        assert list(perm) == [1, 3, 0, 2]

    def test_helpers(self):
        H = np.tile(np.arange(5.0), (2, 3))
        assert np.allclose(mean_stride_activation(H, 5), np.tile(np.arange(5.0), (2, 1)))
        with pytest.raises(ValueError):
            mean_stride_activation(H, 4)
        assert pairwise_cosine(np.array([[1.0, 0], [2.0, 0]])) == pytest.approx(1.0)
        assert np.isnan(pairwise_cosine(np.ones((1, 3))))
        sh = region_share(np.ones(6), np.arange(1, 7))
        assert np.allclose(sh, 1 / 6)


@pytest.mark.skipif(not S001_DIR.exists(), reason="Gait120 S001 not present")
class TestLoadWalkingSubject:
    def test_loads_s001(self):
        subj = load_walking_subject(S001_DIR)
        assert subj.subject_id == "S001"
        assert len(subj.trials) == 5 and subj.n_strides == 10
        assert subj.mvc_per_muscle.shape == (12,)
        for tr in subj.trials:
            n = (tr.total_frame[1] - tr.total_frame[0] + 1) * 20
            assert tr.emg_raw.shape == (n, 12)
            for k in range(len(tr.strides)):
                s, e = tr.stride_samples(k)
                assert 0 <= s < e <= n
                assert 0.8 < (e - 1 - s) / 2000 < 1.4      # one stride ~1 s
