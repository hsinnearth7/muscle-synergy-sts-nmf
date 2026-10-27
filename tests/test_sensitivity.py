"""Tests for the sensitivity-analysis helpers."""

import numpy as np
import pytest

from src.nmf_fit import NMFResult
from src.sensitivity import (
    clark_improvement_k,
    component_cosines,
    report_suffix,
    dominant_component,
    rescaled_metrics,
    row_scale_factors,
    scale_rows,
    split_by_subject,
    unscale_W,
    vl_vm_separated,
)
from src.vaf import global_vaf, per_muscle_vaf


def _V(n_cycles: int = 6, n_muscles: int = 4, pts: int = 10) -> np.ndarray:
    rng = np.random.RandomState(0)
    return rng.rand(n_muscles, n_cycles * pts) * np.arange(1, n_muscles + 1)[:, None]


class TestSplitBySubject:
    def test_shapes_and_order(self):
        V = _V()
        parts = split_by_subject(V, ["A", "A", "B", "B", "B", "C"], cycle_points=10)
        assert list(parts) == ["A", "B", "C"]
        assert parts["A"].shape == (4, 20)
        assert parts["B"].shape == (4, 30)
        assert parts["C"].shape == (4, 10)
        assert np.array_equal(parts["C"], V[:, 50:60])

    def test_non_contiguous_subject(self):
        V = _V()
        parts = split_by_subject(V, ["A", "B", "A", "B", "A", "B"], cycle_points=10)
        expected = np.hstack([V[:, 0:10], V[:, 20:30], V[:, 40:50]])
        assert np.array_equal(parts["A"], expected)

    def test_columns_conserved(self):
        V = _V()
        parts = split_by_subject(V, ["A", "A", "B", "B", "B", "C"], cycle_points=10)
        assert sum(p.shape[1] for p in parts.values()) == V.shape[1]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            split_by_subject(_V(), ["A", "B"], cycle_points=10)


class TestScaling:
    @pytest.mark.parametrize("method", ["std", "rms"])
    def test_round_trip(self, method):
        V = _V()
        s = row_scale_factors(V, method)
        assert np.allclose(scale_rows(V, s) * s[:, None], V)

    def test_unit_scale(self):
        V = _V()
        assert np.allclose(scale_rows(V, row_scale_factors(V, "std")).std(axis=1), 1.0)
        rms = np.sqrt(np.mean(scale_rows(V, row_scale_factors(V, "rms")) ** 2, axis=1))
        assert np.allclose(rms, 1.0)

    def test_does_not_mutate_input(self):
        V = _V()
        before = V.copy()
        scale_rows(V, row_scale_factors(V))
        assert np.array_equal(V, before)

    def test_bad_method_and_zero_row(self):
        with pytest.raises(ValueError):
            row_scale_factors(_V(), "bogus")
        V = _V()
        V[2] = 0.0
        with pytest.raises(ValueError):
            row_scale_factors(V)

    def test_per_muscle_vaf_invariant_to_row_scaling(self):
        rng = np.random.RandomState(1)
        V = rng.rand(5, 40) + 0.1
        W, H = rng.rand(5, 2), rng.rand(2, 40)
        s = row_scale_factors(V)
        scaled = per_muscle_vaf(scale_rows(V, s), W, H)
        orig = per_muscle_vaf(V, unscale_W(W, s), H)
        assert np.allclose(scaled, orig)

    def test_rescaled_metrics_matches_direct(self):
        rng = np.random.RandomState(2)
        V = rng.rand(5, 40) + 0.1
        s = row_scale_factors(V)
        W, H = rng.rand(5, 2), rng.rand(2, 40)
        res = NMFResult(2, W, H, 0.0, "random", 0, 0.0, np.zeros(5))
        g, pm, W0 = rescaled_metrics(V, res, s)
        assert g == pytest.approx(global_vaf(V, W * s[:, None], H))
        assert np.allclose(W0, W * s[:, None])
        assert pm.shape == (5,)


class TestComponents:
    def test_dominant_component_ignores_w_h_scale(self):
        W = np.array([[1.0, 0.1], [0.1, 1.0]])
        H = np.array([[1.0, 1.0], [1.0, 1.0]])
        assert list(dominant_component(W, H)) == [0, 1]
        # rescaling W column 0 up and H row 0 down leaves the product unchanged
        W2, H2 = W * [10.0, 1.0], H / np.array([[10.0], [1.0]])
        assert list(dominant_component(W2, H2)) == [0, 1]

    def test_vl_vm_separated(self):
        H = np.ones((2, 5))
        assert vl_vm_separated(np.array([[1.0, 0.0], [0.0, 1.0]]), H, 0, 1)
        assert not vl_vm_separated(np.array([[1.0, 0.1], [0.9, 0.1]]), H, 0, 1)

    def test_component_cosines_permutation(self):
        rng = np.random.RandomState(3)
        W = rng.rand(12, 4)
        cos, perm = component_cosines(W, W[:, [2, 0, 3, 1]])
        assert np.allclose(cos, 1.0)
        assert sorted(perm) == [0, 1, 2, 3]


class TestClarkImprovement:
    def test_stops_when_gain_below_threshold(self):
        assert clark_improvement_k({1: 0.5, 2: 0.8, 3: 0.82, 4: 0.9}) == 2

    def test_falls_back_to_max_k(self):
        assert clark_improvement_k({1: 0.1, 2: 0.3, 3: 0.5}) == 3

    def test_k1_when_second_module_adds_little(self):
        assert clark_improvement_k({1: 0.27, 2: 0.275, 3: 0.31}) == 1


class TestReportSuffix:
    def test_default_k4_keeps_original_file_names(self):
        assert report_suffix(4) == ""

    def test_other_k_gets_suffix(self):
        assert report_suffix(3) == "_k3"

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            report_suffix(0)
