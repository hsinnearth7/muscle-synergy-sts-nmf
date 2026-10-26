"""Tests for Gait120 subject loading.

The frame-offset tests use synthetic trials. The loader tests read
Gait120 S001, which is not bundled (raw data are gitignored); they are
skipped when ``Gait120_001_to_010/S001`` is absent.
"""

from pathlib import Path

import numpy as np
import pytest

from src.gait120 import StsTrial, load_subject


ROOT = Path(__file__).resolve().parent.parent
S001_DIR = ROOT / "Gait120_001_to_010" / "S001"
needs_s001 = pytest.mark.skipif(
    not S001_DIR.exists(), reason="Gait120 S001 raw data not present"
)


@needs_s001
class TestLoadSubject:
    def test_loads_bundled_subject(self):
        subject = load_subject(S001_DIR)

        assert subject.subject_id == "S001"
        assert len(subject.trials) == 5
        assert subject.mvc_per_muscle is not None
        assert subject.mvc_per_muscle.shape == (12,)

        first_trial = subject.trials[0]
        assert first_trial.emg_raw.ndim == 2
        assert first_trial.emg_raw.shape[1] == 12
        assert first_trial.cycle().shape[1] == 12
        assert np.all(subject.mvc_per_muscle >= 0.0)


def _sts_trial(total=(102, 250), target=(102, 238)):
    """Synthetic trial whose EMG is cropped to TotalFrame, as in Gait120.

    Each sample holds its own absolute mocap frame number, so a slice can
    be checked against the frames it should cover.
    """
    n = (total[1] - total[0] + 1) * 20
    frames = total[0] + np.arange(n) // 20
    emg = np.repeat(frames[:, None].astype(np.float64), 12, axis=1)
    return StsTrial("SX", 1, emg, total, target)


class TestCycleSamples:
    def test_offset_uses_total_frame_start(self):
        # S013 T1: TotalFrame (102, 250), TargetFrame (102, 238), 2980 samples.
        tr = _sts_trial()
        assert tr.emg_raw.shape[0] == 2980
        assert tr.cycle_samples == (0, (238 - 102 + 1) * 20)

    def test_cycle_covers_target_frames_exactly(self):
        tr = _sts_trial(total=(20, 300), target=(55, 210))
        cyc = tr.cycle()
        assert cyc.shape == ((210 - 55 + 1) * 20, 12)
        assert cyc[0, 0] == 55 and cyc[-1, 0] == 210

    def test_slice_envelope_matches_cycle(self):
        tr = _sts_trial(total=(20, 300), target=(55, 210))
        assert np.array_equal(tr.slice_envelope(tr.emg_raw * 2.0), tr.cycle() * 2.0)

    def test_total_frame_starting_at_one_is_unchanged(self):
        # S001-style trial: the old (s - 1) * 20 convention still holds.
        tr = _sts_trial(total=(1, 365), target=(40, 190))
        assert tr.cycle_samples == ((40 - 1) * 20, 190 * 20)

    def test_target_outside_total_frame_raises(self):
        for target in ((90, 200), (120, 260), (200, 150)):
            with pytest.raises(ValueError):
                _sts_trial(total=(102, 250), target=target).cycle_samples

    def test_emg_length_mismatch_raises(self):
        tr = _sts_trial()
        tr.emg_raw = tr.emg_raw[:-20]
        with pytest.raises(ValueError):
            tr.cycle()

    @needs_s001
    def test_bundled_s001_emg_is_cropped_to_total_frame(self):
        subject = load_subject(S001_DIR)
        for tr in subject.trials:
            f0, f1 = tr.total_frame
            assert tr.emg_raw.shape[0] == (f1 - f0 + 1) * 20
            assert f0 <= tr.target_frame[0] < tr.target_frame[1] <= f1
