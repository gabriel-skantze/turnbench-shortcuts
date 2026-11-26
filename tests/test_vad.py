import numpy as np
import pytest

from tbshortcuts import vad
from tbshortcuts.vad import FRAME_S, binarise


def probs(*segments):
    """Concatenate (value, n_frames) segments into a probability array."""
    return np.concatenate([np.full(n, v, dtype=float) for v, n in segments])


def first_true(x):
    idx = np.flatnonzero(x)
    return int(idx[0]) if len(idx) else None


def test_frame_length():
    assert FRAME_S == pytest.approx(512 / 16000)


def test_returns_bool_and_same_length():
    p = probs((0.0, 5), (0.9, 10), (0.0, 10))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.0)
    assert b.dtype == bool
    assert len(b) == len(p)


def test_onset_single_frame_minimum():
    p = probs((0.0, 5), (0.9, 10), (0.0, 10))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.0)
    assert first_true(b) == 5  # min_speech_s = 0 still needs one frame


def test_onset_delay_no_backdating():
    p = probs((0.0, 5), (0.9, 10), (0.0, 10))
    # 0.1 s -> ceil(3.125) = 4 frames: active from the 4th high frame (frame 8), frames 5..7 stay inactive
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.1)
    assert first_true(b) == 8
    assert not b[:8].any()


def test_onset_exact_multiple_of_frame():
    p = probs((0.0, 5), (0.9, 10), (0.0, 10))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=3 * FRAME_S)
    assert first_true(b) == 7  # exactly 3 frames is enough ("at least")


def test_onset_run_must_be_consecutive():
    p = probs((0.0, 5), (0.9, 3), (0.4, 1), (0.9, 3), (0.0, 10))
    # needs 4 consecutive frames >= on; the dip to 0.4 (< on) resets the run
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.1)
    assert not b.any()


def test_hangover():
    p = probs((0.9, 20), (0.0, 20))
    # hangover 0.1 s: inactive once more than 0.1 s of low frames -> 4 frames (0.128 s), at frame 23
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.1, min_speech_s=0.0)
    assert b[:23].all()
    assert not b[23:].any()


def test_hangover_zero():
    p = probs((0.9, 20), (0.0, 20))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.0)
    assert b[:20].all()
    assert not b[20:].any()


def test_hangover_exact_multiple_needs_more_than():
    p = probs((0.9, 20), (0.0, 20))
    b = binarise(p, on=0.5, off=0.3, hangover_s=3 * FRAME_S, min_speech_s=0.0)
    assert b[:23].all()  # 3 low frames total exactly hangover_s: still active
    assert not b[23:].any()


def test_hangover_reset_by_high_frame():
    p = probs((0.9, 20), (0.0, 3), (0.9, 1), (0.0, 3), (0.0, 10))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.1, min_speech_s=0.0)
    assert b[:27].all()  # each low run is only 3 frames before frame 27
    assert first_true(~b) == 27  # 4th consecutive low frame after the reset


def test_hysteresis_between_thresholds():
    p = probs((0.0, 3), (0.4, 5), (0.9, 2), (0.4, 10), (0.1, 5))
    b = binarise(p, on=0.5, off=0.3, hangover_s=0.0, min_speech_s=0.0)
    assert not b[:8].any()  # 0.4 < on: never activates
    assert b[8:20].all()  # 0.4 >= off: stays active
    assert not b[20:].any()


def test_off_greater_than_on_rejected():
    with pytest.raises(ValueError):
        binarise(np.zeros(5), on=0.3, off=0.5, hangover_s=0.0, min_speech_s=0.0)


def test_binarise_causal():
    rng = np.random.default_rng(0)
    p = rng.random(400)
    full = binarise(p, on=0.6, off=0.4, hangover_s=0.2, min_speech_s=0.1)
    for k in (0, 17, 100, 250, 399):
        part = binarise(p[: k + 1], on=0.6, off=0.4, hangover_s=0.2, min_speech_s=0.1)
        assert np.array_equal(part, full[: k + 1])


def test_vad_module_does_not_import_torch_at_top_level():
    assert "torch" not in vad.__dict__
    assert "silero_vad" not in vad.__dict__
