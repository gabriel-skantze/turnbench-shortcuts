import random

import numpy as np
import pytest

from tbshortcuts.rules import eot_events, eot_events_from_probs, int_events
from tbshortcuts.sample import random_eot, random_int, random_vad, with_vap_eot, with_vap_int
from tbshortcuts.vad import FRAME_S, binarise

F = FRAME_S
N = 120


def seg(*ranges, n=N):
    """Boolean activity array with True on the half-open frame ranges [a, b)."""
    x = np.zeros(n, dtype=bool)
    for a, b in ranges:
        x[a:b] = True
    return x


def T(*frames):
    """Commit times for decisions made at the given frames."""
    return [pytest.approx((k + 1) * F) for k in frames]


def eot(timeout_s=None, other_s=None, fallback_s=None, resume_s=0.1, vap_eot=None):
    return {"eot": {"timeout_s": timeout_s, "other_s": other_s, "fallback_s": fallback_s,
                    "resume_s": resume_s, "vap_eot": vap_eot}}


def intr(min_dur_s=0.32, bridge_s=0.0, measure="voiced", floor_required=False, hold_s=1.0,
         refractory_s=0.0, repeat_s=None, vap_int=None):
    return {"int": {"min_dur_s": min_dur_s, "bridge_s": bridge_s, "measure": measure,
                    "floor_required": floor_required, "hold_s": hold_s,
                    "refractory_s": refractory_s, "repeat_s": repeat_s, "vap_int": vap_int}}


def vap_index(k):
    return int(np.floor((k + 1) * F * 50 + 1e-6)) - 1


# ---------------------------------------------------------------- EOT


def test_eot_timeout():
    act = {1: seg((0, 30)), 2: seg()}
    # t_off = 30 * F; 0.2 s -> 7 frames of elapsed time at the commit time -> decision at frame 36
    out = eot_events(act, eot(timeout_s=0.2))
    assert out[1] == T(36)
    assert out[2] == []


def test_eot_timeout_exact_multiple():
    act = {1: seg((0, 30)), 2: seg()}
    out = eot_events(act, eot(timeout_s=5 * F))
    assert out[1] == T(34)


def test_eot_accepts_full_setting_dict_and_block():
    act = {1: seg((0, 30)), 2: seg()}
    full = dict(eot(timeout_s=0.2), vad={"on": 0.5, "off": 0.3, "hangover_s": 0, "min_speech_s": 0})
    assert eot_events(act, full) == eot_events(act, eot(timeout_s=0.2)["eot"])


def test_eot_no_episode_without_prior_activity():
    act = {1: seg(), 2: seg()}
    assert eot_events(act, eot(timeout_s=0.1, fallback_s=0.5)) == {1: [], 2: []}


def test_eot_other_speaker_overlap_before_t_off():
    # X starts at frame 25, overlapping S (who stops at 30). other_s = 0.3 s -> 10 frames of X's run,
    # reached at frame 34 because X's run is counted from frame 25, not from t_off.
    act = {1: seg((0, 30)), 2: seg((25, N))}
    out = eot_events(act, eot(other_s=0.3))
    assert out[1] == T(34)
    assert out[2] == []


def test_eot_other_speaker_fires_on_first_inactive_frame_if_run_long_enough():
    act = {1: seg((0, 30)), 2: seg((10, N))}
    out = eot_events(act, eot(other_s=0.3))
    assert out[1] == T(30)


def test_eot_other_speaker_requires_x_active():
    act = {1: seg((0, 30)), 2: seg((5, 20))}  # X stopped before t_off
    assert eot_events(act, eot(other_s=0.1))[1] == []


def test_eot_fallback():
    act = {1: seg((0, 30)), 2: seg()}
    # timeout 0.2 s -> 7 frames (frame 36); fallback 0.5 s -> 16 frames (frame 45)
    out = eot_events(act, eot(timeout_s=0.2, fallback_s=0.5))
    assert out[1] == T(36, 45)


def test_eot_triggers_fire_once_and_same_frame_gives_two_predictions():
    act = {1: seg((0, 30)), 2: seg((10, N))}
    out = eot_events(act, eot(timeout_s=F, other_s=0.1))
    assert out[1] == T(30, 30)


def test_eot_resume_shorter_than_resume_s_keeps_episode():
    # S: 0-29 active, 30-39 off, 40-41 active (2 frames < resume 0.1 s = 4 frames), then off.
    act = {1: seg((0, 30), (40, 42)), 2: seg()}
    out = eot_events(act, eot(timeout_s=0.5, resume_s=0.1))
    assert out[1] == T(45)  # measured from the original t_off (frame 30); no second episode


def test_eot_resume_shorter_does_not_refire():
    act = {1: seg((0, 30), (40, 42)), 2: seg()}
    out = eot_events(act, eot(timeout_s=0.1, resume_s=0.1))
    assert out[1] == T(33)


def test_eot_resume_longer_than_resume_s_starts_new_episode():
    # S re-activates 40-49 (10 frames >= 4): episode ends at frame 43 before the timeout (frame 45);
    # a new episode starts at frame 50 and its timeout fires at frame 65.
    act = {1: seg((0, 30), (40, 50)), 2: seg()}
    out = eot_events(act, eot(timeout_s=0.5, resume_s=0.1))
    assert out[1] == T(65)


def test_eot_resume_is_per_continuous_run():
    # Two 3-frame re-activations (6 frames total) never reach 4 consecutive frames: same episode.
    act = {1: seg((0, 30), (35, 38), (40, 43)), 2: seg()}
    out = eot_events(act, eot(timeout_s=0.5, resume_s=0.1))
    assert out[1] == T(45)


def _vap(low_from=None, low_to=None, n=200, high=1.0, low=0.0):
    v = np.full(n, high)
    if low_from is not None:
        v[low_from:low_to] = low
    return v


def test_eot_vap_frame_alignment():
    assert [vap_index(k) for k in range(5)] == [0, 2, 3, 5, 7]
    act = {1: seg((0, 30)), 2: seg()}
    ve = {"theta": 0.8, "from_s": 0.1, "to_s": 0.5}
    # a single low VAP frame 56 is the latest available exactly at VAD frame 35
    assert vap_index(35) == 56
    out = eot_events(act, eot(vap_eot=ve), vap={1: _vap(56, 57), 2: _vap()})
    assert out[1] == T(35)
    # VAP frame 57 is never the latest available frame at any VAD frame -> never seen
    assert vap_index(36) == 58
    out = eot_events(act, eot(vap_eot=ve), vap={1: _vap(57, 58), 2: _vap()})
    assert out[1] == []
    # VAP frames 57+ low: first seen at VAD frame 36 (latest frame 58)
    out = eot_events(act, eot(vap_eot=ve), vap={1: _vap(57), 2: _vap()})
    assert out[1] == T(36)


def test_eot_vap_window_start():
    act = {1: seg((0, 30)), 2: seg()}
    ve = {"theta": 0.8, "from_s": 0.1, "to_s": 0.5}  # e in [4, 15] frames
    out = eot_events(act, eot(vap_eot=ve), vap={1: _vap(0), 2: _vap()})
    assert out[1] == T(33)  # e = 4 frames = 0.128 s >= 0.1


def test_eot_vap_window_end():
    act = {1: seg((0, 30)), 2: seg()}
    ve = {"theta": 0.8, "from_s": 0.1, "to_s": 0.5}
    assert vap_index(44) == 71 and vap_index(45) == 72
    # low from VAP frame 71: seen at frame 44 (e = 15 frames = 0.48 s <= 0.5)
    assert eot_events(act, eot(vap_eot=ve), vap={1: _vap(71), 2: _vap()})[1] == T(44)
    # low from VAP frame 72: first seen at frame 45 (e = 0.512 s > 0.5) -> no firing
    assert eot_events(act, eot(vap_eot=ve), vap={1: _vap(72), 2: _vap()})[1] == []


def test_eot_vap_threshold():
    act = {1: seg((0, 30)), 2: seg()}
    ve = {"theta": 0.8, "from_s": 0.0, "to_s": 1.0}
    assert eot_events(act, eot(vap_eot=ve), vap={1: _vap(0, low=0.25), 2: _vap()})[1] == []
    assert eot_events(act, eot(vap_eot=ve), vap={1: _vap(0, low=0.15), 2: _vap()})[1] == T(30)


def test_eot_vap_requires_vap():
    act = {1: seg((0, 30)), 2: seg()}
    with pytest.raises(ValueError):
        eot_events(act, eot(vap_eot={"theta": 0.5, "from_s": 0.0, "to_s": 1.0}))


# ---------------------------------------------------------------- INT


def test_int_bridging():
    # X: 40-44 active, gap 45-47 (3 frames = 0.096 s), 48-79 active. voiced, min_dur 0.3 s -> 10 frames.
    act = {1: seg(), 2: seg((40, 45), (48, 80))}
    # bridge 0.1 s: gap bridged, 5 + 5 voiced frames -> frame 52
    assert int_events(act, intr(min_dur_s=0.3, bridge_s=0.1))[2] == T(52)
    # bridge 0.05 s: gap ends the vocalisation; a new one starts at 48 -> 10 voiced frames at frame 57
    assert int_events(act, intr(min_dur_s=0.3, bridge_s=0.05))[2] == T(57)


def test_int_bridge_exact_gap_is_bridged():
    act = {1: seg(), 2: seg((40, 45), (48, 80))}
    assert int_events(act, intr(min_dur_s=0.3, bridge_s=3 * F))[2] == T(52)


def test_int_eligibility_hold():
    # S active 0-29; X starts at 40: S's last activity ended 10 frames = 0.32 s before X's start.
    act = {1: seg((0, 30)), 2: seg((40, 80))}
    assert int_events(act, intr(min_dur_s=0.1, floor_required=True, hold_s=0.3))[2] == []
    assert int_events(act, intr(min_dur_s=0.1, floor_required=True, hold_s=0.32))[2] == T(43)
    assert int_events(act, intr(min_dur_s=0.1, floor_required=False))[2] == T(43)


def test_int_eligibility_overlap_and_never_active():
    act = {1: seg((0, 50)), 2: seg((40, 80))}
    assert int_events(act, intr(min_dur_s=0.1, floor_required=True, hold_s=0.2))[2] == T(43)
    act = {1: seg(), 2: seg((40, 80))}
    assert int_events(act, intr(min_dur_s=0.1, floor_required=True, hold_s=3.0))[2] == []


def test_int_eligibility_is_fixed_at_start():
    # S starts talking after X's vocalisation started: still not eligible for that vocalisation.
    act = {1: seg((42, 80)), 2: seg((40, 80))}
    assert int_events(act, intr(min_dur_s=0.1, floor_required=True, hold_s=3.0))[2] == []


def test_int_both_listeners():
    act = {1: seg((0, 30)), 2: seg((40, 80))}
    out = int_events(act, intr(min_dur_s=0.1, floor_required=False))
    assert out[1] == T(3)
    assert out[2] == T(43)


def test_int_voiced_vs_span():
    # X: 40-44, gap 45-46, 47-79; bridged (0.1 s). min_dur 0.32 s -> 10 frames.
    act = {1: seg(), 2: seg((40, 45), (47, 80))}
    assert int_events(act, intr(min_dur_s=0.32, bridge_s=0.1, measure="span"))[2] == T(49)
    assert int_events(act, intr(min_dur_s=0.32, bridge_s=0.1, measure="voiced"))[2] == T(51)


def test_int_span_can_fire_in_bridged_gap():
    act = {1: seg(), 2: seg((40, 48), (51, 80))}  # gap 48-50 bridged with 0.1 s
    assert int_events(act, intr(min_dur_s=0.32, bridge_s=0.1, measure="span"))[2] == T(49)
    assert int_events(act, intr(min_dur_s=0.32, bridge_s=0.1, measure="voiced"))[2] == T(52)


def test_int_fires_once_per_vocalisation():
    act = {1: seg(), 2: seg((10, 100))}
    assert int_events(act, intr(min_dur_s=0.32))[2] == T(19)


def test_int_repeat():
    act = {1: seg(), 2: seg((40, 110))}
    # min_dur 0.32 s -> 10 frames (frame 49); + repeat 0.32 s -> 20 frames (frame 59); no third firing
    assert int_events(act, intr(min_dur_s=0.32, repeat_s=0.32))[2] == T(49, 59)


def test_int_refractory_across_vocalisations():
    act = {1: seg(), 2: seg((40, 50), (52, 80))}  # bridge 0: two vocalisations
    # min_dur 2 frames: first at frame 41; second vocalisation's condition holds from frame 53
    assert int_events(act, intr(min_dur_s=2 * F))[2] == T(41, 53)
    # refractory 0.5 s -> 16 frames: blocked until frame 57, retried and fires there
    assert int_events(act, intr(min_dur_s=2 * F, refractory_s=0.5))[2] == T(41, 57)


def test_int_refractory_block_lost_when_vocalisation_ends():
    act = {1: seg(), 2: seg((40, 50), (52, 55))}
    assert int_events(act, intr(min_dur_s=2 * F, refractory_s=0.5))[2] == T(41)


def test_int_refractory_delays_repeat():
    act = {1: seg(), 2: seg((40, 110))}
    # repeat condition at frame 59, but refractory 1.0 s -> 32 frames after frame 49 -> frame 81
    assert int_events(act, intr(min_dur_s=0.32, repeat_s=0.32, refractory_s=1.0))[2] == T(49, 81)


def test_int_vap_only():
    vi = {"theta": 0.7, "from_s": 0.0, "to_s": 0.5, "rules": False}
    act = {1: seg(), 2: seg((40, 110))}
    assert vap_index(49) == 79 and vap_index(50) == 80
    v = np.zeros(200)
    v[80:] = 0.9
    out = int_events(act, intr(min_dur_s=0.1, vap_int=vi), vap={1: np.zeros(200), 2: v})
    assert out[2] == T(50)  # elapsed 11 frames <= 0.5 s; duration rule disabled
    assert out[1] == []


def test_int_vap_with_rules():
    vi = {"theta": 0.7, "from_s": 0.0, "to_s": 0.5, "rules": True}
    act = {1: seg(), 2: seg((40, 110))}
    v = np.zeros(200)
    v[80:] = 0.9
    out = int_events(act, intr(min_dur_s=0.1, vap_int=vi), vap={1: np.zeros(200), 2: v})
    assert out[2] == T(43, 50)


def test_int_vap_window():
    vi = {"theta": 0.7, "from_s": 0.2, "to_s": 0.5, "rules": False}  # elapsed in [7, 15] frames
    act = {1: seg(), 2: seg((40, 110))}
    v = np.full(200, 0.9)
    assert int_events(act, intr(vap_int=vi), vap={1: v, 2: v})[2] == T(46)
    v = np.zeros(200)
    v[vap_index(55):] = 0.9  # first seen at elapsed 16 frames > 0.5 s
    assert int_events(act, intr(vap_int=vi), vap={1: v, 2: v})[2] == []


def test_int_vap_respects_eligibility():
    vi = {"theta": 0.7, "from_s": 0.0, "to_s": 0.5, "rules": False}
    act = {1: seg(), 2: seg((40, 110))}
    v = np.full(200, 0.9)
    assert int_events(act, intr(floor_required=True, vap_int=vi), vap={1: v, 2: v})[2] == []


def test_int_vap_requires_vap():
    act = {1: seg(), 2: seg((40, 110))}
    with pytest.raises(ValueError):
        int_events(act, intr(vap_int={"theta": 0.5, "from_s": 0.0, "to_s": 1.0, "rules": False}))


# ---------------------------------------------------------------- causality


def random_activity(rng, n, p_switch=0.08):
    x = np.zeros(n, dtype=bool)
    state = bool(rng.random() < 0.5)
    for k in range(n):
        if rng.random() < p_switch:
            state = not state
        x[k] = state
    return x


def _truncate(act, vap, k):
    a = {s: act[s][: k + 1] for s in (1, 2)}
    v = None if vap is None else {s: vap[s][: max(vap_index(k) + 1, 0)] for s in (1, 2)}
    return a, v


def _committed(events, k):
    lim = (k + 1) * F + 1e-9
    return {s: [t for t in events[s] if t <= lim] for s in (1, 2)}


@pytest.mark.parametrize("seed", range(12))
def test_causality(seed):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    n = 600
    act = {1: random_activity(rng, n), 2: random_activity(rng, n)}
    vap = {1: rng.random(1000), 2: rng.random(1000)}
    se = random_eot(r)
    se["eot"]["vad_other"] = None  # eot_events on act requires no listener VAD (Addendum 1)
    si = random_int(r)
    if seed % 2:
        se = with_vap_eot(se, r)
        si = with_vap_int(si, r)
    full_e = eot_events(act, se, vap)
    full_i = int_events(act, si, vap)
    assert sum(len(v) for v in full_e.values()) > 0
    for k in (0, 1, 37, 150, 299, 451, n - 1):
        a, v = _truncate(act, vap, k)
        assert eot_events(a, se, v) == _committed(full_e, k)
        assert int_events(a, si, v) == _committed(full_i, k)


# ---------------------------------------------------------------- Addendum 1: overlap trigger, vad_other


def eot_ov(overlap_s=0.32, recent_s=None, **kw):
    d = eot(**kw)
    d["eot"]["overlap_s"] = overlap_s
    if recent_s is not None:
        d["eot"]["recent_s"] = recent_s
    return d


def test_overlap_fires_when_s_never_inactive():
    act = {1: seg((0, N)), 2: seg((40, N))}
    # X's run reaches 0.32 s = 10 frames at frame 49; S is active throughout, so no episode ever opens
    out = eot_events(act, eot_ov(overlap_s=0.32, timeout_s=0.2, other_s=0.1, fallback_s=1.0))
    assert out[1] == T(49)
    assert out[2] == []  # for speaker 2, speaker 1's run started before 2 was ever active


def test_overlap_absent_or_none_is_off():
    act = {1: seg((0, N)), 2: seg((40, N))}
    assert eot_events(act, eot(timeout_s=0.2)) == {1: [], 2: []}
    assert eot_events(act, eot_ov(overlap_s=None, timeout_s=0.2)) == {1: [], 2: []}


def test_overlap_recent_s():
    # S active 0-29, X starts at 60: the end of S's last active frame is 30 frames (0.96 s) before.
    act = {1: seg((0, 30)), 2: seg((60, N))}
    assert eot_events(act, eot_ov(recent_s=0.9))[1] == []
    assert eot_events(act, eot_ov(recent_s=30 * F))[1] == T(69)
    assert eot_events(act, eot_ov(recent_s=1.0))[1] == T(69)
    assert eot_events(act, eot_ov())[1] == T(69)  # recent_s defaults to 2.0
    act = {1: seg((0, 30), n=200), 2: seg((100, 200), n=200)}  # 70 frames = 2.24 s > 2.0
    assert eot_events(act, eot_ov())[1] == []


def test_overlap_s_active_during_run():
    # S active long ago, then briefly during X's run before it reaches overlap_s: fires
    act = {1: seg((0, 10), (45, 47)), 2: seg((40, N))}  # frames 0-9 are 30 frames (> 0.5 s) before 40
    assert eot_events(act, eot_ov(recent_s=0.5))[1] == T(49)
    # S active only after the run reached overlap_s: checked once at frame 49, does not fire later
    act = {1: seg((0, 10), (55, 57)), 2: seg((40, N))}
    assert eot_events(act, eot_ov(recent_s=0.5))[1] == []


def test_overlap_once_per_x_run():
    assert eot_events({1: seg((0, N)), 2: seg((40, N))}, eot_ov())[1] == T(49)
    act = {1: seg((0, N)), 2: seg((40, 60), (70, 100))}
    assert eot_events(act, eot_ov())[1] == T(49, 79)


def test_overlap_does_not_interact_with_episode_triggers():
    act = {1: seg((0, 30)), 2: seg((20, N))}
    # overlap: X's run reaches 10 frames at frame 29 (S still active); other_s: episode opens at 30
    assert eot_events(act, eot_ov(other_s=0.32))[1] == T(29, 30)
    assert eot_events(act, eot_ov(timeout_s=0.2))[1] == T(29, 36)
    assert eot_events(act, eot(other_s=0.32, timeout_s=0.2))[1] == T(30, 36)
    assert eot_events(act, eot_ov(other_s=0.32, timeout_s=0.2))[1] == T(29, 30, 36)


@pytest.mark.parametrize("seed", range(8))
def test_overlap_is_additive(seed):
    rng = np.random.default_rng(100 + seed)
    act = {1: random_activity(rng, 800), 2: random_activity(rng, 800)}
    base = eot(timeout_s=0.3, other_s=0.2, fallback_s=1.0, resume_s=0.1)
    only_ov = eot_ov(overlap_s=0.2, recent_s=1.0, resume_s=0.1)
    both = eot_ov(overlap_s=0.2, recent_s=1.0, timeout_s=0.3, other_s=0.2, fallback_s=1.0, resume_s=0.1)
    a, b, c = eot_events(act, base), eot_events(act, only_ov), eot_events(act, both)
    assert sum(len(v) for v in b.values()) > 0
    for s in (1, 2):
        assert sorted(c[s]) == sorted(a[s] + b[s])


VAD = {"on": 0.5, "off": 0.3, "hangover_s": 0.0, "min_speech_s": 0.0}


def test_vad_other_changes_only_listener_activity():
    p1 = np.zeros(N)
    p1[0:30] = 0.9
    p2 = np.zeros(N)
    p2[20:60] = 0.7  # active under VAD (on 0.5), never under a stricter listener VAD (on 0.8)
    p = {1: p1, 2: p2}
    setting = {"vad": dict(VAD), **eot(timeout_s=0.2, other_s=0.32)}
    out = eot_events_from_probs(p, setting)
    assert out == {1: T(30, 36), 2: T(66)}
    act = {s: binarise(p[s], **VAD) for s in (1, 2)}
    assert out == eot_events(act, setting)
    setting["eot"]["vad_other"] = {"on": 0.8, "off": 0.6, "hangover_s": 0.0, "min_speech_s": 0.0}
    # other_s for speaker 1 no longer sees speaker 2; speaker 2's own episodes (main VAD) are unchanged
    assert eot_events_from_probs(p, setting) == {1: T(36), 2: T(66)}


def test_vad_other_used_by_overlap():
    p1 = np.full(N, 0.9)
    p2 = np.zeros(N)
    p2[40:] = 0.7
    p = {1: p1, 2: p2}
    setting = {"vad": dict(VAD), **eot_ov()}
    assert eot_events_from_probs(p, setting)[1] == T(49)
    setting["eot"]["vad_other"] = {"on": 0.8, "off": 0.6, "hangover_s": 0.0, "min_speech_s": 0.0}
    assert eot_events_from_probs(p, setting)[1] == []
    # listener VAD with 0.1 s onset: X counted from frame 43, run reaches 10 frames at 52
    setting["eot"]["vad_other"] = {"on": 0.6, "off": 0.3, "hangover_s": 0.0, "min_speech_s": 0.1}
    assert eot_events_from_probs(p, setting)[1] == T(52)


def test_eot_events_rejects_vad_other():
    act = {1: seg((0, 30)), 2: seg()}
    setting = eot(timeout_s=0.2)
    setting["eot"]["vad_other"] = dict(VAD)
    with pytest.raises(ValueError):
        eot_events(act, setting)
    setting["eot"]["vad_other"] = None
    assert eot_events(act, setting)[1] == T(36)


@pytest.mark.parametrize("seed", range(12))
def test_causality_from_probs(seed):
    rng = np.random.default_rng(1000 + seed)
    r = random.Random(seed)
    n = 600
    p = {s: np.clip(random_activity(rng, n) * 0.6 + rng.random(n) * 0.5, 0, 1) for s in (1, 2)}
    vap = {1: rng.random(1000), 2: rng.random(1000)}
    se = random_eot(r)
    se["eot"]["overlap_s"] = se["eot"]["overlap_s"] or 0.3
    if se["eot"]["vad_other"] is None:
        se["eot"]["vad_other"] = random_vad(r)
    if seed % 2:
        se = with_vap_eot(se, r)
    full = eot_events_from_probs(p, se, vap)
    assert sum(len(v) for v in full.values()) > 0
    for k in (0, 1, 37, 150, 299, 451, n - 1):
        pt = {s: p[s][: k + 1] for s in (1, 2)}
        _, v = _truncate({1: p[1], 2: p[2]}, vap, k)
        assert eot_events_from_probs(pt, se, v) == _committed(full, k)


# ---------------------------------------------------------------- Addendum 2: other_rearm


def eot_re(other_rearm=True, **kw):
    d = eot(**kw)
    d["eot"]["other_rearm"] = other_rearm
    return d


def test_rearm_fires_again_on_second_x_run_in_same_episode():
    # S stops at 30 and only blips at 50-51 (< resume_s), so one episode stays open.
    # X runs 35-44 and 60-79; other_s = 0.16 s -> 5 frames: frames 39 and 64.
    act = {1: seg((0, 30), (50, 52)), 2: seg((35, 45), (60, 80))}
    assert eot_events(act, eot_re(other_s=0.16))[1] == T(39, 64)
    assert eot_events(act, eot_re(other_rearm=False, other_s=0.16))[1] == T(39)
    assert eot_events(act, eot(other_s=0.16))[1] == T(39)


def test_rearm_needs_s_inactive_and_open_episode():
    # second X run starts while S re-activates for 6 frames (< resume_s = 7 frames, episode stays open):
    # its run reaches 5 frames at 64 but S is active; it fires once S is inactive again (frame 66)
    act = {1: seg((0, 30), (60, 66)), 2: seg((35, 45), (60, 80))}
    assert eot_events(act, eot_re(other_s=0.16, resume_s=0.2))[1] == T(39, 66)
    # no episode open (S never stopped): never fires
    act = {1: seg((0, N)), 2: seg((35, 45), (60, 80))}
    assert eot_events(act, eot_re(other_s=0.16))[1] == []


def test_rearm_once_per_x_run():
    act = {1: seg((0, 30)), 2: seg((35, N))}
    assert eot_events(act, eot_re(other_s=0.16))[1] == T(39)
    # S resumes for 10 frames (>= resume_s, new episode at 60) while X keeps talking: without re-arm the new
    # episode re-arms other_s; with re-arm the same X run cannot fire twice
    act = {1: seg((0, 30), (50, 60)), 2: seg((35, N))}
    assert eot_events(act, eot(other_s=0.16))[1] == T(39, 60)
    assert eot_events(act, eot_re(other_s=0.16))[1] == T(39)


@pytest.mark.parametrize("seed", range(6))
def test_rearm_false_is_identical_to_absent(seed):
    rng = np.random.default_rng(200 + seed)
    act = {1: random_activity(rng, 800), 2: random_activity(rng, 800)}
    kw = dict(timeout_s=0.3, other_s=0.2, fallback_s=1.0, resume_s=0.1)
    assert eot_events(act, eot_re(other_rearm=False, **kw)) == eot_events(act, eot(**kw))


@pytest.mark.parametrize("seed", range(12))
def test_causality_rearm(seed):
    rng = np.random.default_rng(2000 + seed)
    r = random.Random(seed)
    n = 600
    act = {1: random_activity(rng, n), 2: random_activity(rng, n)}
    p = {s: np.clip(act[s] * 0.6 + rng.random(n) * 0.5, 0, 1) for s in (1, 2)}
    vap = {1: rng.random(1000), 2: rng.random(1000)}
    se = random_eot(r)
    se["eot"]["other_rearm"] = True
    if se["eot"]["other_s"] is None:
        se["eot"]["other_s"] = 0.2
    if seed % 2:
        se = with_vap_eot(se, r)
    plain = dict(se, eot=dict(se["eot"], vad_other=None))
    full_a = eot_events(act, plain, vap)
    full_p = eot_events_from_probs(p, se, vap)
    assert sum(len(v) for v in full_a.values()) > 0
    for k in (0, 1, 37, 150, 299, 451, n - 1):
        a, v = _truncate(act, vap, k)
        pt = {s: p[s][: k + 1] for s in (1, 2)}
        assert eot_events(a, plain, v) == _committed(full_a, k)
        assert eot_events_from_probs(pt, se, v) == _committed(full_p, k)


# ---------------------------------------------------------------- Addendum 3: floor hold for the timeout


def eot_fh(pre_s=0.0, hold_timeout_s=None, **kw):
    d = eot(**kw)
    d["eot"]["floor_hold"] = {"pre_s": pre_s, "hold_timeout_s": hold_timeout_s}
    return d


def test_floor_hold_held_while_x_silent_released_when_x_active():
    # S stops at 30; timeout 0.2 s would fire at frame 36. X is silent until frame 50.
    act = {1: seg((0, 30)), 2: seg((50, 55), (70, 75))}
    assert eot_events(act, eot(timeout_s=0.2))[1] == T(36)
    out = eot_events(act, eot_fh(timeout_s=0.2))
    assert out[1] == T(50)  # released on X's first active frame; still once per episode
    # speaker 2's episodes open at 55 and 75; speaker 1 is silent since frame 29 (before k_off): both held
    assert eot_events(act, eot(timeout_s=0.2))[2] == T(61, 81)
    assert out[2] == []


def test_floor_hold_x_active_before_timeout_does_not_delay():
    # X active at frame 33 (after t_off, before the timeout is due): no hold at frame 36
    act = {1: seg((0, 30)), 2: seg((33, 34))}
    assert eot_events(act, eot_fh(timeout_s=0.2))[1] == T(36)


def test_floor_hold_released_at_hold_timeout():
    act = {1: seg((0, 30)), 2: seg()}
    # hold_timeout 0.5 s -> 16 frames: e = 16 at frame 45
    assert eot_events(act, eot_fh(timeout_s=0.2, hold_timeout_s=0.5))[1] == T(45)
    assert eot_events(act, eot_fh(timeout_s=0.2, hold_timeout_s=16 * F))[1] == T(45)
    # X becomes active before the hold expires: released there instead
    act2 = {1: seg((0, 30)), 2: seg((40, 41))}
    assert eot_events(act2, eot_fh(timeout_s=0.2, hold_timeout_s=0.5))[1] == T(40)
    # hold_timeout shorter than the timeout: no effect
    assert eot_events(act, eot_fh(timeout_s=0.2, hold_timeout_s=0.1))[1] == T(36)


def test_floor_hold_never_fires_without_hold_timeout():
    act = {1: seg((0, 30), n=400), 2: seg(n=400)}
    assert eot_events(act, eot_fh(timeout_s=0.2))[1] == []
    assert eot_events(act, eot_fh(timeout_s=0.2, hold_timeout_s=None, pre_s=3.0))[1] == []


def test_floor_hold_x_activity_within_pre_s():
    # X active 20-24, S stops at 30 (k_off = 30); X's last active frame 24 is 6 frames before k_off
    act = {1: seg((0, 30)), 2: seg((20, 25))}
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=6 * F))[1] == T(36)  # 24 in [24, k]: not held
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=0.2))[1] == T(36)  # floor(6.25) = 6
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=0.19))[1] == []  # floor(5.94) = 5: held
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=0.0))[1] == []
    # pre_s reaching before frame 0 is fine (frames before 0 are inactive)
    act = {1: seg((0, 5)), 2: seg()}
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=3.0))[1] == []
    act = {1: seg((0, 5)), 2: seg((0, 1))}
    assert eot_events(act, eot_fh(timeout_s=0.2, pre_s=3.0))[1] == T(11)


def test_floor_hold_needs_open_episode():
    # S resumes at 40 for 10 frames: the episode closes at frame 43, before X's activity at 45-47,
    # so the first episode's held timeout never fires. Second episode: k_off = 50.
    act = {1: seg((0, 30), (40, 50)), 2: seg((45, 48))}
    assert eot_events(act, eot(timeout_s=0.2, resume_s=0.1))[1] == T(36, 56)
    assert eot_events(act, eot_fh(timeout_s=0.2, resume_s=0.1))[1] == []
    # with pre_s = 0.1 s (3 frames) X's frame 47 lies in [47, k]: the second episode's timeout is not held
    assert eot_events(act, eot_fh(timeout_s=0.2, resume_s=0.1, pre_s=0.1))[1] == T(56)


def test_floor_hold_uses_vad_other():
    p1 = np.zeros(N)
    p1[0:30] = 0.9
    p2 = np.zeros(N)
    p2[50:60] = 0.7  # X active 50-59 under VAD (on 0.5), never under a stricter listener VAD (on 0.8)
    p = {1: p1, 2: p2}
    setting = {"vad": dict(VAD), **eot_fh(timeout_s=0.2)}
    assert eot_events_from_probs(p, setting)[1] == T(50)
    act = {s: binarise(p[s], **VAD) for s in (1, 2)}
    assert eot_events_from_probs(p, setting) == eot_events(act, setting)
    setting["eot"]["vad_other"] = {"on": 0.8, "off": 0.6, "hangover_s": 0.0, "min_speech_s": 0.0}
    assert eot_events_from_probs(p, setting)[1] == []
    # conversely, sound from X that only the (more sensitive) listener VAD detects releases the hold
    p2 = np.zeros(N)
    p2[50:60] = 0.4
    p = {1: p1, 2: p2}
    setting["eot"]["vad_other"] = None
    assert eot_events_from_probs(p, setting) == {1: [], 2: []}
    setting["eot"]["vad_other"] = {"on": 0.35, "off": 0.2, "hangover_s": 0.0, "min_speech_s": 0.0}
    assert eot_events_from_probs(p, setting) == {1: T(50), 2: []}
    # listener VAD with 0.1 s onset: X counted from frame 53
    setting["eot"]["vad_other"] = {"on": 0.35, "off": 0.2, "hangover_s": 0.0, "min_speech_s": 0.1}
    assert eot_events_from_probs(p, setting) == {1: T(53), 2: []}


def _other_triggers(**kw):
    """Setting with every EOT trigger except the timeout."""
    d = eot_ov(overlap_s=0.25, recent_s=1.0, other_s=0.2, fallback_s=1.0, resume_s=0.1,
               vap_eot={"theta": 0.7, "from_s": 0.0, "to_s": 1.0})
    d["eot"]["other_rearm"] = kw.pop("other_rearm", False)
    d["eot"].update(kw)
    return d


@pytest.mark.parametrize("seed", range(8))
def test_floor_hold_no_effect_on_other_triggers(seed):
    rng = np.random.default_rng(300 + seed)
    act = {1: random_activity(rng, 800), 2: random_activity(rng, 800)}
    vap = {1: rng.random(1400), 2: rng.random(1400)}
    fh = {"pre_s": 0.3, "hold_timeout_s": 1.0 if seed % 2 else None}
    rearm = seed % 3 == 0
    no_t = _other_triggers(other_rearm=rearm)
    no_t_fh = _other_triggers(other_rearm=rearm, floor_hold=fh)
    # without a timeout the floor hold changes nothing
    assert eot_events(act, no_t_fh, vap) == eot_events(act, no_t, vap)
    # with a timeout, the result is the held timeout alone plus all the other triggers
    full_fh = _other_triggers(other_rearm=rearm, floor_hold=fh, timeout_s=0.3)
    only_t = eot_fh(timeout_s=0.3, resume_s=0.1, **fh)
    a, b, c = eot_events(act, no_t, vap), eot_events(act, only_t), eot_events(act, full_fh, vap)
    assert sum(len(v) for v in b.values()) > 0
    for s in (1, 2):
        assert sorted(c[s]) == sorted(a[s] + b[s])
    # and the hold really changes the timeout on this input
    assert b != eot_events(act, eot(timeout_s=0.3, resume_s=0.1))


@pytest.mark.parametrize("seed", range(10))
def test_floor_hold_absent_none_identical(seed):
    rng = np.random.default_rng(400 + seed)
    r = random.Random(400 + seed)
    n = 800
    act = {1: random_activity(rng, n), 2: random_activity(rng, n)}
    p = {s: np.clip(act[s] * 0.6 + rng.random(n) * 0.5, 0, 1) for s in (1, 2)}
    vap = {1: rng.random(1400), 2: rng.random(1400)}
    se = with_vap_eot(random_eot(r), r)
    se["eot"]["timeout_s"] = se["eot"]["timeout_s"] or 0.3
    absent = dict(se, eot={k: v for k, v in se["eot"].items() if k != "floor_hold"})
    none = dict(se, eot=dict(se["eot"], floor_hold=None))
    expired = dict(se, eot=dict(se["eot"], floor_hold={"pre_s": 1.0, "hold_timeout_s": 0.0}))
    ref = eot_events_from_probs(p, absent, vap)
    assert sum(len(v) for v in ref.values()) > 0
    assert eot_events_from_probs(p, none, vap) == ref
    assert eot_events_from_probs(p, expired, vap) == ref  # a hold that expires at once is no hold
    plain = {"vad": se["vad"], "eot": dict(absent["eot"], vad_other=None)}
    ref_a = eot_events(act, plain, vap)
    assert eot_events(act, dict(plain, eot=dict(plain["eot"], floor_hold=None)), vap) == ref_a
    # the timeout trigger itself is identical with the key absent and with it None
    assert eot_events(act, eot(timeout_s=0.3)) == eot_events(act, dict(eot(timeout_s=0.3)["eot"], floor_hold=None))


@pytest.mark.parametrize("seed", range(12))
def test_causality_floor_hold(seed):
    rng = np.random.default_rng(3000 + seed)
    r = random.Random(seed)
    n = 600
    act = {1: random_activity(rng, n), 2: random_activity(rng, n)}
    p = {s: np.clip(act[s] * 0.6 + rng.random(n) * 0.5, 0, 1) for s in (1, 2)}
    vap = {1: rng.random(1000), 2: rng.random(1000)}
    se = random_eot(r)
    se["eot"]["timeout_s"] = se["eot"]["timeout_s"] or 0.2
    se["eot"]["floor_hold"] = {"pre_s": round(r.uniform(0, 1.0), 3),
                               "hold_timeout_s": None if seed % 3 == 0 else 1.0}
    if seed % 2:
        se = with_vap_eot(se, r)
    plain = dict(se, eot=dict(se["eot"], vad_other=None))
    full_a = eot_events(act, plain, vap)
    full_p = eot_events_from_probs(p, se, vap)
    assert sum(len(v) for v in full_a.values()) > 0
    for k in (0, 1, 37, 150, 299, 451, n - 1):
        a, v = _truncate(act, vap, k)
        pt = {s: p[s][: k + 1] for s in (1, 2)}
        assert eot_events(a, plain, v) == _committed(full_a, k)
        assert eot_events_from_probs(pt, se, v) == _committed(full_p, k)
