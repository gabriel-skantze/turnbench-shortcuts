import random

import pytest

from tbshortcuts.sample import random_eot, random_int, random_vad, with_vap_eot, with_vap_int

SEEDS = range(2000)


def is_rounded(x):
    return round(x, 3) == x


def test_random_vad_ranges():
    for seed in SEEDS:
        v = random_vad(random.Random(seed))
        assert set(v) == {"on", "off", "hangover_s", "min_speech_s"}
        assert 0.3 <= v["on"] <= 0.8
        assert 0.05 <= v["off"] <= v["on"]
        assert v["off"] >= round(v["on"] - 0.3, 3) - 1e-9
        assert 0.0 <= v["hangover_s"] <= 0.4
        assert 0.03 <= v["min_speech_s"] <= 0.25
        assert all(is_rounded(x) for x in v.values())


def test_random_eot():
    n_timeout_none = n_other_none = n_fallback = 0
    for seed in SEEDS:
        d = random_eot(random.Random(seed))
        assert set(d) == {"vad", "eot"}
        e = d["eot"]
        assert set(e) == {"timeout_s", "other_s", "fallback_s", "resume_s", "vap_eot",
                          "overlap_s", "recent_s", "vad_other", "other_rearm", "floor_hold"}
        assert e["timeout_s"] is not None or e["other_s"] is not None
        if e["timeout_s"] is None:
            n_timeout_none += 1
        else:
            assert 0.1 <= e["timeout_s"] <= 1.5 and is_rounded(e["timeout_s"])
        if e["other_s"] is None:
            n_other_none += 1
        else:
            assert 0.05 <= e["other_s"] <= 1.2 and is_rounded(e["other_s"])
        if e["fallback_s"] is not None:
            n_fallback += 1
            lo = max(e["timeout_s"] if e["timeout_s"] is not None else 0.0, 0.4) + 0.2
            assert lo - 0.0005 <= e["fallback_s"] <= 3.0 and is_rounded(e["fallback_s"])
            if e["timeout_s"] is not None:
                assert e["fallback_s"] > e["timeout_s"]
        assert 0.05 <= e["resume_s"] <= 0.6 and is_rounded(e["resume_s"])
        assert e["vap_eot"] is None
    n = len(SEEDS)
    assert 0.10 < n_timeout_none / n < 0.20
    assert 0.08 < n_other_none / n < 0.18  # 0.15 * 0.85
    assert 0.55 < n_fallback / n < 0.65


def test_random_int():
    counts = {"voiced": 0, "floor": 0, "repeat": 0}
    for seed in SEEDS:
        d = random_int(random.Random(seed))
        assert set(d) == {"vad", "int"}
        i = d["int"]
        assert set(i) == {"min_dur_s", "bridge_s", "measure", "floor_required", "hold_s",
                          "refractory_s", "repeat_s", "vap_int"}
        assert 0.1 <= i["min_dur_s"] <= 2.0
        assert 0.0 <= i["bridge_s"] <= 0.5
        assert i["measure"] in ("voiced", "span")
        assert isinstance(i["floor_required"], bool)
        assert 0.2 <= i["hold_s"] <= 3.0
        assert 0.0 <= i["refractory_s"] <= 1.0
        assert i["repeat_s"] is None or 0.2 <= i["repeat_s"] <= 1.5
        assert i["vap_int"] is None
        for key in ("min_dur_s", "bridge_s", "hold_s", "refractory_s"):
            assert is_rounded(i[key])
        counts["voiced"] += i["measure"] == "voiced"
        counts["floor"] += i["floor_required"]
        counts["repeat"] += i["repeat_s"] is not None
    n = len(SEEDS)
    assert 0.45 < counts["voiced"] / n < 0.55
    assert 0.65 < counts["floor"] / n < 0.75
    assert 0.25 < counts["repeat"] / n < 0.35


def test_with_vap_eot():
    for seed in range(300):
        r = random.Random(seed)
        d = random_eot(r)
        v = with_vap_eot(d, r)
        assert d["eot"]["vap_eot"] is None  # input not modified
        assert v["vad"] == d["vad"]
        ve = v["eot"]["vap_eot"]
        assert set(ve) == {"theta", "from_s", "to_s"}
        assert 0.5 <= ve["theta"] <= 0.98 and is_rounded(ve["theta"])
        assert ve["from_s"] in (0, 0.1)
        assert ve["to_s"] in (0.5, 1.0, 1.5)


def test_with_vap_int():
    rules = 0
    for seed in range(300):
        r = random.Random(seed)
        d = random_int(r)
        v = with_vap_int(d, r)
        assert d["int"]["vap_int"] is None
        vi = v["int"]["vap_int"]
        assert set(vi) == {"theta", "from_s", "to_s", "rules"}
        assert 0.5 <= vi["theta"] <= 0.98
        assert vi["from_s"] in (0, 0.1)
        assert vi["to_s"] in (0.5, 1.0, 1.5)
        assert isinstance(vi["rules"], bool)
        rules += vi["rules"]
    assert 0 < rules < 300


@pytest.mark.parametrize("fn", [random_vad, random_eot, random_int])
def test_reproducible(fn):
    assert fn(random.Random(42)) == fn(random.Random(42))


# Values produced by random_eot before Addendum 1; the existing keys must not change.
OLD_EOT = {
    0: ({"on": 0.722, "off": 0.483, "hangover_s": 0.168, "min_speech_s": 0.087},
        {"timeout_s": 0.667, "other_s": 0.399, "fallback_s": 2.111, "resume_s": 0.549, "vap_eot": None}),
    1: ({"on": 0.367, "off": 0.105, "hangover_s": 0.306, "min_speech_s": 0.086},
        {"timeout_s": 0.729, "other_s": 0.957, "fallback_s": 0.988, "resume_s": 0.51, "vap_eot": None}),
    2: ({"on": 0.778, "off": 0.491, "hangover_s": 0.023, "min_speech_s": 0.049},
        {"timeout_s": 1.13, "other_s": 0.404, "fallback_s": None, "resume_s": 0.384, "vap_eot": None}),
    3: ({"on": 0.419, "off": 0.233, "hangover_s": 0.148, "min_speech_s": 0.163},
        {"timeout_s": 0.192, "other_s": None, "fallback_s": None, "resume_s": 0.193, "vap_eot": None}),
    7: ({"on": 0.462, "off": 0.374, "hangover_s": 0.26, "min_speech_s": 0.046},
        {"timeout_s": 0.612, "other_s": None, "fallback_s": 0.894, "resume_s": 0.289, "vap_eot": None}),
}


@pytest.mark.parametrize("seed", sorted(OLD_EOT))
def test_random_eot_existing_values_unchanged(seed):
    d = random_eot(random.Random(seed))
    vad, eot = OLD_EOT[seed]
    assert d["vad"] == vad
    assert {k: d["eot"][k] for k in eot} == eot


def test_random_eot_addendum_keys():
    n_overlap = n_vad_other = 0
    for seed in SEEDS:
        e = random_eot(random.Random(seed))["eot"]
        if e["overlap_s"] is not None:
            n_overlap += 1
            assert 0.1 <= e["overlap_s"] <= 1.5 and is_rounded(e["overlap_s"])
        assert 0.5 <= e["recent_s"] <= 3.0 and is_rounded(e["recent_s"])
        if e["vad_other"] is not None:
            n_vad_other += 1
            vo = e["vad_other"]
            assert set(vo) == {"on", "off", "hangover_s", "min_speech_s"}
            assert 0.3 <= vo["on"] <= 0.8 and 0.05 <= vo["off"] <= vo["on"]
    n = len(SEEDS)
    assert 0.55 < n_overlap / n < 0.65
    assert 0.45 < n_vad_other / n < 0.55


def test_random_eot_new_draws_follow_existing_stream():
    # the new draws come after the existing ones: replaying the old draws leaves r at the same point
    for seed in range(50):
        r1 = random.Random(seed)
        d = random_eot(r1)
        r2 = random.Random(seed)
        random_vad(r2)
        r2.random()
        if d["eot"]["timeout_s"] is not None:
            r2.uniform(0, 1)
        r2.random()
        if d["eot"]["other_s"] is not None:
            r2.uniform(0, 1)
        if r2.random() < 0.6:
            r2.uniform(0, 1)
        r2.uniform(0, 1)
        overlap = round(r2.uniform(0.1, 1.5), 3) if r2.random() < 0.6 else None
        recent = round(r2.uniform(0.5, 3.0), 3)
        vad_other = random_vad(r2) if r2.random() < 0.5 else None
        other_rearm = r2.random() < 0.5
        assert (overlap, recent, vad_other, other_rearm) == (
            d["eot"]["overlap_s"], d["eot"]["recent_s"], d["eot"]["vad_other"], d["eot"]["other_rearm"])
        # Addendum 3 draws come last
        r2.uniform(0, 1)  # pre_s
        if r2.random() < 0.5:
            r2.uniform(0, 1)  # hold_timeout_s
        r2.random()  # floor_hold presence
        assert r1.random() == r2.random()


def test_random_eot_floor_hold():
    counts = {"present": 0, "hold_timeout": 0}
    for seed in SEEDS:
        e = random_eot(random.Random(seed))["eot"]
        fh = e["floor_hold"]
        if fh is None:
            continue
        counts["present"] += 1
        assert set(fh) == {"pre_s", "hold_timeout_s"}
        assert 0.0 <= fh["pre_s"] <= 3.0 and is_rounded(fh["pre_s"])
        if fh["hold_timeout_s"] is not None:
            counts["hold_timeout"] += 1
            lo = max(e["timeout_s"] or 0.4, 0.4) + 0.2
            assert lo - 0.0005 <= fh["hold_timeout_s"] <= 3.0 and is_rounded(fh["hold_timeout_s"])
    n = len(SEEDS)
    assert 0.75 < counts["present"] / n < 0.85
    assert 0.45 < counts["hold_timeout"] / counts["present"] < 0.55


def test_random_eot_floor_hold_draw_order():
    # pre_s uniform; then the hold coin and (only if chosen) the hold_timeout uniform; then the presence coin
    for seed in range(200):
        r1 = random.Random(seed)
        d = random_eot(r1)
        e = d["eot"]
        r2 = random.Random(seed)
        # replay all earlier draws (up to and including other_rearm)
        random_vad(r2)
        r2.random()
        if e["timeout_s"] is not None:
            r2.uniform(0, 1)
        r2.random()
        if e["other_s"] is not None:
            r2.uniform(0, 1)
        if r2.random() < 0.6:
            r2.uniform(0, 1)
        r2.uniform(0, 1)
        if r2.random() < 0.6:
            r2.uniform(0, 1)
        r2.uniform(0, 1)
        if r2.random() < 0.5:
            random_vad(r2)
        r2.random()
        pre = round(r2.uniform(0.0, 3.0), 3)
        if r2.random() < 0.5:
            hold = round(r2.uniform(max(e["timeout_s"] or 0.4, 0.4) + 0.2, 3.0), 3)
        else:
            hold = None
        present = r2.random() < 0.8
        assert e["floor_hold"] == ({"pre_s": pre, "hold_timeout_s": hold} if present else None)
        assert r1.random() == r2.random()
