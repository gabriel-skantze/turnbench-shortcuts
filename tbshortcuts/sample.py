"""Random rule settings for search / ablation, drawn from a ``random.Random`` instance.

All floats are rounded to 3 decimals. Draws happen in the order the parameters are listed below, so a given
seed always yields the same setting.

* ``random_vad(r)`` returns the ``"vad"`` block only (``{"on", "off", "hangover_s", "min_speech_s"}``).
* ``random_eot(r)`` / ``random_int(r)`` return a full setting dict ``{"vad": ..., "eot"/"int": ...}``; the vad
  block is drawn first with ``random_vad(r)``.
* ``with_vap_eot(d, r)`` / ``with_vap_int(d, r)`` return a deep copy of the setting ``d`` with the VAP trigger
  set; ``d`` itself is not modified.
"""

import copy


def _u(r, lo, hi):
    return round(r.uniform(lo, hi), 3)


def random_vad(r):
    on = _u(r, 0.3, 0.8)
    off = round(max(0.05, on - r.uniform(0.05, 0.3)), 3)
    return {
        "on": on,
        "off": off,
        "hangover_s": _u(r, 0.0, 0.4),
        "min_speech_s": _u(r, 0.03, 0.25),
    }


def random_eot(r):
    """EOT setting. ``timeout_s`` is None with prob 0.15; ``other_s`` is None with prob 0.15, but never when
    ``timeout_s`` is None (the coin is still drawn). ``fallback_s`` (prob 0.6) is drawn from
    ``U(max(timeout_s, 0.4) + 0.2, 3.0)``, using 0.4 as the lower base when ``timeout_s`` is None.

    Then (Addendum 1): ``overlap_s ~ U(0.1, 1.5)`` with prob 0.6 else None (coin drawn first),
    ``recent_s ~ U(0.5, 3.0)``, and ``vad_other = random_vad(r)`` with prob 0.5 else None (coin drawn
    first). ``recent_s`` is always drawn, even when ``overlap_s`` is None.
    Then (Addendum 2): ``other_rearm = r.random() < 0.5``.
    Finally (Addendum 3): ``pre_s ~ U(0, 3.0)``; then ``hold_timeout_s ~ U(max(timeout_s or 0.4, 0.4) + 0.2,
    3.0)`` with prob 0.5 else None (coin drawn first, the uniform only if chosen); then
    ``floor_hold = {"pre_s", "hold_timeout_s"}`` with prob 0.8 else None (coin drawn last). ``pre_s`` and the
    hold coin are always drawn, even when ``floor_hold`` ends up None."""
    vad = random_vad(r)
    timeout = None if r.random() < 0.15 else _u(r, 0.1, 1.5)
    other_none = r.random() < 0.15
    other = None if (other_none and timeout is not None) else _u(r, 0.05, 1.2)
    if r.random() < 0.6:
        lo = max(timeout if timeout is not None else 0.0, 0.4) + 0.2
        fallback = _u(r, lo, 3.0)
    else:
        fallback = None
    resume = _u(r, 0.05, 0.6)
    # Addendum 1: drawn after all of the above, so the earlier values are unchanged for a given seed.
    overlap = _u(r, 0.1, 1.5) if r.random() < 0.6 else None
    recent = _u(r, 0.5, 3.0)
    vad_other = random_vad(r) if r.random() < 0.5 else None
    # Addendum 2: drawn after Addendum 1.
    other_rearm = r.random() < 0.5
    # Addendum 3: drawn last.
    pre = _u(r, 0.0, 3.0)
    if r.random() < 0.5:
        hold_timeout = _u(r, max(timeout or 0.4, 0.4) + 0.2, 3.0)
    else:
        hold_timeout = None
    floor_hold = {"pre_s": pre, "hold_timeout_s": hold_timeout} if r.random() < 0.8 else None
    return {
        "vad": vad,
        "eot": {
            "timeout_s": timeout,
            "other_s": other,
            "fallback_s": fallback,
            "resume_s": resume,
            "vap_eot": None,
            "overlap_s": overlap,
            "recent_s": recent,
            "vad_other": vad_other,
            "other_rearm": other_rearm,
            "floor_hold": floor_hold,
        },
    }


def random_int(r):
    """INT setting. ``hold_s`` is always drawn, even when ``floor_required`` is False."""
    vad = random_vad(r)
    min_dur = _u(r, 0.1, 2.0)
    bridge = _u(r, 0.0, 0.5)
    measure = "voiced" if r.random() < 0.5 else "span"
    floor_required = r.random() < 0.7
    hold = _u(r, 0.2, 3.0)
    refractory = _u(r, 0.0, 1.0)
    repeat = _u(r, 0.2, 1.5) if r.random() < 0.3 else None
    return {
        "vad": vad,
        "int": {
            "min_dur_s": min_dur,
            "bridge_s": bridge,
            "measure": measure,
            "floor_required": floor_required,
            "hold_s": hold,
            "refractory_s": refractory,
            "repeat_s": repeat,
            "vap_int": None,
        },
    }


def _vap_block(r):
    return {
        "theta": _u(r, 0.5, 0.98),
        "from_s": r.choice([0.0, 0.1]),
        "to_s": r.choice([0.5, 1.0, 1.5]),
    }


def with_vap_eot(d, r):
    out = copy.deepcopy(d)
    out["eot"]["vap_eot"] = _vap_block(r)
    return out


def with_vap_int(d, r):
    out = copy.deepcopy(d)
    v = _vap_block(r)
    v["rules"] = r.random() < 0.5
    out["int"]["vap_int"] = v
    return out
