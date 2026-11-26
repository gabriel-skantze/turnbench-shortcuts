"""Reactive, causal end-of-turn (EOT) and interruption (INT) rules over binarised voice activity.

Conventions shared by both rule sets (all frames have length ``FRAME_S``):

* Frame ``k`` covers ``[k * FRAME_S, (k + 1) * FRAME_S)``. A decision made at frame ``k`` uses only inputs
  at frames ``<= k`` and is committed at ``t = (k + 1) * FRAME_S``.
* The state before frame 0 is taken to be inactive for both speakers.
* Durations in seconds are converted once to whole frame counts (``vad.ceil_frames`` / ``vad.floor_frames``),
  so every comparison in the loops is an exact integer comparison. "Elapsed" times are measured from the start
  of a frame to the current commit time, so on the first frame of an episode or vocalisation the elapsed time
  is already one frame (``FRAME_S``).
* VAP: at VAD frame ``k`` the latest available VAP frame is ``i = floor((k + 1) * FRAME_S * 50) - 1``. The VAP
  check is skipped when ``i < 0`` or when ``i`` is beyond the end of the supplied VAP array.
* ``setting`` may be a full setting dict (``{"vad": ..., "eot": ..., "int": ...}``) or just the task block.
* Several predictions in the same frame are returned as repeated identical times.
"""

import math

import numpy as np

from .vad import FRAME_S, binarise, ceil_frames, floor_frames

VAP_HZ = 50.0
_NEVER = 1 << 60  # frame threshold that can never be reached


def _block(setting, key):
    return setting[key] if key in setting else setting


def _acts(act):
    a1 = np.asarray(act[1], dtype=bool).tolist()
    a2 = np.asarray(act[2], dtype=bool).tolist()
    if len(a1) != len(a2):
        raise ValueError("act[1] and act[2] must have the same length")
    return {1: a1, 2: a2}, len(a1)


def _vap_index(n):
    """Latest available VAP frame index for each VAD frame (may be negative)."""
    t = np.arange(1, n + 1, dtype=float) * FRAME_S * VAP_HZ
    return (np.floor(t + 1e-6).astype(np.int64) - 1).tolist()


def _thr(seconds):
    """Frames needed for an elapsed time to reach ``seconds``; never reachable if ``seconds`` is None."""
    return _NEVER if seconds is None else ceil_frames(seconds)


def _commit(k):
    return (k + 1) * FRAME_S


def eot_events(act, setting, vap=None):
    """EOT predictions for each speaker ``S`` (other speaker ``X``): ``{1: [times], 2: [times]}``.

    Per speaker ``S`` this is a per-frame state machine:

    * An episode starts at frame ``k`` when ``act[S]`` goes from active (frame ``k - 1``) to inactive
      (frame ``k``) and no episode is currently open; ``t_off = k * FRAME_S``. A short re-activation of ``S``
      (shorter than ``resume_s``) does not end the episode, and the inactive transition that follows it does
      not start a new one (``t_off`` and the fired triggers are kept).
    * The episode ends at the frame where ``S``'s current continuous active run reaches ``resume_s``
      (``ceil(resume_s / FRAME_S)`` frames, at least one). Triggers are not evaluated on that frame.
    * On every other frame of the episode, with ``e = t - t_off`` (``t`` the commit time), each trigger fires
      at most once per episode:

      - ``timeout_s``: ``e >= timeout_s`` (regardless of whether ``S`` is momentarily active again);
      - ``other_s``: ``S`` inactive, ``X`` active, and ``X``'s current continuous active run (counted in
        whole frames up to and including this one, possibly started before ``t_off``) lasts ``>= other_s``;
      - ``fallback_s``: ``e >= fallback_s``;
      - ``vap_eot``: ``from_s <= e <= to_s`` and ``1 - vap[S][i] >= theta``.

    ``None`` disables a trigger. A configured ``vap_eot`` with ``vap=None`` raises ``ValueError``.

    Overlap trigger (Addendum 1; off when ``overlap_s`` is absent or None), independent of the episode logic:
    for each continuous active run of ``X`` (starting at frame ``k_x``), it is checked once, at the frame
    where the run reaches ``overlap_s`` (``ceil(overlap_s / FRAME_S)`` frames, at least one). It fires there
    if ``S`` was active at some frame ``j <= k`` with ``(k_x - j - 1) * FRAME_S <= recent_s`` (i.e. the end of
    frame ``j`` is at most ``recent_s`` before the run started, or ``j`` lies in the run so far, including the
    current frame). If the check fails it does not fire later in the same run. ``recent_s`` defaults to 2.0.

    Here ``act`` is used for both roles, so ``eot.vad_other`` must be absent or None (``ValueError``
    otherwise); use ``eot_events_from_probs`` for a separate listener VAD.

    Re-arming (Addendum 2): with ``other_rearm`` True (default False) the ``other_s`` trigger may fire once per
    continuous active run of ``X`` instead of once per episode. Its fired flag is then reset when a new ``X``
    run starts and *not* when a new episode starts, so one ``X`` run never yields more than one ``other_s``
    firing, even across episodes. It still fires only inside an open episode, with ``S`` inactive.

    Floor hold (Addendum 3; off when ``floor_hold`` is absent or None): ``floor_hold = {"pre_s",
    "hold_timeout_s"}`` affects only the ``timeout_s`` trigger. Within an open episode (first inactive frame
    ``k_off``), the timeout is *held* at frame ``k`` when the listener activity of ``X`` (here ``act[X]``) has
    no active frame in ``[k_off - floor(pre_s / FRAME_S), k]`` (frames before 0 count as inactive) and
    ``e < ceil(hold_timeout_s / FRAME_S)`` frames (``hold_timeout_s`` None or absent: the hold never
    expires). The timeout fires at the first frame of the episode with ``e >= timeout_s`` that is not held,
    i.e. as soon as ``X`` becomes active or the hold expires, and still at most once per episode. A missing or
    None ``pre_s`` is taken as 0.
    """
    cfg = _block(setting, "eot")
    if cfg.get("vad_other") is not None:
        raise ValueError("eot.vad_other needs probabilities: use eot_events_from_probs")
    a, n = _acts(act)
    return _eot(a, a, n, cfg, vap)


def eot_events_from_probs(p, setting, vap=None):
    """Like ``eot_events`` but from per-frame speech probabilities ``p = {1: array, 2: array}``.

    ``setting`` must be a full setting dict. Each speaker's own activity (episodes, ``resume_s``) is
    ``binarise(p[S], **setting["vad"])``. The listener activity of ``X`` (used by ``other_s``, the overlap
    trigger and the ``floor_hold`` check of Addendum 3) is ``binarise(p[X], **setting["eot"]["vad_other"])``
    when ``vad_other`` is set, otherwise the same as its own activity.
    """
    cfg = setting["eot"]
    act = {s: binarise(p[s], **setting["vad"]) for s in (1, 2)}
    a, n = _acts(act)
    vo = cfg.get("vad_other")
    if vo is None:
        lis = a
    else:
        lis, n_l = _acts({s: binarise(p[s], **vo) for s in (1, 2)})
        if n_l != n:
            raise ValueError("p[1] and p[2] must have the same length")
    return _eot(a, lis, n, cfg, vap)


def _eot(a, lis, n, cfg, vap):
    """Core EOT state machine: ``a`` is each speaker's own activity, ``lis`` the listener-role activity
    (used by ``other_s``, ``overlap_s`` and ``floor_hold``)."""
    timeout_f = _thr(cfg.get("timeout_s"))
    other_f = max(1, _thr(cfg.get("other_s")))
    fallback_f = _thr(cfg.get("fallback_s"))
    resume_f = max(1, ceil_frames(cfg["resume_s"]))
    overlap_f = max(1, _thr(cfg.get("overlap_s")))
    rearm = bool(cfg.get("other_rearm", False))
    recent_s = cfg.get("recent_s")
    recent_f = floor_frames(2.0 if recent_s is None else recent_s)
    fh = cfg.get("floor_hold")
    if fh is not None:
        hold_pre_f = floor_frames(fh.get("pre_s") or 0.0)  # frames of X look-back before k_off
        hold_end_f = _thr(fh.get("hold_timeout_s"))  # hold applies while e < hold_end_f
    ve = cfg.get("vap_eot")
    if ve is not None:
        if vap is None:
            raise ValueError("setting has vap_eot but no vap was given")
        v_theta = ve["theta"]
        v_from = ceil_frames(ve["from_s"])
        v_to = floor_frames(ve["to_s"])
        vidx = _vap_index(n)

    out = {1: [], 2: []}
    for s, x in ((1, 2), (2, 1)):
        a_s, a_x = a[s], lis[x]
        if ve is not None:
            v_s = np.asarray(vap[s], dtype=float).tolist()
            n_v = len(v_s)
        times = out[s]
        prev = False
        s_run = 0  # S's current continuous active run, in frames
        x_run = 0  # X's current continuous active run (listener activity), in frames
        last_s = -1  # last frame where S was active (-1: never)
        last_x = -1  # last frame where X was active on the listener activity (-1: never)
        in_ep = False
        k_off = 0
        f_timeout = f_other = f_fallback = f_vap = False
        for k in range(n):
            cur = a_s[k]
            s_run = s_run + 1 if cur else 0
            x_run = x_run + 1 if a_x[k] else 0
            if x_run:
                last_x = k
            if rearm and x_run == 1:
                f_other = False  # new X run re-arms the other_s trigger
            if cur:
                last_s = k
            if x_run == overlap_f and last_s >= 0 and k - x_run - last_s <= recent_f:
                times.append(_commit(k))  # overlap trigger: (k_x - last_s - 1) <= recent_f, k_x = k - x_run + 1
            if in_ep:
                if cur and s_run >= resume_f:
                    in_ep = False
            elif prev and not cur:
                in_ep = True
                k_off = k
                f_timeout = f_fallback = f_vap = False
                if not rearm:
                    f_other = False
            prev = cur
            if not in_ep:
                continue
            e = k + 1 - k_off  # elapsed frames since t_off at the commit time
            t = _commit(k)
            if not f_timeout and e >= timeout_f:
                # floor hold: X silent on [k_off - pre, k] and the hold has not expired
                held = fh is not None and last_x < max(0, k_off - hold_pre_f) and e < hold_end_f
                if not held:
                    f_timeout = True
                    times.append(t)
            if not f_other and not cur and x_run >= other_f:
                f_other = True
                times.append(t)
            if not f_fallback and e >= fallback_f:
                f_fallback = True
                times.append(t)
            if ve is not None and not f_vap and v_from <= e <= v_to:
                i = vidx[k]
                if 0 <= i < n_v and 1.0 - v_s[i] >= v_theta:
                    f_vap = True
                    times.append(t)
    return out


def int_events(act, setting, vap=None):
    """INT predictions for each listener ``X`` (other speaker ``S``): ``{1: [times], 2: [times]}``.

    Per listener ``X`` this is a per-frame state machine:

    * A vocalisation starts at an inactive -> active transition of ``act[X]`` at frame ``k0``
      (start time ``k0 * FRAME_S``). Once ``X`` has been inactive for more than ``bridge_s``
      (``floor(bridge_s / FRAME_S) + 1`` consecutive frames) the vocalisation ends at that frame; shorter gaps
      are bridged. Triggers are evaluated on every frame of an ongoing vocalisation, including bridged gap
      frames, but not on the frame where it ends.
    * Eligibility (if ``floor_required``), decided once at ``k0``: ``S`` is active at ``k0``, or the end of
      ``S``'s last active frame is at most ``hold_s`` before the vocalisation start, i.e.
      ``(k0 - last_S_active_frame - 1) * FRAME_S <= hold_s``. If ``S`` was never active it is not eligible.
    * Duration ``d`` (at the commit time): ``"voiced"`` counts active frames of ``X`` since ``k0``;
      ``"span"`` is ``k + 1 - k0`` frames. The first duration firing happens when ``d >= min_dur_s``; if
      ``repeat_s`` is set, a second one when ``d >= min_dur_s + repeat_s``, only after the first has fired
      (at most one duration firing per frame).
    * ``vap_int``: fires once per vocalisation when ``from_s <= k + 1 - k0 frames <= to_s`` and
      ``vap[X][i] >= theta``. If its ``"rules"`` is False the duration triggers are disabled.
    * Refractory (all triggers, across vocalisations): a firing at frame ``k`` is blocked if
      ``(k - k_last) * FRAME_S < refractory_s`` for ``X``'s previous firing ``k_last``; it is retried on later
      frames while its condition holds. Within a frame the duration trigger is tried before the VAP trigger.

    A configured ``vap_int`` with ``vap=None`` raises ``ValueError``.
    """
    cfg = _block(setting, "int")
    a, n = _acts(act)
    min_f = ceil_frames(cfg["min_dur_s"])
    repeat_s = cfg.get("repeat_s")
    rep_f = _NEVER if repeat_s is None else ceil_frames(cfg["min_dur_s"] + repeat_s)
    bridge_end_f = floor_frames(cfg.get("bridge_s") or 0.0) + 1  # gap frames that end a vocalisation
    measure = cfg.get("measure", "voiced")
    if measure not in ("voiced", "span"):
        raise ValueError("measure must be 'voiced' or 'span'")
    span = measure == "span"
    floor_req = bool(cfg.get("floor_required", False))
    hold_f = floor_frames(cfg.get("hold_s") or 0.0)
    ref_f = ceil_frames(cfg.get("refractory_s") or 0.0)
    vi = cfg.get("vap_int")
    use_rules = vi is None or bool(vi.get("rules", True))
    if vi is not None:
        if vap is None:
            raise ValueError("setting has vap_int but no vap was given")
        v_theta = vi["theta"]
        v_from = ceil_frames(vi["from_s"])
        v_to = floor_frames(vi["to_s"])
        vidx = _vap_index(n)

    out = {1: [], 2: []}
    for x, s in ((1, 2), (2, 1)):
        a_x, a_s = a[x], a[s]
        if vi is not None:
            v_x = np.asarray(vap[x], dtype=float).tolist()
            n_v = len(v_x)
        times = out[x]
        prev = False
        last_s = -1  # last frame where S was active (-1: never)
        in_voc = False
        eligible = False
        k0 = 0
        voiced = 0
        gap = 0
        n_dur = 0  # duration firings in this vocalisation (0, 1 or 2)
        f_vap = False
        last_fire = None
        for k in range(n):
            cur = a_x[k]
            if a_s[k]:
                last_s = k
            if in_voc:
                if cur:
                    gap = 0
                    voiced += 1
                else:
                    gap += 1
                    if gap >= bridge_end_f:
                        in_voc = False
            if not in_voc and cur and not prev:
                in_voc = True
                k0 = k
                voiced = 1
                gap = 0
                n_dur = 0
                f_vap = False
                eligible = (not floor_req) or (last_s >= 0 and k0 - last_s - 1 <= hold_f)
            prev = cur
            if not (in_voc and eligible):
                continue
            if last_fire is not None and k - last_fire < ref_f:
                continue
            elapsed = k + 1 - k0
            if use_rules and n_dur < 2:
                d = elapsed if span else voiced
                if d >= (min_f if n_dur == 0 else rep_f):
                    n_dur += 1
                    last_fire = k
                    times.append(_commit(k))
                    if ref_f > 0:
                        continue
            if vi is not None and not f_vap and v_from <= elapsed <= v_to:
                i = vidx[k]
                if 0 <= i < n_v and v_x[i] >= v_theta:
                    f_vap = True
                    last_fire = k
                    times.append(_commit(k))
    return out
