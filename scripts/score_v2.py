"""TurnBench "v2" scoring as described by the authors (no code published yet), built on TurnBench's own gold.

EOT
- Clean turn ends only: a v1 EOT positive at t counts only if no other-speaker event (any label, either view)
  spans t and the other speaker's next event starts at t + 0.3 s or later. Other turn ends are unscored.
- Window: [t - 0.25, min(other speaker's next start, t + 1.0)].
- First decision: the first EOT prediction of S at or after the start of S's turn decides. Earlier than the window ->
  miss (premature); inside -> hit; none by the window's end -> miss. S's turn starts at S's first turn segment after
  S's previous v1 EOT positive.
- Credit: latency-weighted, 1 at latency <= 0, falling linearly to 0 at 1 s.
- Pauses: v1 mid-turn-pause negatives, at most one false positive each (FPR ceiling 0.15).
- Mid-sentence fire rate: share of S's turn segments longer than 0.5 s with an EOT prediction in
  [start, end - 0.5] (ceiling 0.30).

INT
- All v1 interruption positives. The first prediction at or after onset - 0.25 s decides; credit falls linearly to 0
  at 0.5 s latency.
- Backchannel/non-content negatives as in v1 (FPR ceiling 0.15).
- Quiet-floor false positives: spans where the other speaker S holds a turn segment and X has no event (with 0.25 s
  before each X event excluded); a span with an X interruption prediction is a false positive. No ceiling given.

Predictions inside the task's v1 excluded intervals are dropped, as in v1."""
import bisect

from turnbench.gold import (TURN_CANONICAL, ConsensusViews, build_conversation_events, collect_turns,
                            consensus_for_conversation)
from turnbench.score import scoreable_times

PRE, EOT_GAP, EOT_MAX, INT_MAX, MID_S = 0.25, 0.3, 1.0, 0.5, 0.5


def gold_v2(conv) -> dict:
    events, excluded = consensus_for_conversation(conv)
    turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    ce = build_conversation_events(ConsensusViews(turn_events, turn_excluded, events, excluded))
    segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
    vocal = {s: sorted({(e.start, e.end) for e in events + turn_events if e.speaker == s}) for s in (1, 2)}
    eot_pos = sorted((a.speaker, a.time_s) for a in ce.eot_positive_events)
    eot = []
    for s, t in eot_pos:
        o = 3 - s
        if any(a < t < b for a, b in vocal[o]):
            continue
        nxt = min((a for a, _ in vocal[o] if a >= t), default=float("inf"))
        if nxt < t + EOT_GAP:
            continue
        prev = max((u for sp, u in eot_pos if sp == s and u < t), default=-1.0)
        start = min((a for a, b in segs[s] if a > prev and b <= t + 1e-6), default=t)
        eot.append((s, t, start, min(nxt, t + EOT_MAX)))
    quiet = []
    for x in (1, 2):
        sp = 3 - x
        for a, b in segs[sp]:
            spans = [(a, b)]
            for va, vb in vocal[x]:
                nxt = []
                for u, w in spans:
                    lo, hi = va - PRE, vb
                    if hi <= u or lo >= w:
                        nxt.append((u, w))
                        continue
                    if lo > u:
                        nxt.append((u, lo))
                    if hi < w:
                        nxt.append((hi, w))
                spans = nxt
            quiet += [(x, u, w) for u, w in spans if w - u > 0.05]
    iv = lambda xs: [(x.speaker, x.start, x.end) for x in xs]
    return {"eot": eot, "eot_neg": iv(ce.eot_negative_spans), "eot_exc": iv(ce.eot_excluded), "segs": segs,
            "int": [(a.speaker, a.time_s) for a in ce.int_positive_events], "int_neg": iv(ce.int_negative_spans),
            "int_exc": iv(ce.int_excluded), "quiet": quiet}


def _clean(pred: dict, exc: list) -> dict:
    from turnbench.gold import Interval

    return {s: scoreable_times(sorted(pred[s]), [Interval(*e) for e in exc if e[0] == s]) for s in (1, 2)}


def _any_in(times: list, lo: float, hi: float) -> bool:
    i = bisect.bisect_left(times, lo)
    return i < len(times) and times[i] <= hi


def score_eot(g: dict, pred: dict) -> dict:
    p = _clean(pred, g["eot_exc"])
    r = {"n": 0, "credit": 0.0, "hit": 0, "premature": 0, "lat": [], "fp": 0, "tn": 0, "mid_n": 0, "mid_fire": 0}
    for s, t, start, wend in g["eot"]:
        r["n"] += 1
        i = bisect.bisect_left(p[s], start)
        if i == len(p[s]):
            continue
        q = p[s][i]
        if q < t - PRE:
            r["premature"] += 1
        elif q <= wend + 1e-9:
            lat = q - t
            r["hit"] += 1
            r["lat"].append(round(lat * 1000))
            r["credit"] += min(1.0, max(0.0, 1.0 - lat / EOT_MAX))
    for s, a, b in g["eot_neg"]:
        if _any_in(p[s], a - PRE, b):
            r["fp"] += 1
        else:
            r["tn"] += 1
    for s in (1, 2):
        for a, b in g["segs"][s]:
            if b - a > MID_S:
                r["mid_n"] += 1
                r["mid_fire"] += _any_in(p[s], a, b - MID_S)
    return r


def score_int(g: dict, pred: dict) -> dict:
    p = _clean(pred, g["int_exc"])
    r = {"n": 0, "credit": 0.0, "hit": 0, "lat": [], "fp": 0, "tn": 0, "qfp": 0, "qtn": 0}
    for x, o in g["int"]:
        r["n"] += 1
        i = bisect.bisect_left(p[x], o - PRE)
        if i < len(p[x]) and p[x][i] <= o + INT_MAX + 1e-9:
            lat = p[x][i] - o
            r["hit"] += 1
            r["lat"].append(round(lat * 1000))
            r["credit"] += min(1.0, max(0.0, 1.0 - lat / INT_MAX))
    for x, a, b in g["int_neg"]:
        if _any_in(p[x], a - PRE, b):
            r["fp"] += 1
        else:
            r["tn"] += 1
    for x, a, b in g["quiet"]:
        if _any_in(p[x], a, b):
            r["qfp"] += 1
        else:
            r["qtn"] += 1
    return r
