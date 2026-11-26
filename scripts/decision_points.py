"""Shift/hold decision points in mutual silence, scored with the TurnBench VAP baseline (dev).

    python decision_points.py --dataset /path/to/parquet/shards --vap vap_probs/ [--min-gap 0.3]

Decision points (from TurnBench's gold): the end e of every turn segment of speaker S where
- nobody is vocal at e (any annotated event, backchannels included), and the silence lasts at least --min-gap;
- the first vocal event after the silence is a turn-segment start: by S -> hold, by the other speaker -> shift.
  Silences ended by a backchannel/non-turn event, or by both speakers within 50 ms, are left out.
The same points are used at every offset, so each decision is made inside the silence, before anyone speaks again.

Score at offset d: shift = 1 - p_now[S] at the last VAP frame known at e + d (frame i is known at (i + 1) / 50 s).
Reported: AUC; balanced accuracy at the untuned threshold 0.5; at the best in-sample threshold; and split-half held-out
(threshold chosen on 19 conversations, scored on the other 19, 200 splits). Baseline: S's last segment duration."""
import argparse
import random
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from turnbench.data import conversation, conversation_ids, resolve_dataset
from turnbench.gold import (TURN_CANONICAL, ConsensusViews, build_conversation_events, collect_turns,
                            consensus_for_conversation)

FRAME_HZ = 50.0
OFFSETS = (0.0, 0.1, 0.2)


def points(conv, min_gap: float) -> list:
    events, _ = consensus_for_conversation(conv)
    turn_events, _ = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
    vocal = [(e.start, e.end, e.speaker) for e in events + turn_events]
    starts = {s: {round(a, 3) for a, _ in segs[s]} for s in (1, 2)}
    out = []
    for s in (1, 2):
        for a, e in segs[s]:
            if any(u < e + 0.01 < w for u, w, _ in vocal):
                continue
            nxt = sorted((u, sp) for u, _, sp in vocal if u >= e + 0.01)
            if not nxt:
                continue
            t0, who = nxt[0]
            if t0 - e < min_gap or (len(nxt) > 1 and nxt[1][1] != who and nxt[1][0] - t0 < 0.05):
                continue
            if round(t0, 3) not in starts[who]:
                continue
            out.append({"s": s, "e": e, "gap": t0 - e, "shift": int(who != s), "seg_dur": e - a})
    return out


def points_tb(conv, min_gap: float) -> list:
    """TurnBench's own EOT labels. Holds: the scorer's EOT negative spans (mid-turn pauses, after its truncations).
    Shifts: EOT positives where the other speaker is not already mid-turn. Both need >= min_gap until the next
    turn-segment start (the speaker's own for holds, the other's for shifts); backchannels are allowed in between."""
    events, excluded = consensus_for_conversation(conv)
    turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    ce = build_conversation_events(ConsensusViews(turn_events, turn_excluded, events, excluded))
    segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
    seg_start = lambda s, e: max((a for a, b in segs[s] if abs(b - e) < 1e-6), default=e)
    out = []
    for iv in ce.eot_negative_spans:
        if iv.end - iv.start >= min_gap:
            out.append({"s": iv.speaker, "e": iv.start, "gap": iv.end - iv.start, "shift": 0,
                        "seg_dur": iv.start - seg_start(iv.speaker, iv.start)})
    for an in ce.eot_positive_events:
        s, t, o = an.speaker, an.time_s, 3 - an.speaker
        if any(a < t < b for a, b in segs[o]):
            continue
        nxt = min((a for a, _ in segs[o] if a > t), default=float("inf"))
        if nxt != float("inf") and nxt - t >= min_gap:
            out.append({"s": s, "e": t, "gap": nxt - t, "shift": 1, "seg_dur": t - seg_start(s, t)})
    return out


def points_tb_silent(conv, min_gap: float) -> list:
    """TurnBench's own EOT labels, kept only where there is mutual silence for min_gap after the offset.
    Shifts: v1 EOT positives (any). Holds: the scorer's EOT negative spans (scored pauses). An item is kept only if
    no annotated vocal event of either speaker (any label, either view) overlaps (t, t + min_gap]."""
    events, excluded = consensus_for_conversation(conv)
    turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    ce = build_conversation_events(ConsensusViews(turn_events, turn_excluded, events, excluded))
    segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
    vocal = [(e.start, e.end) for e in events + turn_events]
    seg_start = lambda s, e: max((a for a, b in segs[s] if abs(b - e) < 1e-6), default=e)
    silent = lambda t: not any(u < t + min_gap and w > t + 0.01 for u, w in vocal)
    items = [(iv.speaker, iv.start, 0) for iv in ce.eot_negative_spans] + \
            [(an.speaker, an.time_s, 1) for an in ce.eot_positive_events]
    out = []
    for s, t, y in items:
        if silent(t):
            nxt = min((u for u, _ in vocal if u > t + 0.01), default=float("inf"))
            out.append({"s": s, "e": t, "gap": nxt - t, "shift": y, "seg_dur": t - seg_start(s, t)})
    return out


def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    pos, neg = x[y == 1], x[y == 0]
    r = rankdata(np.concatenate([pos, neg]))  # tied values share their average rank
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bacc(x, y, thr, sign=1):
    x, y = sign * np.asarray(x), np.asarray(y)
    pred = x >= sign * thr
    return 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean()), pred[y == 1].mean(), (~pred[y == 0]).mean()


def best_thr(x, y, signs=(1,)):
    best = (-1, 0.5, 1)
    for sg in signs:
        for t in np.unique(np.quantile(x, np.linspace(0, 1, 201))):
            b = bacc(x, y, t, sg)[0]
            if b > best[0]:
                best = (b, t, sg)
    return best


def report(name, rows, key, signs=(1,), splits=200):
    x = np.array([r[key] for r in rows])
    y = np.array([r["shift"] for r in rows])
    cid = np.array([r["cid"] for r in rows])
    a = auc(x, y)
    b05 = bacc(x, y, 0.5) if signs == (1,) else (float("nan"),) * 3
    bi, ti, si = best_thr(x, y, signs)
    cids = sorted(set(cid))
    rng = random.Random(1)
    ho = []
    for _ in range(splits):
        sh = cids[:]
        rng.shuffle(sh)
        A = np.isin(cid, sh[: len(sh) // 2])
        _b, t, sg = best_thr(x[A], y[A], signs)
        ho.append(bacc(x[~A], y[~A], t, sg)[0])
    lo, hi = np.percentile(ho, [5, 95])
    print(f"| {name} | {a:.3f} | {b05[0]:.3f} ({b05[1]:.2f} / {b05[2]:.2f}) | {bi:.3f} @ {ti:.2f} | "
          f"{np.mean(ho):.3f} ({lo:.3f}-{hi:.3f}) |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--vap", required=True)
    ap.add_argument("--min-gap", type=float, default=0.3)
    ap.add_argument("--labels", choices=("silence", "tb", "tb_silent"), default="silence")
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    rows = []
    for cid in conversation_ids(ds):
        z = np.load(Path(a.vap) / f"{cid}.npz")
        p = {1: z["p1"], 2: z["p2"]}
        for r in {"silence": points, "tb": points_tb, "tb_silent": points_tb_silent}[a.labels](conversation(ds, cid), a.min_gap):
            ok = True
            for d in OFFSETS:
                i = int(np.floor((r["e"] + d) * FRAME_HZ + 1e-9)) - 1
                if i < 0 or i >= len(p[r["s"]]):
                    ok = False
                    break
                r[f"vap_{int(d * 1000)}"] = 1.0 - float(p[r["s"]][i])
            if ok:
                r["cid"] = cid
                rows.append(r)
    y = np.array([r["shift"] for r in rows])
    gaps = np.array([r["gap"] for r in rows])
    print(f"labels: {a.labels}; {len(set(r['cid'] for r in rows))} conversations, {len(rows)} decision points (silence >= {a.min_gap} s): "
          f"{y.sum()} shifts, {len(y) - y.sum()} holds; median silence shift {np.median(gaps[y == 1]):.2f} s, "
          f"hold {np.median(gaps[y == 0]):.2f} s\n")
    print("| score | AUC | balanced acc. at 0.5 (shift / hold recall) | best in-sample | held-out (5-95%) |")
    print("|---|---|---|---|---|")
    for d in OFFSETS:
        report(f"VAP at +{int(d * 1000)} ms", rows, f"vap_{int(d * 1000)}")
    report("last segment duration (no model)", rows, "seg_dur", signs=(1, -1))


if __name__ == "__main__":
    main()
