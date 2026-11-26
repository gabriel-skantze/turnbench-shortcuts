"""Interruption vs backchannel decision points during the other speaker's turn, scored with the TurnBench VAP baseline.

    python int_decision_points.py --dataset /path/to/parquet/shards --vap vap_probs/

Points (TurnBench's own INT labels, dev): onsets o of listener X's sounds while speaker S holds a turn segment.
Positives: Interruption onsets. Negatives: Backchannel / NonContent onsets. (Non-floor-taking attempts excluded.)
At offset d an item is kept only if S is still vocal through o + d (so S's reaction cannot leak) and, in the main
condition, X is also still vocal through o + d ("overlap persists"). Item sets therefore differ per offset.

Score: p_now[X] at the last VAP frame known at o + d. Baseline (no model): time since the start of S's turn segment."""
import argparse

import numpy as np
from turnbench.data import conversation, conversation_ids, resolve_dataset
from turnbench.gold import (TURN_CANONICAL, ConsensusViews, build_conversation_events, collect_turns,
                            consensus_for_conversation)

from decision_points import FRAME_HZ, report

OFFSETS = (0.0, 0.1, 0.2, 0.3)


def items(conv) -> list:
    events, excluded = consensus_for_conversation(conv)
    turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
    ce = build_conversation_events(ConsensusViews(turn_events, turn_excluded, events, excluded))
    segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
    vocal = {s: [(e.start, e.end) for e in events + turn_events if e.speaker == s] for s in (1, 2)}
    raw = [(a.speaker, a.time_s, 1) for a in ce.int_positive_events] + \
          [(iv.speaker, iv.start, 0) for iv in ce.int_negative_spans]
    out = []
    for x, o, y in sorted(set(raw)):
        s = 3 - x
        seg = [(a, b) for a, b in segs[s] if a < o < b]
        if not seg:
            continue
        s_until = max((w for u, w in vocal[s] if u < o < w), default=o)
        x_until = max((w for u, w in vocal[x] if u <= o + 0.02 and w > o), default=o)
        out.append({"x": x, "o": o, "shift": y, "s_until": s_until - o, "x_until": x_until - o,
                    "s_elapsed": o - seg[0][0]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--vap", required=True)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    rows = []
    for cid in conversation_ids(ds):
        z = np.load(f"{a.vap}/{cid}.npz")
        p = {1: z["p1"], 2: z["p2"]}
        for r in items(conversation(ds, cid)):
            r["cid"] = cid
            for d in OFFSETS:
                i = int(np.floor((r["o"] + d) * FRAME_HZ + 1e-9)) - 1
                r[f"vap_{int(d * 1000)}"] = float(p[r["x"]][i]) if 0 <= i < len(p[r["x"]]) else float("nan")
            rows.append(r)
    y = np.array([r["shift"] for r in rows])
    print(f"{len(set(r['cid'] for r in rows))} conversations; listener onsets during the other's turn segment: "
          f"{y.sum()} interruptions, {len(y) - y.sum()} backchannel/non-content\n")
    for cond, need_x in (("both still vocal at o + d (main)", True), ("S still vocal at o + d, X may have stopped", False)):
        print(f"## {cond}\n")
        print("| offset | interruptions / negatives | score | AUC | balanced acc. at 0.5 (int / bc recall) | best in-sample | held-out (5-95%) |")
        print("|---|---|---|---|---|---|---|")
        for d in OFFSETS:
            k = f"vap_{int(d * 1000)}"
            sel = [r for r in rows if r["s_until"] >= d and (not need_x or r["x_until"] >= d) and not np.isnan(r[k])]
            ys = np.array([r["shift"] for r in sel])
            pre = f"| +{int(d * 1000)} ms | {ys.sum()} / {len(ys) - ys.sum()} "
            if ys.sum() < 10 or (len(ys) - ys.sum()) < 10:
                print(pre + "| too few items | | | | |")
                continue
            for name, key, signs in ((f"VAP p_now[X]", k, (1,)), ("S turn elapsed (no model)", "s_elapsed", (1, -1))):
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    report(name, sel, key, signs)
                print(pre + buf.getvalue().strip())
        print()


if __name__ == "__main__":
    main()
