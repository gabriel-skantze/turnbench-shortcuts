"""Compare decision points built from the segment structure alone (points, --labels silence) with TurnBench's labels
restricted to mutual silence (points_tb_silent), at the same minimum silence.

    python compare_sets.py --dataset /path/to/parquet/shards [--min-gap 0.2]"""
import argparse
from collections import Counter

from turnbench.data import conversation, conversation_ids, resolve_dataset
from turnbench.gold import TURN_CANONICAL, consensus_for_conversation

import decision_points as DP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--min-gap", type=float, default=0.2)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    c = Counter()
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        seg = {(r["s"], round(r["e"], 3)): r["shift"] for r in DP.points(conv, a.min_gap)}
        tb = {(r["s"], round(r["e"], 3)): r["shift"] for r in DP.points_tb_silent(conv, a.min_gap)}
        _, texc = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
        for k, y in seg.items():
            name = "shift" if y else "hold"
            if k not in tb:
                near = any(iv.start - 0.2 <= k[1] <= iv.end + 0.2 for iv in texc)
                c[f"segment {name}, not in TurnBench set" + (" (disputed region nearby)" if near else "")] += 1
            elif tb[k] != y:
                c[f"segment {name}, TurnBench says {'hold' if y else 'shift'}"] += 1
            else:
                c[f"segment {name}, same label in TurnBench set"] += 1
        for k, y in tb.items():
            if k not in seg:
                c[f"TurnBench {'shift' if y else 'hold'}, not a segment-structure point"] += 1
    for k in sorted(c):
        print(f"| {k} | {c[k]} |")


if __name__ == "__main__":
    main()
