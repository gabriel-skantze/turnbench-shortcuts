"""How often do EOT negatives (scored pauses) contain other-speaker sound, compared with the v2 clean EOT positives?

    python contamination.py --dataset /path/to/parquet/shards

For each scored pause span [a, b] of speaker S (TurnBench's EOT negatives) we look at the other speaker's annotated
vocal events (any label, consensus in either view): sounding at a, starting within the first 0.3 s, anywhere in the
span. For v2 clean positives the window [t, other's next start] is free of other-speaker sound by construction; we
report the same quantities over [t, min(next, t + 1)] for comparison, and over v1 positives."""
import argparse

import numpy as np

import score_v2 as V2


def stats(spans, vocal):
    at = first = anyv = 0
    for s, a, b in spans:
        o = vocal[3 - s]
        at += any(u <= a < w for u, w in o)
        first += any(a < u <= min(b, a + 0.3) for u, w in o) or any(u <= a < w for u, w in o)
        anyv += any(u < b and w > a for u, w in o)
    n = max(1, len(spans))
    return len(spans), at / n, first / n, anyv / n


def main():
    from turnbench.data import conversation, conversation_ids, resolve_dataset
    from turnbench.gold import TURN_CANONICAL, ConsensusViews, build_conversation_events, consensus_for_conversation

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    neg, neg_long, pos2, pos1 = [], [], [], []
    labels_in_neg = {}
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        g = V2.gold_v2(conv)
        events, excluded = consensus_for_conversation(conv)
        turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
        ce = build_conversation_events(ConsensusViews(turn_events, turn_excluded, events, excluded))
        allev = events + turn_events
        vocal = {s: [(e.start, e.end) for e in allev if e.speaker == s] for s in (1, 2)}
        n = [(s, a_, b) for s, a_, b in g["eot_neg"]]
        neg += [(s, a_, b, cid) for s, a_, b in n]
        for s, a_, b in n:
            for e in allev:
                if e.speaker == 3 - s and e.start < b and e.end > a_:
                    labels_in_neg[e.label] = labels_in_neg.get(e.label, 0) + 1
        pos2 += [(s, t, wend, cid) for s, t, _st, wend in g["eot"]]
        for an in ce.eot_positive_events:
            nxt = min((u for u, _ in vocal[3 - an.speaker] if u > an.time_s), default=an.time_s + 1.0)
            pos1.append((an.speaker, an.time_s, min(an.time_s + 1.0, max(nxt, an.time_s + 0.01)), cid))
        for coll in (neg, pos2, pos1):
            for i, x in enumerate(coll):
                if len(x) == 4 and x[3] == cid:
                    coll[i] = (x[0], x[1], x[2], vocal)
    print("| set | n | other sounding at start | other sound within first 0.3 s | other sound anywhere in span |")
    print("|---|---|---|---|---|")
    for name, coll in (("EOT negatives (scored pauses)", neg),
                       ("EOT negatives >= 0.3 s", [x for x in neg if x[2] - x[1] >= 0.3]),
                       ("v2 clean EOT positives", pos2), ("v1 EOT positives", pos1)):
        at = first = anyv = 0
        for s, a_, b, vocal in coll:
            o = vocal[3 - s]
            at += any(u <= a_ < w for u, w in o)
            first += any(u <= a_ < w for u, w in o) or any(a_ < u <= min(b, a_ + 0.3) for u, w in o)
            anyv += any(u < b and w > a_ for u, w in o)
        m = max(1, len(coll))
        print(f"| {name} | {len(coll)} | {at / m:.2f} | {first / m:.2f} | {anyv / m:.2f} |")
    print("\nOther-speaker event labels overlapping scored pauses:", dict(sorted(labels_in_neg.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
