"""Where do the holds go? Accounting for TurnBench's EOT negatives (mid-turn pauses) on a split.

    python hold_accounting.py --dataset /path/to/parquet/shards

1. Consensus side: every consensus turn-segment end is classified by TurnBench's own rule (gold.build_conversation_events)
   as an EOT positive, a pause candidate, or skipped (ends inside the speaker's own longer segment). Pause candidates
   are then truncated; we record which cut removed each dropped one.
2. Annotator side: the same rule applied to each single annotator's own turn segments gives that annotator's hold
   gaps. Each is matched (end within 0.2 s, same speaker) to a consensus pause candidate; unmatched ones are classed
   as inside a disputed (excluded) region, matched to a consensus EOT positive instead, or with no consensus boundary
   nearby (e.g. the consensus segment spans the gap)."""
import argparse
from collections import Counter

import numpy as np
from turnbench.data import conversation, conversation_ids, resolve_dataset
from turnbench.gold import (ANNOTATORS, INTERRUPTION_LABELS, TURN_CANONICAL, ConsensusViews, Interval,
                            build_conversation_events, collect_turns, consensus_for_conversation, first_start_after,
                            map_events)

TOL = 0.2


def classify(segs: dict) -> tuple[list, list]:
    """TurnBench's rule on (start, end) segments per speaker -> (positives [(s, t)], pauses [(s, start, next_self)])."""
    pos, pauses = [], []
    for s in (1, 2):
        own, oth = sorted(segs[s]), sorted(segs[3 - s])
        own_starts, oth_starts = [a for a, _ in own], [a for a, _ in oth]
        for a, e in own:
            if any((u, w) != (a, e) and u < e < w for u, w in own):
                continue
            ns, no = first_start_after(own_starts, e), first_start_after(oth_starts, e)
            if ns == float("inf") or no < ns or any(u < e < w for u, w in oth):
                pos.append((s, e))
            else:
                pauses.append((s, e, ns))
    return sorted(set(pos)), sorted(set(pauses))


def cut_reason(s: int, a: float, b: float, views: ConsensusViews) -> str | None:
    """Which of TurnBench's truncations removes the pause entirely (None = something remains)."""
    cuts = [(b, "kept")]
    for iv in views.turn_excluded + views.excluded:
        if iv.start < b and iv.end > a:
            cuts.append((iv.start, "disputed region"))
    for ev in views.events:
        if ev.speaker == s and ev.label != "Turn" and a < ev.start < b:
            cuts.append((ev.start, "speaker's own non-turn sound"))
        if ev.speaker == 3 - s and ev.label in INTERRUPTION_LABELS and a < ev.start < b:
            cuts.append((ev.start, "other speaker's interruption"))
    t, why = min(cuts)
    return why if t <= a else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    cons, ann = Counter(), Counter()
    gaps_kept, gaps_dropped = [], []
    n_conv = 0
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        n_conv += 1
        events, excluded = consensus_for_conversation(conv)
        turn_events, turn_excluded = consensus_for_conversation(conv, canonical=TURN_CANONICAL)
        views = ConsensusViews(turn_events, turn_excluded, events, excluded)
        ce = build_conversation_events(views)
        segs = {s: [(e.start, e.end) for e in collect_turns(turn_events, s).segments] for s in (1, 2)}
        pos, pauses = classify(segs)
        assert len(pos) == len(ce.eot_positive_events), (cid, len(pos), len(ce.eot_positive_events))
        cons["EOT positives"] += len(pos)
        cons["pause candidates"] += len(pauses)
        for s, st, ns in pauses:
            why = cut_reason(s, st, ns, views)
            cons["pause " + (why or "kept")] += 1
            (gaps_dropped if why else gaps_kept).append(ns - st)
        cons["EOT negatives (scorer)"] += len(ce.eot_negative_spans)
        # Annotator side.
        for x in ANNOTATORS:
            aseg = {s: [(u, w) for u, w, _ in map_events(conv.annotations[(s, x)], TURN_CANONICAL)] for s in (1, 2)}
            apos, apauses = classify(aseg)
            ann[(x, "EOT positives")] += len(apos)
            for s, e, ns in apauses:
                ann[(x, "hold gaps")] += 1
                long_ = ns - e >= 0.3
                ann[(x, "hold gaps >= 0.3 s")] += long_
                if any(sp == s and abs(st - e) <= TOL for sp, st, _ in pauses):
                    k = "matched to a consensus pause"
                elif any(iv.speaker == s and iv.start - TOL <= e <= iv.end + TOL for iv in turn_excluded):
                    k = "in a disputed (excluded) region"
                elif any(sp == s and abs(t - e) <= TOL for sp, t in pos):
                    k = "consensus calls it a turn end"
                else:
                    k = "no consensus boundary nearby"
                ann[(x, k)] += 1
                ann[(x, k + " (>= 0.3 s)")] += long_
    print(f"# Hold accounting ({n_conv} conversations)\n\n## Consensus side\n")
    print("| quantity | count |\n|---|---|")
    for k in ("EOT positives", "pause candidates", "pause kept", "pause disputed region",
              "pause speaker's own non-turn sound", "pause other speaker's interruption", "EOT negatives (scorer)"):
        print(f"| {k} | {cons[k]} |")
    gk, gd = np.array(gaps_kept), np.array(gaps_dropped)
    print(f"\nKept pauses: median {np.median(gk):.2f} s, {np.mean(gk >= 0.3):.0%} >= 0.3 s, "
          f"{np.mean(gk < 0.1):.0%} < 0.1 s. Dropped pauses: median {np.median(gd) if len(gd) else float('nan'):.2f} s.")
    print("\n## Annotator side (each annotator's own segmentation, same rule)\n")
    keys = ["EOT positives", "hold gaps", "matched to a consensus pause", "in a disputed (excluded) region",
            "consensus calls it a turn end", "no consensus boundary nearby"]
    print("| quantity | " + " | ".join(ANNOTATORS) + " | of those >= 0.3 s (" + " / ".join(ANNOTATORS) + ") |")
    print("|---|" + "---|" * len(ANNOTATORS) + "---|")
    for k in keys:
        lk = "hold gaps >= 0.3 s" if k == "hold gaps" else k + " (>= 0.3 s)"
        right = " / ".join(str(ann[(x, lk)]) for x in ANNOTATORS) if k != "EOT positives" else ""
        print(f"| {k} | " + " | ".join(str(ann[(x, k)]) for x in ANNOTATORS) + f" | {right} |")


if __name__ == "__main__":
    main()
