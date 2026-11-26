"""Break down the misses and false positives of one EOT rule setting under TurnBench v1 scoring (development only).

    python diagnose_eot.py --dataset /path/to/turnbench --cache cache/ --setting '<json>'"""
import argparse
import json
from collections import Counter

import numpy as np

import common as C
from tbshortcuts import rules as RU
from tbshortcuts.vad import FRAME_S, binarise


def frac(act, a, b):
    i, j = max(0, int(a / FRAME_S)), max(0, int(b / FRAME_S))
    return float(np.mean(act[i:j])) if j > i else 0.0


def last_offset(act, t):
    """Time of S's last active->inactive transition at or before t (None if S is active at t)."""
    k = min(len(act) - 1, int(t / FRAME_S))
    if act[k]:
        return None
    while k > 0 and not act[k - 1]:
        k -= 1
    return k * FRAME_S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--setting", required=True)
    a = ap.parse_args()
    st = json.loads(a.setting)
    v = st["vad"]
    gold = C.load_gold(a.dataset)
    TR = ("timeout_s", "other_s", "fallback_s", "overlap_s")
    trig = {k: {**st, "eot": {**st["eot"], **{o: None for o in TR if o != k}}}
            for k in TR if st["eot"].get(k) is not None}
    miss, fps, hit_by = Counter(), Counter(), Counter()
    miss_gap, fp_len = [], []
    for cid, g in gold.items():
        dur, p = C.load_probs(a.cache, cid)
        act = {s: binarise(p[s], v["on"], v["off"], v["hangover_s"], v["min_speech_s"]) for s in (1, 2)}
        allp = RU.eot_events_from_probs(p, st)
        per = {k: RU.eot_events_from_probs(p, c) for k, c in trig.items()}
        pos = sorted(g["eot"]["pos"], key=lambda x: x[1])
        for i, (s, t) in enumerate(pos):
            nxt = min((u for s2, u in pos[i + 1:] if s2 == s), default=np.inf)
            lo, hi = t - 0.25, min(t + 3.0, nxt)
            inwin = [u for u in allp[s] if lo <= u <= hi]
            if inwin:
                first = min(inwin)
                hit_by[next(k for k in per if any(abs(u - first) < 1e-9 for u in per[k][s]))] += 1
                continue
            x = 3 - s
            off = last_offset(act[s], t)
            if frac(act[s], t, min(hi, t + 1.0)) > 0.5 or off is None:
                if frac(act[x], t, t + 1.0) > 0.5:
                    reason = "S still active by VAD at t, X active (overlap)"
                else:
                    reason = "S still active by VAD at t, X silent"
            elif any(lo - 3.0 <= u < lo for u in allp[s]):
                reason = "fired before the window, nothing left in it"
            elif hi - t < 1.0:
                reason = "window cut short by S's next positive"
            else:
                reason = "episode open, no trigger reached in window"
            miss[reason] += 1
            miss_gap.append(hi - t)
        for s, lo, hi in g["eot"]["neg"]:
            us = [u for u in allp[s] if lo - 0.25 <= u <= hi]
            if not us:
                continue
            first = min(us)
            k = next((k for k in per if any(abs(u - first) < 1e-9 for u in per[k][s])), "?")
            fps[k] += 1
            fp_len.append(hi - lo)
    n_miss = sum(miss.values())
    print(f"hits by first trigger: {dict(hit_by)}")
    print(f"misses: {n_miss}")
    for r, c in miss.most_common():
        print(f"  {c:4d}  {r}")
    print(f"false positives: {sum(fps.values())} by trigger {dict(fps)}; span length median "
          f"{np.median(fp_len):.2f} s, share < 1 s {np.mean(np.array(fp_len) < 1):.2f}")


if __name__ == "__main__":
    main()
