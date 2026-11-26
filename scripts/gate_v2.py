"""Does restricting VAP's end-of-turn fires to mutual silence help under the proposed v2 scoring?

    python gate_v2.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/

Fires are TurnBench's threshold-crossing rule on 1 - p_now[S], kept only where the condition holds in the 32 ms chunk
that ends at or before the fire (causal). Conditions: none, S silent, both speakers silent (Silero VAD probability < 0.5, from vad_cache.py)."""
import argparse
from pathlib import Path

import numpy as np
from turnbench.sweep import commit_events

import common as C
import score_v2 as V2

CHUNK_S = 512 / 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vap", required=True)
    a = ap.parse_args()
    gold = C.load_gold2(a.dataset)
    data = {}
    for cid in gold:
        dur, vad = C.load_probs(a.cache, cid)
        v = C.load_vap(a.vap, cid)
        data[cid] = (dur, vad, (v[1], v[2]))
    print("| condition | theta | latency-weighted recall | recall | premature | pause FPR | mid-sentence | p50 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for cond in ("any", "S silent", "both silent"):
        best = None
        for theta in np.round(np.arange(0.5, 0.991, 0.01), 2):
            tot = {"n": 0, "credit": 0.0, "hit": 0, "premature": 0, "fp": 0, "tn": 0, "mid_n": 0, "mid_fire": 0}
            lat = []
            for cid, g in gold.items():
                dur, vad, ps = data[cid]
                n = int(np.floor(dur * 50 + 1e-9))
                pred = {}
                for s, p in zip((1, 2), ps):
                    ts = [t for t in commit_events((1.0 - p[:n]).tolist(), 50.0, float(theta)) if t <= dur]
                    keep = []
                    for t in ts:
                        k = int(np.floor(t / CHUNK_S + 1e-9)) - 1
                        if k < 0 or k >= len(vad[s]):
                            continue
                        s_quiet = vad[s][k] < 0.5
                        o_quiet = vad[3 - s][k] < 0.5
                        if cond == "any" or (cond == "S silent" and s_quiet) or (cond == "both silent" and s_quiet and o_quiet):
                            keep.append(t)
                    pred[s] = keep
                r = V2.score_eot(g, pred)
                for k2 in tot:
                    tot[k2] += r[k2]
                lat += r["lat"]
            s_ = {"lwr": tot["credit"] / tot["n"], "rec": tot["hit"] / tot["n"], "prem": tot["premature"] / tot["n"],
                  "fpr": tot["fp"] / (tot["fp"] + tot["tn"]), "mid": tot["mid_fire"] / tot["mid_n"],
                  "p50": float(np.median(lat)) if lat else float("nan"), "theta": float(theta)}
            if s_["fpr"] <= 0.15 and s_["mid"] <= 0.30 and (best is None or s_["lwr"] > best["lwr"]):
                best = s_
        b = best
        print(f"| {cond} | {b['theta']:.2f} | {b['lwr']:.3f} | {b['rec']:.3f} | {b['prem']:.3f} | {b['fpr']:.3f} | {b['mid']:.3f} | {b['p50']:.0f} |", flush=True)


if __name__ == "__main__":
    main()
