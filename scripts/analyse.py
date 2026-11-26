"""Summarise sweep.py's v1 results (Table 1): single-parameter baselines, best setting per family, and pools selected
in-sample and on held-out conversations.

    python analyse.py results-v1.jsonl [--splits 200] > summary-v1.md

Selection rule (TurnBench-style): highest recall among settings whose false-positive rate is at most a budget.
Split-half: pick on a random half of the conversations (19), score on the other half, repeat."""
import argparse
import json
import random

import numpy as np

POOLS = {"rules": ("random",), "VAP alone": ("vap_alone",), "VAP + rules": ("vap+random",),
         "silence timeout / listener duration": ("timeout", "duration")}
BUDGETS = (0.15, 0.08)


def agg(per: dict, cids) -> dict:
    tp = fn = fp = tn = npred = 0
    lat: list = []
    for c in cids:
        a, b, c_, d, n, l = per[c]
        tp, fn, fp, tn, npred = tp + a, fn + b, fp + c_, tn + d, npred + n
        lat += l
    p50, p90 = (float(np.percentile(lat, 50)), float(np.percentile(lat, 90))) if lat else (np.nan, np.nan)
    return {"recall": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn), "p50": p50, "p90": p90,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn, "npred": npred, "prec": tp / max(1, npred)}


def pick(rows, cids, fpr_max, p50_max=None):
    best, bs = None, None
    for r in rows:
        s = agg(r["per"], cids)
        if s["fpr"] <= fpr_max and (p50_max is None or s["p50"] <= p50_max):
            if bs is None or (s["recall"], -s["p50"]) > (bs["recall"], -bs["p50"]):
                best, bs = r, s
    return best, bs


def fmt(s) -> str:
    return (f" | {s['recall']:.3f} | {s['fpr']:.3f} | {s['p50']:.0f} | {s['p90']:.0f} | {s['prec']:.2f} "
            f"| {s['tp']}/{s['tp'] + s['fn']} | {s['fp']}/{s['fp'] + s['tn']}")


HEAD = "| recall | FP rate | p50 ms | p90 ms | hits/prediction | TP/positives | FP/negatives |"
SEP = "|---|---|---|---|---|---|---|"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.results)]
    cids = sorted(rows[0]["per"])
    print(f"# TurnBench v1 scoring, dev\n\n{len(cids)} conversations, {len(rows)} settings.\n")
    for task in ("eot", "int"):
        tr = [r for r in rows if r["task"] == task]
        print(f"## {task.upper()}\n")
        fam = "timeout" if task == "eot" else "duration"
        key = "timeout_s" if task == "eot" else "min_dur_s"
        print(f"### Single rule: {fam} (in-sample)\n\n| value " + HEAD + "\n|---" + SEP)
        for r in sorted((r for r in tr if r["family"] == fam), key=lambda r: r["setting"][task][key]):
            print(f"| {r['setting'][task][key]:.1f} s" + fmt(agg(r["per"], cids)) + " |")
        print("\n### Best per family (in-sample)\n\n| family | budget " + HEAD + "\n|---|---" + SEP)
        for f_ in sorted({r["family"] for r in tr}):
            for b in BUDGETS:
                _r, s = pick([r for r in tr if r["family"] == f_], cids, b)
                print(f"| {f_} | FPR<={b}" + (fmt(s) if s else " | none qualifies | | | | | |") + " |")
        print(f"\n### Pools, in-sample and split-half held-out ({a.splits} random 19/19 splits)\n")
        print("| pool | budget | in-sample recall | in-sample FPR | in-sample p50 | in-sample hits/pred "
              "| held-out recall | recall 5-95% | held-out FPR | share within budget | p50 ms | p90 ms | hits/pred |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, fams in POOLS.items():
            pool = [r for r in tr if r["family"] in fams]
            if not pool:
                continue
            for b in BUDGETS:
                _r, s0 = pick(pool, cids, b)
                ins = (f"{s0['recall']:.3f} | {s0['fpr']:.3f} | {s0['p50']:.0f} | {s0['prec']:.2f}" if s0
                       else "none | | |")
                rng = random.Random(1)
                res, ok = [], 0
                for _ in range(a.splits):
                    sh = cids[:]
                    rng.shuffle(sh)
                    r, _s = pick(pool, sh[: len(sh) // 2], b)
                    if r is not None:
                        s = agg(r["per"], sh[len(sh) // 2:])
                        res.append(s)
                        ok += s["fpr"] <= b
                if not res:
                    print(f"| {name} | {b} | {ins} | none qualifies | | | | | | |")
                    continue
                rec = [s["recall"] for s in res]
                lo, hi = np.percentile(rec, [5, 95])
                m = lambda k: float(np.nanmean([s[k] for s in res]))
                print(f"| {name} | {b} | {ins} | {np.mean(rec):.3f} | {lo:.3f}-{hi:.3f} | {m('fpr'):.3f} "
                      f"| {ok / len(res):.2f} | {m('p50'):.0f} | {m('p90'):.0f} | {m('prec'):.2f} |")
        print("\n### Chosen in-sample settings (FPR <= 0.15)\n")
        for name, fams in POOLS.items():
            r, _s = pick([r for r in tr if r["family"] in fams], cids, 0.15)
            if r is not None:
                print(f"- {name} ({r['family']}): `{json.dumps(r['setting'])}`")
        print()


if __name__ == "__main__":
    main()
