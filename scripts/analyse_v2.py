"""Summarise the v2 counts written by sweep.py: best setting per family under the proposed v2 rules, and split-half held-out estimates.

    python analyse_v2.py results.jsonl [--splits 200] > summary_v2.md

Selection: highest latency-weighted recall among settings within the ceilings (EOT: pause FPR <= 0.15 and mid-sentence
fire rate <= 0.30; INT: backchannel FPR <= 0.15)."""
import argparse
import json
import random

import numpy as np

KEYS = {"eot": ("n", "credit", "hit", "premature", "fp", "tn", "mid_n", "mid_fire"),
        "int": ("n", "credit", "hit", "fp", "tn", "qfp", "qtn")}
POOLS = {
    "rules (no model)": ("random", "timeout", "duration"),
    "VAP alone (threshold rule)": ("vap_alone",),
    "VAP first crossing after offset/onset": ("vap_trigger_only",),
    "rules + VAP": ("vap+random", "vap_trigger_only"),
}


def agg(task, per, cids):
    t = {k: 0 for k in KEYS[task]}
    lat = []
    for c in cids:
        for k in KEYS[task]:
            t[k] += per[c][k]
        lat += per[c]["lat"]
    n = max(1, t["n"])
    s = {"lwr": t["credit"] / n, "rec": t["hit"] / n, "fpr": t["fp"] / max(1, t["fp"] + t["tn"]),
         "p50": float(np.median(lat)) if lat else float("nan"), "p90": float(np.percentile(lat, 90)) if lat else float("nan"),
         "n": t["n"]}
    if task == "eot":
        s["prem"] = t["premature"] / n
        s["mid"] = t["mid_fire"] / max(1, t["mid_n"])
    else:
        s["quiet"] = t["qfp"] / max(1, t["qfp"] + t["qtn"])
    return s


def ok(task, s, fpr_max):
    return s["fpr"] <= fpr_max and (task == "int" or s["mid"] <= 0.30)


def pick(task, rows, cids, fpr_max=0.15):
    best, bs = None, None
    for r in rows:
        s = agg(task, r["per"], cids)
        if ok(task, s, fpr_max) and (bs is None or s["lwr"] > bs["lwr"]):
            best, bs = r, s
    return best, bs


def fmt(task, s):
    if s is None:
        return "none qualifies |" + " |" * (6 if task == "eot" else 5)
    extra = f"{s['prem']:.3f} | {s['mid']:.3f}" if task == "eot" else f"{s['quiet']:.3f}"
    return f"{s['lwr']:.3f} | {s['rec']:.3f} | {s['fpr']:.3f} | {s['p50']:.0f} | {s['p90']:.0f} | {extra} |"


def head(task):
    extra = "premature share | mid-sentence rate" if task == "eot" else "quiet-floor FP rate"
    return (f"| latency-weighted recall | recall | FPR | p50 ms | p90 ms | {extra} |",
            "|---|---|---|---|---|---|" + ("---|" if task == "eot" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.results)]
    cids = sorted(rows[0]["per"])
    print(f"# Proposed TurnBench v2 scoring on dev\n\n{len(cids)} conversations, {len(rows)} settings.\n")
    for task in ("eot", "int"):
        tr = [r for r in rows if r["task"] == task]
        n = agg(task, tr[0]["per"], cids)["n"]
        h1, h2 = head(task)
        print(f"## {task.upper()} ({n} scored events)\n\n### Best per family, in-sample (FPR <= 0.15)\n")
        print("| family " + h1 + "\n|---" + h2)
        for fam in sorted({r["family"] for r in tr}):
            _r, s = pick(task, [r for r in tr if r["family"] == fam], cids)
            print(f"| {fam} | " + fmt(task, s))
        for budget in (0.15, 0.08):
            print(f"\n### Split-half held-out, FPR budget {budget} ({a.splits} random 19/19 splits)\n")
            print("| pool " + h1 + " share within ceilings |\n|---" + h2 + "---|")
            for pname, fams in POOLS.items():
                pool = [r for r in tr if r["family"] in fams]
                rng = random.Random(1)
                res, okc = [], 0
                for _ in range(a.splits):
                    sh = cids[:]
                    rng.shuffle(sh)
                    A_, B_ = sh[:19], sh[19:]
                    r, _s = pick(task, pool, A_, budget)
                    if r is not None:
                        s = agg(task, r["per"], B_)
                        res.append(s)
                        okc += ok(task, s, budget)
                if not res:
                    print(f"| {pname} | none qualifies |")
                    continue
                m = {k: float(np.nanmean([s[k] for s in res])) for k in res[0]}
                print(f"| {pname} | " + fmt(task, m) + f" {okc / len(res):.2f} |")
        print("\n### Chosen in-sample settings\n")
        for pname, fams in POOLS.items():
            r, s = pick(task, [r for r in tr if r["family"] in fams], cids)
            if r is not None:
                keys = [k for k in ("theta", "vad", task) if k in r["setting"]]
                print(f"- {pname} ({r['family']}): `{json.dumps({k: r['setting'][k] for k in keys})}`")
        print()


if __name__ == "__main__":
    main()
