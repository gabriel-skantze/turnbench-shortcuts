"""Score rule and VAP settings on a TurnBench split under the original scoring (v1) and the stricter variant (v2).

    python sweep.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/ --out results \
        [--n-random 2000] [--workers 32] [--limit N]

Writes results-v1.jsonl and results-v2.jsonl, one line per (family, task, setting) with per-conversation counts.

Families
- timeout (EOT): a single silence timeout, 0.1-3.0 s, with Silero's default voice-activity post-processing.
- duration (INT): a single listener-duration threshold, 0.1-2.0 s, same voice activity.
- random: random settings of the full rule set (tbshortcuts.sample), no model.
- vap_alone: TurnBench's own threshold-crossing commit rule on the VAP baseline's p_now (the published baseline).
- vap_trigger_only: the first VAP threshold crossing after each offset (EOT) or onset (INT), no other rule.
- vap+random: random rule settings plus a random VAP trigger.
No setting in any family is chosen on the development data, so split-half selection gives clean held-out estimates."""
import argparse
import json
import multiprocessing as mp
import random
import time

import numpy as np

import common as C
from tbshortcuts import rules as RU
from tbshortcuts import sample as SA
from tbshortcuts.vad import binarise

G: dict = {}


def init(cache: str, vap: str, gold1: dict, gold2: dict) -> None:
    G["gold1"], G["gold2"] = gold1, gold2
    G["dur"], G["p"], G["vap"] = {}, {}, {}
    for cid in gold1:
        G["dur"][cid], G["p"][cid] = C.load_probs(cache, cid)
        G["vap"][cid] = C.load_vap(vap, cid)


def predict(family: str, task: str, setting: dict, cid: str) -> dict:
    dur = G["dur"][cid]
    if family == "vap_alone":
        from turnbench.sweep import commit_events

        n = int(np.floor(dur * C.VAP_HZ + 1e-9))
        pred = {}
        for s in (1, 2):
            p = G["vap"][cid][s][:n]
            q = (1.0 - p) if task == "eot" else p
            pred[s] = [t for t in commit_events(q.tolist(), C.VAP_HZ, setting["theta"]) if t <= dur]
        return pred
    vap = G["vap"][cid] if family.startswith("vap") else None
    if task == "eot":
        ev = RU.eot_events_from_probs(G["p"][cid], setting, vap)
    else:
        v = setting["vad"]
        act = {s: binarise(G["p"][cid][s], v["on"], v["off"], v["hangover_s"], v["min_speech_s"]) for s in (1, 2)}
        ev = RU.int_events(act, setting, vap)
    return {s: sorted(t for t in ev[s] if t <= dur) for s in (1, 2)}


def evaluate(item: tuple) -> tuple[dict, dict]:
    from turnbench.gold import AnchorEvent, Interval
    from turnbench.score import score_task

    import score_v2 as V2

    family, task, setting = item
    per1, per2 = {}, {}
    for cid, g in G["gold1"].items():
        pred = predict(family, task, setting, cid)
        sc = score_task([AnchorEvent(*x) for x in g[task]["pos"]], [Interval(*x) for x in g[task]["neg"]], pred,
                        [Interval(*x) for x in g[task]["exc"]])
        per1[cid] = [sc.tp, sc.fn, sc.fp, sc.tn, len(pred[1]) + len(pred[2]), [round(x) for x in sc.latencies_ms]]
        g2 = G["gold2"][cid]
        per2[cid] = V2.score_eot(g2, pred) if task == "eot" else V2.score_int(g2, pred)
    head = {"family": family, "task": task, "setting": setting}
    return {**head, "per": per1}, {**head, "per": per2}


def items(n_random: int, seed: int) -> list:
    out = []
    for t in np.round(np.arange(0.1, 3.001, 0.1), 2):
        out.append(("timeout", "eot", {"vad": dict(C.DEFAULT_VAD), "eot": {
            "timeout_s": float(t), "other_s": None, "fallback_s": None, "resume_s": 0.1, "vap_eot": None}}))
    for t in np.round(np.arange(0.1, 2.001, 0.1), 2):
        out.append(("duration", "int", {"vad": dict(C.DEFAULT_VAD), "int": {
            "min_dur_s": float(t), "bridge_s": 0.0, "measure": "voiced", "floor_required": False, "hold_s": 0.0,
            "refractory_s": 0.0, "repeat_s": None, "vap_int": None}}))
    for th in np.round(np.arange(0.5, 0.991, 0.01), 2):
        for task in ("eot", "int"):
            out.append(("vap_alone", task, {"theta": float(th)}))
        out.append(("vap_trigger_only", "eot", {"vad": dict(C.DEFAULT_VAD), "eot": {
            "timeout_s": None, "other_s": None, "fallback_s": None, "resume_s": 0.1,
            "vap_eot": {"theta": float(th), "from_s": 0.0, "to_s": 1.5}}}))
        out.append(("vap_trigger_only", "int", {"vad": dict(C.DEFAULT_VAD), "int": {
            "min_dur_s": 30.0, "bridge_s": 0.0, "measure": "voiced", "floor_required": False, "hold_s": 0.0,
            "refractory_s": 0.0, "repeat_s": None,
            "vap_int": {"theta": float(th), "from_s": 0.0, "to_s": 0.5, "rules": False}}}))
    r = random.Random(seed)
    for _ in range(n_random):
        out.append(("random", "eot", SA.random_eot(r)))
        out.append(("random", "int", SA.random_int(r)))
    r = random.Random(seed + 7)
    for _ in range(n_random):
        out.append(("vap+random", "eot", SA.with_vap_eot(SA.random_eot(r), r)))
        out.append(("vap+random", "int", SA.with_vap_int(SA.random_int(r), r)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vap", required=True)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>-v1.jsonl and <out>-v2.jsonl")
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N settings (smoke test)")
    ap.add_argument("--families", default=None, help="comma-separated subset of families")
    a = ap.parse_args()
    t0 = time.time()
    gold1, gold2 = C.load_gold(a.dataset), C.load_gold2(a.dataset)
    work = items(a.n_random, a.seed)
    if a.families:
        keep = set(a.families.split(","))
        work = [w for w in work if w[0] in keep]
    work = work[: a.limit]
    print(f"{len(gold1)} conversations, {len(work)} settings, gold in {time.time() - t0:.0f} s", flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(a.cache, a.vap, gold1, gold2)) as pool, \
            open(f"{a.out}-v1.jsonl", "w") as f1, open(f"{a.out}-v2.jsonl", "w") as f2:
        for i, (r1, r2) in enumerate(pool.imap_unordered(evaluate, work, chunksize=1)):
            f1.write(json.dumps(r1) + "\n")
            f2.write(json.dumps(r2) + "\n")
            if i % 200 == 0:
                print(f"{i + 1}/{len(work)} {time.time() - t0:.0f} s", flush=True)
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
