"""The decision-point table of the paper: held-out AUC of VAP, of VAD-only logistic baselines and of a no-model cue.

    python decision_table.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/

EOT items: TurnBench's labels in mutual silence (decision_points.points_tb_silent). +0 and +200 ms are scored on the
items silent for at least 0.2 s; +500 ms on the items silent for at least 0.5 s, so that no item is read after the
next vocal event. INT items: listener onsets during the other speaker's turn segment, kept at offset d only if both
speakers are still vocal at o + d (int_decision_points.items).

Every cell is the mean over 200 splits of the 38 dev conversations into 19 training and 19 test conversations (the
same splits for every row). Logistic models (vad_baseline.fit) are trained on the training half; the no-model cue
(EOT: duration of S's last segment; INT: time since the start of S's segment) takes the direction that is better on
the training half. The last row is VAP's balanced accuracy at the threshold that is best on the training half."""
import argparse
import random

import numpy as np
from turnbench.data import conversation, conversation_ids, resolve_dataset

import common as C
import decision_points as DP
import int_decision_points as IDP
from tbshortcuts.vad import binarise
from vad_baseline import SHORT, feats, fit

EOT_SETS = ((0.2, (0.0, 0.2)), (0.5, (0.5,)))  # (minimum mutual silence, offsets scored on that item set)
INT_OFFSETS = (0.0, 0.2, 0.5)
BOTH = lambda idx: idx + [9 + i for i in idx]
SUBSETS = {"last 0.5 s": BOTH(SHORT), "last 5 s": list(range(18))}  # without and with the 1-5 s history


def frame(T):
    return int(np.floor(T * DP.FRAME_HZ + 1e-9)) - 1


def cell(R, tag, splits=200):
    y = np.array([r["shift"] for r in R], float)
    cid = np.array([r["cid"] for r in R])
    v = np.array([r[f"vap_{tag}"] for r in R])
    base = np.array([r["base"] for r in R])
    X = {k: np.array([r[f"{k}_{tag}"] for r in R]) for k in ("prob", "bin")}
    cids = sorted(set(cid))
    rng = random.Random(1)
    rows = {}
    add = lambda k, x: rows.setdefault(k, []).append(x)
    for _ in range(splits):
        sh = cids[:]
        rng.shuffle(sh)
        A = np.isin(cid, sh[: len(sh) // 2])
        sg = 1 if DP.auc(base[A], y[A]) >= 0.5 else -1
        add("no model", DP.auc(sg * base[~A], y[~A]))
        for kind, name in (("bin", "Binary VAD"), ("prob", "Probabilistic VAD")):
            for sub, idx in SUBSETS.items():
                add(f"{name}, {sub}", DP.auc(fit(X[kind][A][:, idx], y[A])(X[kind][:, idx])[~A], y[~A]))
        add("VAP", DP.auc(v[~A], y[~A]))
        Z = np.c_[X["prob"], v]
        add("VAP + probabilistic VAD, last 5 s", DP.auc(fit(Z[A], y[A])(Z)[~A], y[~A]))
        _b, t, s = DP.best_thr(v[A], y[A])
        add("VAP, balanced accuracy", DP.bacc(v[~A], y[~A], t, s)[0])
    out = {k: float(np.mean(x)) for k, x in rows.items()}
    out["items"] = f"{int(y.sum())}/{int(len(y) - y.sum())}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vap", required=True)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    eot = {g: [] for g, _ in EOT_SETS}
    intr = []
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        _dur, p = C.load_probs(a.cache, cid)
        pb = {s: binarise(p[s], 0.5, 0.35, 0.1, 0.25).astype(float) for s in (1, 2)}
        vp = C.load_vap(a.vap, cid)
        for g, offs in EOT_SETS:
            for r in DP.points_tb_silent(conv, g):
                s = r["s"]
                if not all(0 <= frame(r["e"] + d) < len(vp[s]) for d in (0.0, 0.1, 0.2) + offs):
                    continue
                for d in offs:
                    T, tag = r["e"] + d, int(d * 1000)
                    r[f"vap_{tag}"] = 1.0 - float(vp[s][frame(T)])
                    r[f"prob_{tag}"] = feats(p[s], T) + feats(p[3 - s], T)
                    r[f"bin_{tag}"] = feats(pb[s], T) + feats(pb[3 - s], T)
                r["cid"], r["base"] = cid, r["seg_dur"]
                eot[g].append(r)
        for r in IDP.items(conv):
            x = r["x"]
            r["cid"], r["base"] = cid, r["s_elapsed"]
            for d in INT_OFFSETS:
                T, tag = r["o"] + d, int(d * 1000)
                i = frame(T)
                r[f"vap_{tag}"] = float(vp[x][i]) if 0 <= i < len(vp[x]) else float("nan")
                r[f"prob_{tag}"] = feats(p[x], T) + feats(p[3 - x], T)
                r[f"bin_{tag}"] = feats(pb[x], T) + feats(pb[3 - x], T)
            intr.append(r)
    cols = []
    for g, offs in EOT_SETS:
        for d in offs:
            cols.append((f"EOT +{int(d * 1000)} (silence >= {g} s)", cell(eot[g], int(d * 1000))))
    for d in INT_OFFSETS:
        tag = int(d * 1000)
        R = [r for r in intr if r["s_until"] >= d and r["x_until"] >= d and not np.isnan(r[f"vap_{tag}"])]
        cols.append((f"INT +{tag}", cell(R, tag)))
    keys = ["items"] + [k for k in cols[0][1] if k != "items"]
    print("# Decision-point table (dev; held-out over 200 19/19 splits)\n")
    print("| | " + " | ".join(c for c, _ in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for k in keys:
        print(f"| {k} | " + " | ".join(str(c[k]) if k == "items" else f"{c[k]:.3f}" for _, c in cols) + " |")


if __name__ == "__main__":
    main()
