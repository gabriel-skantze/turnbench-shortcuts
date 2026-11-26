"""VAD-only logistic baseline at the decision points (Table 3), compared with VAP on the same held-out halves.

    python vad_baseline.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/

Features at decision time T (anchor + d), from Silero speech probabilities of both speakers, using only frames known
at T (frame k is known at (k + 1) * FRAME_S): mean probability over the last 0.1, 0.25, 0.5, 1, 2 and 5 s, the
maximum over the last 0.25 and 0.5 s, and the latest frame; per role (EOT: the speaker who stopped and the other
speaker; INT: the listener and the speaker). A logistic regression (L2) is trained on 19 conversations and scored on
the other 19 (200 splits); reported: mean held-out AUC (5-95%) and balanced accuracy at the threshold that is best on
the training half. VAP is scored on the same test halves; "VAP + VAD" adds VAP's score as a feature.

With --binary, the probabilities are first binarised causally with Silero's default settings (on 0.5, off 0.35,
hangover 0.1 s, minimum speech 0.25 s), so the features only describe when each speaker was active."""
import argparse
import random

import numpy as np
from scipy.optimize import minimize
from turnbench.data import conversation, conversation_ids, resolve_dataset

import common as C
import decision_points as DP
import int_decision_points as IDP
from tbshortcuts.vad import FRAME_S, binarise

WINS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
MAXW = (0.25, 0.5)


def feats(p: np.ndarray, T: float) -> list:
    k = int(np.floor(T / FRAME_S + 1e-9))  # frames 0..k-1 are known at T
    k = max(0, min(k, len(p)))
    f = []
    for w in WINS:
        a = max(0, k - int(round(w / FRAME_S)))
        f.append(float(p[a:k].mean()) if k > a else 0.0)
    for w in MAXW:
        a = max(0, k - int(round(w / FRAME_S)))
        f.append(float(p[a:k].max()) if k > a else 0.0)
    f.append(float(p[k - 1]) if k > 0 else 0.0)
    return f


def fit(X, y, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]

    def loss(w):
        z = Z @ w
        l = np.logaddexp(0, z) - y * z
        g = Z.T @ (1 / (1 + np.exp(-z)) - y) / len(y)
        return l.mean() + 0.5 * lam * (w[:-1] @ w[:-1]), g + lam * np.r_[w[:-1], 0]

    w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xn: np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ w


def evaluate(rows, offsets, prefix, splits=200):
    print("| offset | items (pos/neg) | VAP AUC | VAD-only AUC | VAP + VAD AUC | VAP bal. acc. | VAD-only bal. acc. "
          "| VAP + VAD bal. acc. |")
    print("|---|---|---|---|---|---|---|---|")
    for d, sel in offsets:
        tag = f"{int(d * 1000)}"
        R = [r for r in rows if sel(r, d)]
        y = np.array([r["shift"] for r in R], float)
        cid = np.array([r["cid"] for r in R])
        X = np.array([r[f"f_{tag}"] for r in R])
        v = np.array([r[f"vap_{tag}"] for r in R])
        cids = sorted(set(cid))
        rng = random.Random(1)
        res = {"vap": [], "vad": [], "both": []}
        bac = {"vap": [], "vad": [], "both": []}
        for _ in range(splits):
            sh = cids[:]
            rng.shuffle(sh)
            A = np.isin(cid, sh[: len(sh) // 2])
            sc = {"vap": v, "vad": fit(X[A], y[A])(X), "both": fit(np.c_[X, v][A], y[A])(np.c_[X, v])}
            for k, s in sc.items():
                res[k].append(DP.auc(s[~A], y[~A]))
                _b, t, sg = DP.best_thr(s[A], y[A])
                bac[k].append(DP.bacc(s[~A], y[~A], t, sg)[0])
        m = lambda L: f"{np.mean(L):.3f} ({np.percentile(L, 5):.2f}-{np.percentile(L, 95):.2f})"
        print(f"| {prefix} +{tag} ms | {int(y.sum())}/{int(len(y) - y.sum())} | {m(res['vap'])} | {m(res['vad'])} "
              f"| {m(res['both'])} | {np.mean(bac['vap']):.3f} | {np.mean(bac['vad']):.3f} | {np.mean(bac['both']):.3f} |",
              flush=True)


# Feature indices per role block (9 per role): 0-5 means over WINS, 6-7 maxima over MAXW, 8 latest frame.
SHORT, HIST = [0, 1, 2, 6, 7, 8], [3, 4, 5]


def ablate(rows, offsets, roles, splits=200):
    """Held-out AUC of the VAD-only logistic model on feature subsets (role 0: first role, role 1: second)."""
    subsets = {f"{roles[0]} last 0.5 s": SHORT, f"{roles[0]} 1-5 s": HIST, f"{roles[0]} all": SHORT + HIST,
               f"{roles[1]} last 0.5 s": [9 + i for i in SHORT], f"{roles[1]} 1-5 s": [9 + i for i in HIST],
               f"{roles[1]} all": [9 + i for i in SHORT + HIST],
               "both last 0.5 s": SHORT + [9 + i for i in SHORT], "both 1-5 s": HIST + [9 + i for i in HIST],
               "both all": list(range(18))}
    print("| offset | " + " | ".join(subsets) + " |")
    print("|---" * (len(subsets) + 1) + "|")
    for d, sel in offsets:
        tag = f"{int(d * 1000)}"
        R = [r for r in rows if sel(r, d)]
        y = np.array([r["shift"] for r in R], float)
        cid = np.array([r["cid"] for r in R])
        X = np.array([r[f"f_{tag}"] for r in R])
        cids = sorted(set(cid))
        out = []
        for idx in subsets.values():
            rng, res = random.Random(1), []
            for _ in range(splits):
                sh = cids[:]
                rng.shuffle(sh)
                A = np.isin(cid, sh[: len(sh) // 2])
                res.append(DP.auc(fit(X[A][:, idx], y[A])(X[:, idx])[~A], y[~A]))
            out.append(f"{np.mean(res):.3f}")
        print(f"| +{tag} ms | " + " | ".join(out) + " |", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vap", required=True)
    ap.add_argument("--min-gap", type=float, default=0.2)
    ap.add_argument("--ablate", action="store_true", help="only the feature-subset ablation")
    ap.add_argument("--binary", action="store_true", help="binary voice activity instead of probabilities")
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    eot, intr = [], []
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        _dur, p = C.load_probs(a.cache, cid)
        if a.binary:
            p = {s: binarise(p[s], 0.5, 0.35, 0.1, 0.25).astype(float) for s in (1, 2)}
        vp = C.load_vap(a.vap, cid)
        for r in DP.points_tb_silent(conv, a.min_gap):
            s, ok = r["s"], True
            for d in DP.OFFSETS:
                T, tag = r["e"] + d, f"{int(d * 1000)}"
                i = int(np.floor(T * DP.FRAME_HZ + 1e-9)) - 1
                if i < 0 or i >= len(vp[s]):
                    ok = False
                    break
                r[f"vap_{tag}"] = 1.0 - float(vp[s][i])
                r[f"f_{tag}"] = feats(p[s], T) + feats(p[3 - s], T)
            if ok:
                r["cid"] = cid
                eot.append(r)
        for r in IDP.items(conv):
            x = r["x"]
            r["cid"] = cid
            for d in IDP.OFFSETS:
                T, tag = r["o"] + d, f"{int(d * 1000)}"
                i = int(np.floor(T * DP.FRAME_HZ + 1e-9)) - 1
                r[f"vap_{tag}"] = float(vp[x][i]) if 0 <= i < len(vp[x]) else float("nan")
                r[f"f_{tag}"] = feats(p[x], T) + feats(p[3 - x], T)
            intr.append(r)
    eot_off = [(d, lambda r, d: True) for d in DP.OFFSETS]
    int_off = [(d, lambda r, d: r["s_until"] >= d and r["x_until"] >= d and not np.isnan(r[f"vap_{int(d * 1000)}"]))
               for d in IDP.OFFSETS]
    if a.ablate:
        print(f"# VAD-only feature ablation ({'binary VAD' if a.binary else 'Silero probabilities'}): held-out AUC "
              "(dev, 200 19/19 splits)\n\n## EOT\n")
        ablate(eot, eot_off, ("S (stopped)", "other"))
        print("\n## INT\n")
        ablate(intr, int_off, ("listener X", "speaker S"))
        return
    kind = "binary VAD" if a.binary else "Silero probabilities"
    print(f"# VAD-only baseline ({kind}) at the decision points (dev, held-out over 200 19/19 splits)\n")
    print(f"## EOT (TurnBench labels in mutual silence, min gap {a.min_gap} s)\n")
    evaluate(eot, eot_off, "EOT")
    print("\n## INT (both speakers still vocal at o + d)\n")
    evaluate(intr, int_off, "INT")

if __name__ == "__main__":
    main()
