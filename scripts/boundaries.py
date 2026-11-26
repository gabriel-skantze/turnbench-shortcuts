"""Were annotators given pre-segmented speech? Compare raw segment boundaries across the three annotators.

    python boundaries.py --dataset /path/to/parquet/shards

For each annotator's segment (all labels), find the nearest boundary of the same speaker in each other annotator's
track and report how often it is identical (to 1 ms) or within 20 / 100 / 200 ms. Also prints a sample."""
import argparse
from collections import Counter

import numpy as np
from turnbench.data import conversation, conversation_ids, resolve_dataset

ANN = ("a", "b", "c")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = resolve_dataset(a.dataset, skip_audio=True)
    d = {"start": [], "end": []}
    n = Counter()
    sample = None
    labels = Counter()
    for cid in conversation_ids(ds):
        conv = conversation(ds, cid)
        for s in (1, 2):
            tr = {x: conv.annotations[(s, x)] for x in ANN}
            for x in ANN:
                n[x] += len(tr[x])
                labels.update(ev[2] for ev in tr[x])
            if sample is None:
                sample = {x: [(round(ev[0], 3), round(ev[1], 3), ev[2]) for ev in tr[x][:6]] for x in ANN}
            for i, x in enumerate(ANN):
                for y in ANN[i + 1:]:
                    for k, key in ((0, "start"), (1, "end")):
                        other = np.array(sorted(ev[k] for ev in tr[y]))
                        if not len(other):
                            continue
                        for ev in tr[x]:
                            j = np.searchsorted(other, ev[k])
                            cand = other[max(0, j - 1): j + 1]
                            d[key].append(float(np.min(np.abs(cand - ev[k]))))
    print("segments per annotator:", dict(n))
    print("labels:", labels.most_common(20))
    for key, v in d.items():
        v = np.array(v)
        print(f"{key}: identical (<1 ms) {np.mean(v < 0.001):.2f}, <20 ms {np.mean(v < 0.02):.2f}, "
              f"<100 ms {np.mean(v < 0.1):.2f}, <200 ms {np.mean(v < 0.2):.2f}, median {np.median(v) * 1000:.0f} ms")
    print("\nfirst segments of one speaker, per annotator:")
    for x in ANN:
        print(x, sample[x])


if __name__ == "__main__":
    main()
