"""Cache Silero VAD v5 probabilities per channel for every conversation of a TurnBench split.

    python vad_cache.py --dataset /path/to/turnbench --out cache/ [--workers 16]

Writes cache/<conversation_id>.npz with p_1, p_2 (one probability per 32 ms frame) and duration_s."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from tbshortcuts.vad import silero_probs


def job(cid: str, chans: dict, duration_s: float, out: str) -> str:
    import torch

    torch.set_num_threads(1)
    p = {s: silero_probs(np.asarray(x, np.float32), sr) for s, (x, sr) in chans.items()}
    n = min(len(v) for v in p.values())
    np.savez(Path(out) / f"{cid}.npz", duration_s=duration_s, p_1=p[1][:n], p_2=p[2][:n])
    return cid


def main() -> None:
    from turnbench.data import conversation, conversation_ids, resolve_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = resolve_dataset(a.dataset)
    ids = [c for c in conversation_ids(ds) if not (out / f"{c}.npz").exists()]
    print(f"{len(ids)} conversations to do", flush=True)
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        pending = set()
        for cid in ids:
            conv = conversation(ds, cid)
            pending.add(ex.submit(job, cid, {s: conv.audio(s) for s in (1, 2)}, conv.duration_s, str(out)))
            del conv
            while len(pending) >= 2 * a.workers:  # bound the audio held in memory
                f = next(as_completed(pending))
                pending.discard(f)
                done += 1
                print(f"{done}/{len(ids)} {f.result()} {time.time() - t0:.0f} s", flush=True)
        for f in as_completed(pending):
            done += 1
            print(f"{done}/{len(ids)} {f.result()} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
