"""Shared loading for the sweep scripts: TurnBench gold, cached Silero probabilities and the VAP baseline's p_now."""
from pathlib import Path

import numpy as np

VAP_REPO = "freemanjiang/turnbench-baseline-probs"
VAP_REVISION = "e3cd4ca"
VAP_HZ = 50.0

# Silero VAD's own default post-processing (threshold 0.5, neg_threshold 0.35, 100 ms min silence, 250 ms min speech),
# used for the single-parameter baselines so that they have no tuned voice-activity settings.
DEFAULT_VAD = {"on": 0.5, "off": 0.35, "hangover_s": 0.1, "min_speech_s": 0.25}


def load_gold(dataset: str) -> dict:
    """TurnBench v1 gold per conversation: EOT/INT positives, negative spans and excluded regions."""
    from turnbench.data import conversation, conversation_ids, resolve_dataset
    from turnbench.gold import events_for_conversation

    ds = resolve_dataset(dataset, skip_audio=True)
    gold = {}
    for cid in conversation_ids(ds):
        e = events_for_conversation(conversation(ds, cid))
        iv = lambda xs: [(x.speaker, x.start, x.end) for x in xs]
        gold[cid] = {
            "eot": {"pos": [(x.speaker, x.time_s) for x in e.eot_positive_events], "neg": iv(e.eot_negative_spans),
                    "exc": iv(e.eot_excluded)},
            "int": {"pos": [(x.speaker, x.time_s) for x in e.int_positive_events], "neg": iv(e.int_negative_spans),
                    "exc": iv(e.int_excluded)},
        }
    return gold


def load_gold2(dataset: str) -> dict:
    """Gold for the stricter event-based variant (score_v2.py)."""
    from turnbench.data import conversation, conversation_ids, resolve_dataset

    import score_v2 as V2

    ds = resolve_dataset(dataset, skip_audio=True)
    return {cid: V2.gold_v2(conversation(ds, cid)) for cid in conversation_ids(ds)}


def load_probs(cache: str, cid: str) -> tuple[float, dict]:
    z = np.load(Path(cache) / f"{cid}.npz")
    return float(z["duration_s"]), {1: z["p_1"], 2: z["p_2"]}


def load_vap(vap: str, cid: str) -> dict:
    z = np.load(Path(vap) / f"{cid}.npz")
    return {1: z["p1"], 2: z["p2"]}


def fetch_vap(out: Path) -> None:
    """Download the VAP baseline's dev p_now (published by the TurnBench authors) and store it per conversation."""
    import json

    from huggingface_hub import hf_hub_download, list_repo_files

    names = [n for n in list_repo_files(VAP_REPO, repo_type="dataset", revision=VAP_REVISION)
             if n.startswith("vap/") and "probs" in n and "test" not in n and "-probs" not in n]
    path = hf_hub_download(VAP_REPO, [n for n in names if n.endswith("probs-int.json")][0], repo_type="dataset",
                           revision=VAP_REVISION)
    d = json.loads(Path(path).read_text())
    assert d["frame_rate_hz"] == VAP_HZ and d["task"] == "int", (d["frame_rate_hz"], d["task"])
    out.mkdir(parents=True, exist_ok=True)
    for c in d["probs"]:
        np.savez(out / f"{c['conversation_id']}.npz", p1=np.asarray(c["speaker_1"]["prob"], np.float32),
                 p2=np.asarray(c["speaker_2"]["prob"], np.float32))


if __name__ == "__main__":
    import sys

    fetch_vap(Path(sys.argv[1]))
