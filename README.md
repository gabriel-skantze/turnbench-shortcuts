# TurnBench shortcuts

Code for the paper "TurnBench (v1) Can Be Solved Without Predicting Turn-Taking: Lessons for Turn-Taking Benchmarks" (Gabriel Skantze, 2026).

This repository contains:
- the reactive voice-activity rules;
- the sweeps that score them under TurnBench's scoring and a stricter variant;
- the decision-point evaluation proposed in the paper.

Everything runs on the TurnBench development set, using
- TurnBench's own data loader and scorer ([SesameAILabs/turnbench](https://github.com/SesameAILabs/turnbench), commit 38a6f87);
- Silero VAD v5 ([snakers4/silero-vad](https://github.com/snakers4/silero-vad));
- the VAP baseline probabilities published by the TurnBench authors (HF `freemanjiang/turnbench-baseline-probs`, revision e3cd4ca).

## Layout

| path | contents |
|---|---|
| `tbshortcuts/` | the package: Silero VAD probabilities and causal binarisation (`vad.py`), end-of-turn and interruption rules with an optional VAP trigger (`rules.py`), random settings (`sample.py`) |
| `tests/` | unit tests for the package (numpy only) |
| `SPEC.md` | the specification the package was written from, with three addenda (overlap trigger and listener VAD; re-arming; floor hold) added after a first sweep on the development set |
| `results-floorhold/` | the summaries behind Table 1, the stricter variant, the voice-activity gate and Table 3 (10,000 random settings per family), and the trigger breakdown of the best end-of-turn rules |
| `results-decision/` | the output of `decision_table.py` (Table 2) |
| `scripts/` | the experiments (below) |

## Scripts and paper sections

| script | paper |
|---|---|
| `common.py` | loads the gold annotations, the cached VAD probabilities and the VAP probabilities (`python common.py vap_probs/` downloads them) |
| `vad_cache.py` | caches the Silero probabilities per channel (Sec. 4) |
| `sweep.py` | scores every rule and VAP setting under the original scoring (v1) and the stricter variant (v2) (Sec. 4 and 5) |
| `analyse.py` | Table 1 |
| `diagnose_eot.py` | which trigger first detects each turn end, and why the rest are missed (Appendix A) |
| `analyse_v2.py` | the variant's scores (Sec. 5) |
| `score_v2.py` | the stricter variant's gold and scorer (Sec. 5) |
| `gate_v2.py` | the voice-activity gate on the variant (Sec. 5) |
| `contamination.py` | the cue asymmetry (Table 3, Appendix B) |
| `decision_points.py` | end-of-turn decision points scored with VAP: `--labels tb_silent --min-gap 0.2` gives the items of Sec. 6; `tb` and `silence` give the selection checks |
| `int_decision_points.py` | interruption decision points (Sec. 6) |
| `decision_table.py` | Table 2: held-out AUC of VAP, voice-activity baselines and a no-model cue at +0, +200 and +500 ms |
| `vad_baseline.py` | a logistic model on voice-activity features at the decision points, compared with VAP (`--ablate` for feature subsets per speaker; Sec. 6) |
| `hold_accounting.py`, `boundaries.py`, `compare_sets.py` | how TurnBench derives its end-of-turn negatives (Appendix C) |

## Running

```bash
pip install -e ".[vad]" "turnbench @ git+https://github.com/SesameAILabs/turnbench@38a6f87"
cd scripts
python common.py vap_probs/
python vad_cache.py --dataset /path/to/turnbench --out cache/
python sweep.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/ --out results --n-random 10000 --workers 32
python analyse.py results-v1.jsonl > summary-v1.md
python analyse_v2.py results-v2.jsonl > summary-v2.md
python decision_table.py --dataset /path/to/turnbench --cache cache/ --vap vap_probs/ > decision-table.md
```

The TurnBench datasets are gated on Hugging Face. You need access and a token to run these steps.

## Licence

MIT.
