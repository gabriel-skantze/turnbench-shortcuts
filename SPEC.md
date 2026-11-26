# Spec: reactive voice-activity rules for TurnBench (clean-room)

Goal: a small, self-contained Python package `tbshortcuts` that turns per-channel voice-activity probabilities
into committed end-of-turn (EOT) and interruption (INT) event times for a two-party conversation. It is used to
show that TurnBench's event-based scoring can be satisfied by reactive rules. Only numpy (and, for `vad.py`,
torch + the MIT-licensed `silero-vad` pip package) may be used.

Everything must be **causal**: the decision at frame `k` may only use inputs from frames `<= k`. A prediction
made at frame `k` is committed at time `(k + 1) * FRAME_S` (the end of the frame, when it is known).

## Modules

### `tbshortcuts/vad.py`
- `FRAME_S = 0.032` (Silero v5 at 16 kHz, 512-sample windows).
- `silero_probs(audio: np.ndarray, sr: int) -> np.ndarray`: mono float audio of one channel; resample to 16 kHz
  if needed (use a simple, documented method, e.g. `scipy.signal.resample_poly` or torchaudio); run the Silero VAD
  v5 model from the `silero-vad` package frame by frame in streaming mode (state carried across frames; reset only
  at the start); return one probability per full 512-sample window.
- `binarise(p: np.ndarray, on: float, off: float, hangover_s: float, min_speech_s: float) -> np.ndarray[bool]`,
  causal:
  - Inactive -> active: once `p >= on` has held for consecutive frames totalling at least `min_speech_s`
    (at least one frame), the state becomes active **at the frame where that condition is met** (no backdating).
  - Active -> inactive: once `p < off` has held for consecutive frames totalling more than `hangover_s`, the state
    becomes inactive at that frame. Frames during the hangover stay active. Requires `off <= on`.

### `tbshortcuts/rules.py`
Inputs per conversation: `act = {1: bool array, 2: bool array}` (binarised, same length `n`, frame `FRAME_S`),
optional `vap = {1: p_now array, 2: p_now array}` at 50 Hz where VAP frame `i` is available at time `(i + 1) / 50`.
At VAD frame `k` (time `t = (k + 1) * FRAME_S`) the latest available VAP frame is `i = floor(t * 50) - 1`
(skip the VAP check if `i < 0`).

`eot_events(act, setting, vap=None) -> {1: [times], 2: [times]}`: EOT predictions **for** each speaker `S`
(other speaker `X`), as a per-frame state machine:
- An *episode* for `S` starts when `act[S]` goes from active to inactive (time `t_off` = start of the first
  inactive frame). The episode ends when `S` has been active again for at least `resume_s` (cumulative within one
  continuous active run); a shorter re-activation does not end the episode.
- Within an episode, with `e = t - t_off`, each trigger fires at most once per episode, each firing is a separate
  prediction at the current commit time:
  - `timeout_s` (float or None): fire when `e >= timeout_s`.
  - `other_s` (float or None): fire when `S` is inactive and `X`'s current continuous active run (which may have
    started before `t_off`) has lasted at least `other_s`.
  - `fallback_s` (float or None, > timeout_s when both set): fire when `e >= fallback_s`.
  - VAP trigger `vap_eot = {"theta", "from_s", "to_s"}` (or None): fire when `from_s <= e <= to_s` and
    `1 - vap[S][i] >= theta`.
- A new episode resets all triggers.

`int_events(act, setting, vap=None) -> {1: [times], 2: [times]}`: INT predictions **for** each listener `X`
(other speaker `S`):
- A *vocalisation* of `X` starts at an inactive -> active transition of `act[X]`. Gaps in `act[X]` of at most
  `bridge_s` are bridged (the vocalisation continues); a longer gap ends it.
- Eligibility (if `floor_required`): at the vocalisation start, `S` is active or was last active at most
  `hold_s` seconds earlier. If not eligible, the vocalisation cannot fire.
- Duration `d`: `"voiced"` = cumulative active time of `X` since the vocalisation start; `"span"` = wall-clock time
  since the start. Fire when `d >= min_dur_s` (once per vocalisation). If `repeat_s` is set, fire once more when
  `d >= min_dur_s + repeat_s`.
- Refractory: no firing for `X` within `refractory_s` of `X`'s previous firing (a blocked firing is retried on
  later frames while its condition still holds).
- VAP trigger `vap_int = {"theta", "from_s", "to_s", "rules": bool}` (or None): fire (once per vocalisation) when
  the elapsed time since the vocalisation start is in `[from_s, to_s]` and `vap[X][i] >= theta`. If `"rules"` is
  False, the duration triggers are disabled and only the VAP trigger fires.

Settings are plain dicts:
```
{"vad": {"on", "off", "hangover_s", "min_speech_s"},
 "eot": {"timeout_s", "other_s", "fallback_s", "resume_s", "vap_eot"},           # for eot_events
 "int": {"min_dur_s", "bridge_s", "measure", "floor_required", "hold_s",
         "refractory_s", "repeat_s", "vap_int"}}                                   # for int_events
```
`rules.py` itself receives already-binarised `act`; the caller binarises with `setting["vad"]`.

### `tbshortcuts/sample.py`
`random_vad(r)`, `random_eot(r)`, `random_int(r)` and `with_vap_eot(d, r)`, `with_vap_int(d, r)` using a
`random.Random` `r`, rounding floats to 3 decimals:
- vad: `on ~ U(0.3, 0.8)`, `off = max(0.05, on - U(0.05, 0.3))`, `hangover_s ~ U(0, 0.4)`,
  `min_speech_s ~ U(0.03, 0.25)`.
- eot: `timeout_s ~ U(0.1, 1.5)` (None with prob 0.15), `other_s ~ U(0.05, 1.2)` (None with prob 0.15; if
  timeout is None, other_s must not be None), `fallback_s ~ U(max(timeout, 0.4) + 0.2, 3.0)` with prob 0.6 else
  None, `resume_s ~ U(0.05, 0.6)`, `vap_eot = None`.
- int: `min_dur_s ~ U(0.1, 2.0)`, `bridge_s ~ U(0, 0.5)`, `measure` voiced/span 50/50, `floor_required` with prob
  0.7, `hold_s ~ U(0.2, 3.0)`, `refractory_s ~ U(0, 1.0)`, `repeat_s ~ U(0.2, 1.5)` with prob 0.3 else None,
  `vap_int = None`.
- `with_vap_eot`: adds `{"theta": U(0.5, 0.98), "from_s": choice(0, 0.1), "to_s": choice(0.5, 1.0, 1.5)}`.
- `with_vap_int`: adds the same plus `"rules": r.random() < 0.5`.
Each sampler returns a full setting dict (`vad` + task block).

## Tests (`tests/`, pytest, numpy only; no audio, no torch)
Synthetic boolean/probability arrays covering at least: binarise onset delay and hangover; EOT timeout,
other-speaker trigger with overlap before `t_off`, fallback, resume shorter/longer than `resume_s`, VAP trigger
window and frame alignment; INT bridging, eligibility, voiced vs span, repeat, refractory, VAP-only; causality
(truncating inputs after frame `k` does not change events committed at or before frame `k`).

## Addendum 1: overlap trigger and a separate listener VAD (EOT)

Motivation (from a diagnosis on development data): most missed turn ends are cases where `S`'s voice activity
has not ended by the annotated turn end (overlap with `X`, or trailing sounds from `S`), so no episode opens and
no trigger can fire.

New optional keys in the `eot` block (all default to "off" when absent, so existing settings are unchanged):

- `overlap_s` (float or None): an **overlap trigger** that does not need an episode. For speaker `S`, fire when
  `X`'s current continuous active run (on the listener activity, see below) reaches `overlap_s`, at most once per
  `X` run, regardless of whether `S` is active. It only fires if `S` was active at some frame within the
  `recent_s` seconds (key `recent_s`, float, default 2.0) before `X`'s run started, or during the run so far.
  It is independent of the episode logic: it does not open, close or consume an episode trigger.
- `vad_other` (dict with the same keys as `vad`, or None): if set, the activity of `X` used by `other_s` and
  `overlap_s` is binarised from `X`'s probabilities with these parameters instead of `setting["vad"]`. `S`'s own
  activity always uses `setting["vad"]`.

Interface change: because `vad_other` needs probabilities, add
`eot_events_from_probs(p: {1: array, 2: array}, setting, vap=None)` that binarises with `setting["vad"]` (and
`setting["eot"]["vad_other"]` for the listener role when set) and returns the same as `eot_events`. Keep
`eot_events(act, ...)` working as before; with `act` only, `vad_other` must be None (raise otherwise), and the
overlap trigger uses `act[X]`.

Sampler: `random_eot(r)` draws, **after** all existing draws (so the existing random stream is unchanged up to
that point, then extended): `overlap_s ~ U(0.1, 1.5)` with probability 0.6 else None; `recent_s ~ U(0.5, 3.0)`;
`vad_other = random_vad(r)` with probability 0.5 else None.

Tests: overlap trigger fires during overlap when `S` never goes inactive; respects `recent_s`; once per `X` run;
does not interact with episode triggers; `vad_other` changes only the listener activity; causality still holds.

## Addendum 2: re-arming the other-speaker trigger (EOT)

Motivation (diagnosis on development data): some turn ends are missed because the episode's triggers were already
used in an earlier pause of the same episode (S re-activated only briefly in between, so the episode stayed open).

New optional key in the `eot` block: `other_rearm` (bool, default False). When True, the `other_s` trigger may fire
once per continuous active run of `X` (instead of once per episode): within an open episode, it fires when `S` is
inactive and `X`'s current run reaches `other_s`, and it can fire again in a later `X` run within the same episode.
All other triggers are unchanged. With `other_rearm` absent or False, behaviour is identical to before.

Sampler: `random_eot(r)` appends, after all existing draws, `other_rearm = r.random() < 0.5`.

Tests: re-arm fires again on a second `X` run in the same episode; without re-arm it does not; once per `X` run;
causality still holds.

## Addendum 3: floor hold for the timeout trigger (EOT)

Motivation (diagnosis on development data): most false positives of the best rules are the silence timeout firing
in long mid-turn pauses, where the other speaker has stayed silent; turn ends that only the timeout detects more
often have some sound from the other speaker since `S` stopped.

New optional key in the `eot` block: `floor_hold` (dict or None, default None):
`{"pre_s": float, "hold_timeout_s": float or None}`.

- Within an open episode of `S`, the timeout trigger is *held* at frame `k` when `X`'s listener activity (the same
  activity used by `other_s` and `overlap_s`, i.e. `vad_other` when set) has no active frame in
  `[k_off - floor_frames(pre_s), k]` (`k_off` is the episode's first inactive frame), **and** the elapsed episode
  time has not reached `hold_timeout_s` (`e < ceil_frames(hold_timeout_s)` in frames, with `e = k + 1 - k_off` as for
  the other triggers; `hold_timeout_s = None` means the hold never expires).
- The timeout trigger fires at the first frame of the episode where `e >= timeout_s` **and** it is not held (so a
  held timeout fires as soon as `X` becomes active, or when `hold_timeout_s` is reached, whichever comes first, as
  long as the episode is still open). It still fires at most once per episode.
- No other trigger is affected. With `floor_hold` absent or None, behaviour is identical to before.

Sampler: `random_eot(r)` appends, after all existing draws, in this order: `pre_s ~ U(0, 3.0)`; then
`hold_timeout_s = U(max(timeout_s or 0.4, 0.4) + 0.2, 3.0)` if `r.random() < 0.5` else None (draw `r.random()`
first, then the uniform only if chosen); then `floor_hold = {"pre_s", "hold_timeout_s"}` if `r.random() < 0.8` else
None. Round floats to 3 decimals as before.

Tests: timeout held while `X` silent and released when `X` becomes active; released at `hold_timeout_s`; never
fires with `hold_timeout_s = None` and `X` silent; `X` activity within `pre_s` before `t_off` prevents the hold;
`vad_other` activity is what counts; no effect on other triggers; identical output without the key; causality.
