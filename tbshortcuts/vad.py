"""Voice-activity probabilities (Silero VAD v5) and causal binarisation.

Only ``silero_probs`` needs torch and ``silero-vad``; both are imported lazily inside it, so the
rest of the package works with numpy alone.
"""

import math

import numpy as np

FRAME_S = 0.032  # Silero v5 at 16 kHz uses 512-sample windows: 512 / 16000 = 0.032 s.

_SR = 16000
_WIN = 512
_EPS = 1e-6  # tolerance (in frames) when converting durations in seconds to frame counts


def ceil_frames(seconds):
    """Smallest integer ``m >= 0`` with ``m * FRAME_S >= seconds`` (up to float tolerance)."""
    return max(0, int(math.ceil(seconds / FRAME_S - _EPS)))


def floor_frames(seconds):
    """Largest integer ``m`` with ``m * FRAME_S <= seconds`` (up to float tolerance)."""
    return int(math.floor(seconds / FRAME_S + _EPS))


def silero_probs(audio: np.ndarray, sr: int) -> np.ndarray:
    """Per-window speech probabilities for one mono channel, using Silero VAD v5 in streaming mode.

    The audio is cast to float32 (it is assumed to already be float audio in [-1, 1]). If ``sr`` is not
    16 kHz it is resampled with ``scipy.signal.resample_poly`` (polyphase FIR, default Kaiser window,
    up/down factors reduced by their gcd). The model from ``silero_vad.load_silero_vad()`` is reset once
    and then called on consecutive, non-overlapping 512-sample windows, so its recurrent state (and
    context) is carried across windows. A trailing partial window is dropped, so the output has
    ``len(audio_16k) // 512`` values; value ``k`` covers ``[k * FRAME_S, (k + 1) * FRAME_S)``.
    """
    import torch
    from silero_vad import load_silero_vad

    x = np.asarray(audio)
    if x.ndim != 1:
        raise ValueError("silero_probs expects mono (1-D) audio")
    x = x.astype(np.float32, copy=False)
    sr = int(sr)
    if sr != _SR:
        from scipy.signal import resample_poly

        g = math.gcd(_SR, sr)
        x = resample_poly(x, _SR // g, sr // g).astype(np.float32)
    x = np.ascontiguousarray(x)

    n = len(x) // _WIN
    out = np.zeros(n, dtype=np.float32)
    model = load_silero_vad()
    model.reset_states()
    with torch.no_grad():
        for k in range(n):
            chunk = torch.from_numpy(x[k * _WIN:(k + 1) * _WIN])
            out[k] = float(model(chunk, _SR).item())
    return out


def binarise(p: np.ndarray, on: float, off: float, hangover_s: float, min_speech_s: float) -> np.ndarray:
    """Causal hysteresis binarisation of per-frame probabilities (frame length ``FRAME_S``).

    The state starts inactive.

    * Inactive -> active at frame ``k`` once ``p >= on`` has held on ``N_on`` consecutive frames ending at
      ``k``, where ``N_on = max(1, ceil(min_speech_s / FRAME_S))`` (frames totalling at least
      ``min_speech_s``). Earlier frames of that run are not backdated.
    * Active -> inactive at frame ``k`` once ``p < off`` has held on ``N_off`` consecutive frames ending at
      ``k``, where ``N_off = floor(hangover_s / FRAME_S) + 1`` (frames totalling more than ``hangover_s``).
      The ``N_off - 1`` frames before it (the hangover) stay active.
    """
    if off > on:
        raise ValueError("binarise requires off <= on")
    pl = np.asarray(p, dtype=float).tolist()
    n_on = max(1, ceil_frames(min_speech_s))
    n_off = floor_frames(hangover_s) + 1
    out = np.zeros(len(pl), dtype=bool)
    active = False
    run_on = 0  # consecutive frames with p >= on
    run_off = 0  # consecutive frames with p < off
    for k, v in enumerate(pl):
        run_on = run_on + 1 if v >= on else 0
        run_off = run_off + 1 if v < off else 0
        if active:
            if run_off >= n_off:
                active = False
        elif run_on >= n_on:
            active = True
        out[k] = active
    return out
