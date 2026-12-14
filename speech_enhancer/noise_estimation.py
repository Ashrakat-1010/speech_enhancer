"""
noise_estimation.py  --  Noise power spectrum estimators (written by the team).

Two methods, both working from the single noisy recording only:

  initial  : average the first few hundred ms, assuming the recording starts
             with silence. Simple and very good for STATIONARY noise (fan).
  adaptive : Minimum-Statistics tracking (Martin, 2001, simplified).
             The noisy power is smoothed over time and the minimum over a
             sliding window (~1.5 s) is taken in every frequency bin. Because
             speech pauses happen in every bin within 1-2 s, the minimum
             follows the noise floor even when it CHANGES over time.
"""
import numpy as np

def estimate_noise_initial(power, sr, hop, init_seconds=0.25):
    n = max(1, int(round(init_seconds * sr / hop)))
    n = min(n, power.shape[0])
    psd = power[:n].mean(axis=0)
    return np.tile(psd, (power.shape[0], 1))


def _smooth_time(power, alpha, init_frames=6):
    """First-order recursive smoothing along time: P[t] = a P[t-1] + (1-a) |Y[t]|^2.

    The state is started from the MEAN of the first few frames instead of the
    very first frame (a single random value), otherwise the first ~100 ms of
    the estimate are wrong and the start of the file is cleaned late."""
    P = np.empty_like(power)
    p = power[:init_frames].mean(axis=0)
    for t in range(power.shape[0]):
        p = alpha * p + (1.0 - alpha) * power[t]
        P[t] = p
    return P


def estimate_noise_min_stats(power, sr, hop, window_seconds=1.5,
                             alpha=0.85, bias=1.8):
    T, F = power.shape
    D = max(2, int(round(window_seconds * sr / hop)))
    P = _smooth_time(power, alpha)

    # sliding minimum over the last D frames (inf padding = no history yet)
    padded = np.vstack((np.full((D - 1, F), np.inf), P))
    windows = np.lib.stride_tricks.sliding_window_view(padded, D, axis=0)
    noise = windows.min(axis=-1)                 # shape (T, F)

    # the minimum of a noisy estimate is biased low -> compensate
    noise = noise * bias

    # light smoothing of the estimate itself to avoid steps
    return _smooth_time(noise, 0.9)

def estimate_noise(power, sr, hop, method="adaptive"):
    if method == "initial":
        return estimate_noise_initial(power, sr, hop)
    if method == "adaptive":
        return estimate_noise_min_stats(power, sr, hop)
    raise ValueError("unknown noise method: %s" % method)
