"""
noise_estimation.py  --  Noise power spectrum estimators.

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
    frames_per_sec = sr / hop 
    init_frames = init_seconds * frames_per_sec 
    init_frames = max(1, int(round(init_frames)))

    total_frames = power.shape[0]
    init_frames = min(init_frames,total_frames)

    power_spectral_density  = power[:init_frames].mean(axis =0)

    return np.tile(power_spectral_density, (total_frames, 1)) 


def _smooth_time(power, alpha, init_frames=6):
    P = np.empty_like(power)
    p = power[:init_frames].mean(axis=0)
    for t in range(power.shape[0]):
        p = alpha * p + (1.0 - alpha) * power[t]
        P[t] = p
    return P


def estimate_noise_min_stats(power, sr, hop, window_seconds=1.5, alpha=0.85, bias=1.8):
    num_of_frames, num_of_freq_bins = power.shape

    frames_per_sec = sr / hop 
    window_frames = window_seconds * frames_per_sec
    window_frames = max(2, int(round(window_frames)))
    
    smoothed_P = _smooth_time(power, alpha)

    padded = np.vstack((np.full((window_frames - 1,num_of_freq_bins), np.inf), smoothed_P))
    
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_frames, axis=0)

    # for each generated window choose the min power
    noise = windows.min(axis=-1)                

    noise = noise * bias

    return _smooth_time(noise, 0.9)


def estimate_noise(power, sr, hop, method="adaptive"):
    if method == "initial":
        return estimate_noise_initial(power, sr, hop)
    if method == "adaptive":
        return estimate_noise_min_stats(power, sr, hop)
    raise ValueError("unknown noise method: %s" % method)