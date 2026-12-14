"""
enhancement.py  --  Suppression rules and quality metrics (written by the team).

  spectral_subtraction : power spectral subtraction with Berouti over-subtraction
                         and a spectral floor (Milestone 1 core method)
  wiener_dd            : Wiener gain with decision-directed a-priori SNR
                         (Ephraim-Malah style), reduces "musical noise"
  snr_db / seg_snr_db  : objective SNR when a clean reference exists
  estimate_snr_blind   : SNR estimate from the noisy file alone (energy VAD)
"""
import numpy as np

EPS = 1e-12

def spectral_subtraction(Y, noise_psd, alpha0=4.0, beta=0.02):
    """
    |S|^2 = |Y|^2 - alpha * N        (subtract the noise power)
    |S|^2 = max(|S|^2, beta * N)     (spectral floor: no negative power,
                                      leaves a little noise to mask artefacts)
    alpha depends on the frame SNR (Berouti et al., 1979):
        loud speech frames -> subtract gently, noise-only frames -> aggressively.
    The noisy phase is kept (the ear is not very sensitive to phase).
    """
    P = np.abs(Y) ** 2
    frame_snr = 10 * np.log10((P.sum(axis=1) + EPS) / (noise_psd.sum(axis=1) + EPS))
    alpha = np.clip(alpha0 - frame_snr * 3.0 / 20.0, 1.0, alpha0 + 0.75)

    S2 = P - alpha[:, None] * noise_psd
    S2 = np.maximum(S2, beta * noise_psd)
    gain = np.sqrt(np.minimum(S2 / (P + EPS), 1.0))
    return Y * gain, gain

def wiener_dd(Y, noise_psd, a=0.98, gain_min_db=-15.0, gain_min_silence_db=-28.0,
              noise_scale=1.4, vad_thr_db=3.0, hangover=8, release=0.85):
    """Wiener filter G = xi/(1+xi) with decision-directed a-priori SNR xi.

    Two additions over the plain version, aimed at leftover background noise:
      * noise_scale   : the noise PSD is multiplied by this factor before use
                        (estimators under-estimate the noise by 1-4 dB).
      * silence floor : a simple frame-energy VAD (with hangover) detects
                        speech pauses; there the minimum gain is lowered to
                        gain_min_silence_db, so pauses become much quieter
                        while speech frames keep the gentler gain_min_db floor.
    """
    P = np.abs(Y) ** 2
    N = noise_scale * noise_psd
    T, F = P.shape

    # --- frame-level speech / pause decision with hangover
    ratio_db = 10 * np.log10((P.sum(axis=1) + EPS) / (N.sum(axis=1) + EPS))
    ratio_db = np.convolve(ratio_db, np.ones(3) / 3.0, mode="same")
    speech = np.zeros(T, dtype=bool)
    count = 0
    for t in range(T):
        if ratio_db[t] > vad_thr_db:
            count = hangover
        speech[t] = count > 0
        count = max(count - 1, 0)

    gain = np.empty_like(P)
    prev = np.zeros(F)                           # |S_hat(t-1)|^2 / N
    floor_db = gain_min_silence_db               # assume the file starts in a pause
    for t in range(T):
        target = gain_min_db if speech[t] else gain_min_silence_db
        # instant attack (speech returns -> floor rises at once), slow release
        floor_db = target if target > floor_db else release * floor_db + (1 - release) * target
        gamma = P[t] / (N[t] + EPS)              # a-posteriori SNR
        xi = a * prev + (1 - a) * np.maximum(gamma - 1.0, 0.0)
        xi = np.maximum(xi, 1e-3)
        g = np.maximum(xi / (1.0 + xi), 10 ** (floor_db / 20.0))
        gain[t] = g
        prev = (g ** 2) * gamma
    return Y * gain, gain

# ----------------------------------------------------------------- metrics
def snr_db(clean, test):
    n = min(len(clean), len(test))
    c, e = clean[:n], test[:n] - clean[:n]
    return 10 * np.log10((np.sum(c ** 2) + EPS) / (np.sum(e ** 2) + EPS))


def seg_snr_db(clean, test, sr, frame_ms=20.0):
    """Segmental SNR: mean of per-frame SNRs, clipped to [-10, 35] dB,
    computed over frames where speech is active."""
    n = min(len(clean), len(test))
    L = int(sr * frame_ms / 1000)
    k = n // L
    c = clean[:k * L].reshape(k, L)
    e = test[:k * L].reshape(k, L) - c
    ce = np.sum(c ** 2, axis=1)
    active = ce > 1e-3 * ce.max()
    s = 10 * np.log10((ce + EPS) / (np.sum(e ** 2, axis=1) + EPS))
    s = np.clip(s, -10, 35)
    return float(np.mean(s[active])) if active.any() else float("nan")


def estimate_snr_blind(x, sr, frame_ms=20.0):
    """No clean reference: classify frames as noise / speech by energy
    (noise floor = 10th percentile) and compare their mean powers."""
    L = int(sr * frame_ms / 1000)
    k = len(x) // L
    e = np.mean(x[:k * L].reshape(k, L) ** 2, axis=1)
    noise = np.percentile(e, 10) + EPS
    speech = e[e > 4 * noise]
    if len(speech) == 0:
        return 0.0
    return 10 * np.log10(max(speech.mean() - noise, EPS) / noise)
