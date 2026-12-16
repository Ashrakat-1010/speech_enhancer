import numpy as np

EPS = 1e-12

def spectral_subtraction(Y, noise_psd, alpha0=4.0, beta=0.02):
    P = np.abs(Y) ** 2  

    total_p = P.sum(axis=1) + EPS
    total_noise_p =noise_psd.sum(axis=1) + EPS

    frame_snr = 10 * np.log10(total_p / total_noise_p)

    calc_alpha = alpha0 - frame_snr * 3.0 / 20.0
    max_alpha = alpha0 + 0.75
    min_alpha = 1

    alpha = np.clip(calc_alpha, min_alpha, max_alpha)

    S2 = P - alpha[:, None] * noise_psd
    S2 = np.maximum(S2, beta * noise_psd)

    gain = S2 / (P + EPS)
    gain = np.sqrt(np.minimum(gain, 1.0))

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
    num_of_frames, num_of_freq_bins = P.shape

    snr = 10 * np.log10((P.sum(axis=1) + EPS) / (N.sum(axis=1) + EPS)) 
    snr = np.convolve(snr, np.ones(3) / 3.0, mode="same")

    speech = np.zeros(num_of_frames, dtype=bool)
    count = 0

    for t in range(num_of_frames):
        if snr[t] > vad_thr_db:
            count = hangover
        speech[t] = count > 0
        count = max(count - 1, 0)

    gain = np.empty_like(P)
    prev = np.zeros(num_of_freq_bins)                        
    floor_db = gain_min_silence_db     

    for t in range(num_of_frames):
        if speech[t]:
            target = gain_min_db 
        else:
            target = gain_min_silence_db

        if target > floor_db:
            floor_db = target 
        else:
            floor_db = release * floor_db + (1 - release) * target

        gamma = P[t] / (N[t] + EPS)    

        e0 = a * prev + (1 - a) * np.maximum(gamma - 1.0, 0.0)
        e0 = np.maximum(e0, 1e-3)

        g = np.maximum(e0 / (1.0 + e0), 10 ** (floor_db / 20.0))
        gain[t] = g

        prev = (g ** 2) * gamma

    return Y * gain, gain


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