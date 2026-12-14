"""
dsp_core.py  --  Core DSP blocks written FROM SCRATCH by the team.

Contains:
  * fft / ifft          : iterative radix-2 Cooley-Tukey FFT (vectorised over frames)
  * hann_window         : periodic Hann window
  * stft / istft        : short-time Fourier transform and weighted overlap-add inverse

numpy is used only as an array container (+, *, exp, indexing).
numpy.fft is NOT used anywhere in the solution (see verify_against_numpy.py
for the verification-only comparison allowed by the course rules).
"""
import numpy as np

_bitrev_cache = {}
_twiddle_cache = {}


def _bit_reverse_indices(n):
    """Return the bit-reversed permutation of 0..n-1 (n must be a power of 2)."""
    if n not in _bitrev_cache:
        bits = n.bit_length() - 1
        idx = np.arange(n)
        rev = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            rev |= ((idx >> b) & 1) << (bits - 1 - b)
        _bitrev_cache[n] = rev
    return _bitrev_cache[n]


def _twiddles(m):
    """Twiddle factors W_m^k = exp(-j*2*pi*k/m) for k = 0..m/2-1."""
    if m not in _twiddle_cache:
        _twiddle_cache[m] = np.exp(-2j * np.pi * np.arange(m // 2) / m)
    return _twiddle_cache[m]


def fft(x):
    """
    Radix-2 decimation-in-time FFT along the last axis.

    Works on a single vector (N,) or a batch of frames (T, N) at once,
    which is what makes the STFT fast in pure Python.
    """
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError("FFT length must be a power of 2, got %d" % n)

    X = x[..., _bit_reverse_indices(n)]          # 1) bit-reversal reordering
    lead = X.shape[:-1]
    m = 2
    while m <= n:                                # 2) log2(N) butterfly stages
        half = m // 2
        X = X.reshape(lead + (n // m, m))        #    blocks of size m
        even = X[..., :half]
        odd = X[..., half:] * _twiddles(m)
        X = np.concatenate((even + odd, even - odd), axis=-1)
        m *= 2
    return X.reshape(lead + (n,))


def ifft(X):
    """Inverse FFT using the conjugation trick: ifft(X) = conj(fft(conj(X))) / N."""
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft(np.conj(X))) / X.shape[-1]


def hann_window(n):
    """Periodic Hann window (gives constant overlap-add at 50% / 75% overlap)."""
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def stft(x, n_fft=512, hop=128, window=None):
    """
    Short-time Fourier transform.

    Returns a complex matrix of shape (frames, n_fft//2 + 1): only the
    non-negative frequency bins are kept because the input is real.
    The signal is zero-padded by n_fft//2 on both sides so the edges are
    reconstructed correctly by istft().
    """
    if window is None:
        window = hann_window(n_fft)
    x = np.asarray(x, dtype=np.float64)
    pad = n_fft // 2
    n_frames = 1 + int(np.ceil(len(x) / hop))
    total = (n_frames - 1) * hop + n_fft
    xp = np.zeros(total)
    xp[pad:pad + len(x)] = x

    # frame matrix (T, n_fft) built with plain indexing
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = xp[idx] * window
    spec = fft(frames)
    return spec[:, : n_fft // 2 + 1]


def istft(S, n_fft=512, hop=128, window=None, length=None):
    """
    Inverse STFT by weighted overlap-add (WOLA).

    1. Rebuild the full spectrum using Hermitian symmetry X[N-k] = conj(X[k]).
    2. Inverse FFT each frame, multiply by the synthesis window.
    3. Overlap-add and divide by the summed squared window.
    """
    if window is None:
        window = hann_window(n_fft)
    S = np.asarray(S)
    n_frames = S.shape[0]
    full = np.concatenate((S, np.conj(S[:, -2:0:-1])), axis=1)
    frames = np.real(ifft(full)) * window

    total = (n_frames - 1) * hop + n_fft
    y = np.zeros(total)
    wsum = np.zeros(total)
    w2 = window ** 2
    for t in range(n_frames):
        s = t * hop
        y[s:s + n_fft] += frames[t]
        wsum[s:s + n_fft] += w2
    y /= np.maximum(wsum, 1e-8)

    pad = n_fft // 2
    y = y[pad:]
    if length is not None:
        y = y[:length]
    return y


def frame_params(sr, frame_ms=32.0):
    """Pick a power-of-two FFT size close to `frame_ms` and 75% overlap."""
    target = sr * frame_ms / 1000.0
    n_fft = 1 << int(np.round(np.log2(max(target, 16))))
    return n_fft, n_fft // 4
