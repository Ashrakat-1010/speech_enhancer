"""
verify_against_numpy.py -- VERIFICATION ONLY (allowed by the from-scratch rule).
Compares our FFT/IFFT/STFT with numpy.fft and checks perfect reconstruction.
numpy.fft is used here and nowhere else in the project.
"""
import numpy as np
from dsp_core import fft, ifft, stft, istft, hann_window

rng = np.random.default_rng(0)
ok = True
for n in [2, 8, 64, 256, 512, 1024]:
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    e1 = np.max(np.abs(fft(x) - np.fft.fft(x)))
    e2 = np.max(np.abs(ifft(x) - np.fft.ifft(x)))
    print("N=%5d  fft err %.2e   ifft err %.2e" % (n, e1, e2))
    ok &= e1 < 1e-9 and e2 < 1e-9

x = rng.standard_normal(16000)
n_fft, hop = 512, 128
S = stft(x, n_fft, hop)
# reference STFT with numpy.fft.rfft on the same frames
pad = np.zeros((S.shape[0] - 1) * hop + n_fft); pad[n_fft // 2:n_fft // 2 + len(x)] = x
ref = np.array([np.fft.rfft(pad[t * hop:t * hop + n_fft] * hann_window(n_fft)) for t in range(S.shape[0])])
e3 = np.max(np.abs(S - ref))
e4 = np.max(np.abs(istft(S, n_fft, hop, length=len(x)) - x))
print("STFT vs numpy.rfft err %.2e" % e3)
print("STFT -> ISTFT reconstruction err %.2e" % e4)
ok &= e3 < 1e-8 and e4 < 1e-9
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
