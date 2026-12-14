"""
make_samples.py -- builds the test inputs for the demo (written by the team).

Takes samples/clean_speech.wav and adds different noise types at a known SNR,
so the SNR before/after enhancement can be measured exactly.
The clean file itself is NEVER given to the enhancer; it is only used to score.

Noise types:
  fan        stationary: low-passed noise + motor hum harmonics   (0, 5, 10 dB)
  white      stationary broadband hiss                            (5 dB)
  traffic    NON-stationary: rumble with passing-vehicle swells   (5 dB)
  changing   NON-stationary: quiet fan that becomes loud + brighter (5 dB)
"""
import os
import numpy as np
from audio_io import read_wav, write_wav

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")
rng = np.random.default_rng(7)


def one_pole_lowpass(x, a):
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = a * acc + (1 - a) * x[i]
        y[i] = acc
    return y


def fan_noise(n, sr):
    t = np.arange(n) / sr
    broad = one_pole_lowpass(rng.standard_normal(n), 0.9)
    hum = sum(0.3 / k * np.sin(2 * np.pi * 120 * k * t + rng.uniform(0, 6)) for k in range(1, 5))
    return broad / broad.std() + 0.5 * hum


def white_noise(n, sr):
    return rng.standard_normal(n)


def traffic_noise(n, sr):
    t = np.arange(n) / sr
    rumble = one_pole_lowpass(rng.standard_normal(n), 0.97)
    rumble /= rumble.std()
    env = 0.3 * np.ones(n)
    for c in rng.uniform(0, t[-1], 4):          # 4 cars passing by
        env += np.exp(-((t - c) / 0.6) ** 2)
    return rumble * env


def changing_noise(n, sr):
    f = fan_noise(n, sr)
    hiss = rng.standard_normal(n)
    ramp = np.clip((np.arange(n) / n - 0.4) / 0.2, 0, 1)   # change at ~50%
    return f * (0.4 + 1.2 * ramp) + 0.8 * ramp * hiss


def mix_at_snr(clean, noise, snr):
    p_s = np.mean(clean ** 2)
    p_n = np.mean(noise ** 2)
    noise = noise * np.sqrt(p_s / (p_n * 10 ** (snr / 10)))
    return clean + noise


def main():
    clean, sr = read_wav(os.path.join(SAMPLES, "clean_speech.wav"))
    n = len(clean)
    jobs = [("fan", fan_noise, [0, 5, 10]), ("white", white_noise, [5]),
            ("traffic", traffic_noise, [5]), ("changing", changing_noise, [5])]
    for name, gen, snrs in jobs:
        noise = gen(n, sr)
        for snr in snrs:
            y = mix_at_snr(clean, noise, snr)
            peak = np.max(np.abs(y))
            if peak > 0.99:
                y = y * 0.99 / peak
                print("  (scaled %s to avoid clipping - SNR unchanged)" % name)
            out = os.path.join(SAMPLES, "noisy_%s_%ddB.wav" % (name, snr))
            write_wav(out, y, sr)
            print("wrote", out)


if __name__ == "__main__":
    main()
