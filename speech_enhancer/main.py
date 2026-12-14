"""
main.py -- Single-channel speech enhancement (DSP Project 4, Milestone 1).

Usage
  SpeechEnhancer.exe                      double-click: pick a WAV in a dialog
  SpeechEnhancer.exe --demo               process every samples/noisy_*.wav and
                                          print SNR before/after for each
  SpeechEnhancer.exe noisy.wav [options]  process one file

Options
  --out FILE           output path (default: <input>_enhanced.wav)
  --method specsub|wiener      suppression rule (default specsub)
  --noise  initial|adaptive    noise estimator  (default adaptive)
  --clean FILE         clean reference -> exact SNR (otherwise SNR is estimated)
  --no-plot            do not save the spectrogram PNG
"""
import argparse
import os
import sys
import time

import numpy as np

from audio_io import read_wav, write_wav
from dsp_core import stft, istft, hann_window, frame_params
from noise_estimation import estimate_noise
from enhancement import (spectral_subtraction, wiener_dd, snr_db,
                         seg_snr_db, estimate_snr_blind)


def app_dir():
    if getattr(sys, "frozen", False):            # running as PyInstaller exe
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def enhance_signal(x, sr, method="wiener", noise_method="adaptive"):
    n_fft, hop = frame_params(sr)
    win = hann_window(n_fft)
    Y = stft(x, n_fft, hop, win)
    power = np.abs(Y) ** 2
    noise_psd = estimate_noise(power, sr, hop, noise_method)
    if method == "specsub":
        S, gain = spectral_subtraction(Y, noise_psd)
    elif method == "wiener":
        S, gain = wiener_dd(Y, noise_psd)
    else:
        raise ValueError("unknown method " + method)
    y = istft(S, n_fft, hop, win, length=len(x))
    return y, dict(Y=Y, S=S, noise_psd=noise_psd, n_fft=n_fft, hop=hop)


def save_spectrograms(path, x, y, sr, info, clean=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    n_fft, hop = info["n_fft"], info["hop"]
    rows = [("Noisy input", np.abs(info["Y"]) ** 2),
            ("Estimated noise PSD", info["noise_psd"]),
            ("Enhanced output", np.abs(info["S"]) ** 2)]
    if clean is not None:
        rows.insert(0, ("Clean reference", np.abs(stft(clean, n_fft, hop)) ** 2))
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 2.4 * len(rows)), sharex=True)
    dur = len(x) / sr
    ref = 10 * np.log10(np.max(rows[-3 if clean is None else 1][1]) + 1e-12)
    for ax, (title, P) in zip(axes, rows):
        db = 10 * np.log10(P.T + 1e-12)
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma",
                  extent=[0, dur, 0, sr / 2], vmin=ref - 80, vmax=ref)
        ax.set_title(title)
        ax.set_ylabel("Hz")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def process_file(in_path, out_path=None, method="wiener", noise_method="adaptive",
                 clean_path=None, plot=True):
    x, sr = read_wav(in_path)
    base = os.path.splitext(in_path)[0]
    out_path = out_path or base + "_enhanced.wav"

    t0 = time.perf_counter()
    y, info = enhance_signal(x, sr, method, noise_method)
    elapsed = time.perf_counter() - t0
    write_wav(out_path, y, sr)

    r = dict(file=os.path.basename(in_path), out=out_path, sr=sr,
             duration=len(x) / sr, time=elapsed)
    clean = None
    if clean_path:
        clean, _ = read_wav(clean_path)
        r["snr_in"], r["snr_out"] = snr_db(clean, x), snr_db(clean, y)
        r["seg_in"], r["seg_out"] = seg_snr_db(clean, x, sr), seg_snr_db(clean, y, sr)
        r["mode"] = "measured (clean reference)"
    else:
        r["snr_in"], r["snr_out"] = estimate_snr_blind(x, sr), estimate_snr_blind(y, sr)
        r["mode"] = "estimated (no reference)"
    if plot:
        r["plot"] = save_spectrograms(base + "_spectrogram.png", x, y, sr, info, clean)
    return r


def format_result(r):
    lines = ["Input : %s  (%.1f s @ %d Hz)" % (r["file"], r["duration"], r["sr"]),
             "Output: %s" % r["out"],
             "SNR %s: before %.2f dB  ->  after %.2f dB  (improvement %+.2f dB)"
             % (r["mode"], r["snr_in"], r["snr_out"], r["snr_out"] - r["snr_in"])]
    if "seg_in" in r:
        lines.append("Segmental SNR: before %.2f dB  ->  after %.2f dB"
                     % (r["seg_in"], r["seg_out"]))
    lines.append("Processing time: %.2f s (%.0fx real time)"
                 % (r["time"], r["duration"] / max(r["time"], 1e-9)))
    if r.get("plot"):
        lines.append("Spectrograms: %s" % r["plot"])
    return "\n".join(lines)


def run_demo(method, noise_method, plot):
    sdir = os.path.join(app_dir(), "samples")
    clean = os.path.join(sdir, "clean_speech.wav")
    files = sorted(f for f in os.listdir(sdir)
                   if f.startswith("noisy_") and f.endswith(".wav") and "_enhanced" not in f)
    if not files:
        print("No samples/noisy_*.wav found next to the program.")
        return
    print("Method: %s | noise estimator: %s\n" % (method, noise_method))
    print("%-26s %10s %10s %10s" % ("file", "SNR in", "SNR out", "gain"))
    print("-" * 60)
    for f in files:
        r = process_file(os.path.join(sdir, f), None, method, noise_method,
                         clean if os.path.exists(clean) else None, plot)
        print("%-26s %8.2f dB %8.2f dB %+8.2f dB"
              % (f, r["snr_in"], r["snr_out"], r["snr_out"] - r["snr_in"]))
    print("\nEnhanced WAVs and spectrogram PNGs were written to:", sdir)


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(title="Choose a noisy WAV file",
                                      initialdir=os.path.join(app_dir(), "samples"),
                                      filetypes=[("WAV audio", "*.wav")])
    if not path:
        return
    clean = os.path.join(os.path.dirname(path), "clean_speech.wav")
    clean = clean if os.path.exists(clean) and os.path.basename(path) != "clean_speech.wav" else None
    r = process_file(path, clean_path=clean)
    text = format_result(r)
    print(text)
    messagebox.showinfo("Speech enhancement finished", text)


def main():
    if len(sys.argv) == 1:
        try:
            run_gui()
        except Exception as e:                   # no display -> fall back to the demo
            print("GUI unavailable (%s); running demo instead.\n" % e)
            run_demo("specsub", "adaptive", True)
        if getattr(sys, "frozen", False):
            input("\nPress Enter to close...")
        return

    p = argparse.ArgumentParser(description="Single-channel speech enhancement")
    p.add_argument("input", nargs="?")
    p.add_argument("--out")
    p.add_argument("--method", choices=["specsub", "wiener"], default="wiener")
    p.add_argument("--noise", choices=["initial", "adaptive"], default="adaptive")
    p.add_argument("--clean")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()

    if a.demo:
            run_demo("wiener", "adaptive", True)
    elif a.input:
        print(format_result(process_file(a.input, a.out, a.method, a.noise,
                                         a.clean, not a.no_plot)))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
