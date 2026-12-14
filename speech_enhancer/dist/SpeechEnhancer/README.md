# Speech Enhancement – DSP Project 4 (Milestone 1)

Removes background noise from a single noisy WAV recording using STFT-domain
spectral subtraction with a noise estimate taken from the same recording
(no separate noise reference).

## How to run (Windows executable, no Python needed)

- **Double-click `SpeechEnhancer.exe`** → the graphical test bench opens (tabs: Result,
  Spectrogram, All samples, Mix real noise, Listening notes). Pick any noisy WAV, choose
  the method (or *Compare both*), press **Run**, listen with the Play buttons.
- **Double-click `run_demo.bat`** → processes every `samples/noisy_*.wav` with both methods
  and prints SNR and segmental-SNR tables (the demo for the video).
- One command: `SpeechEnhancer.exe samples\noisy_fan_5dB.wav --clean samples\clean_speech.wav`

Options: `--method specsub|wiener|both`, `--noise initial|adaptive`, `--out file.wav`,
`--outdir folder`, `--clean ref.wav` (exact SNR), `--no-plot`, `--gui`.

**Output files** go to the `output` folder next to the program (or the folder chosen in the
GUI / `--outdir`). If that folder is read-only the program automatically falls back to
`~/SpeechEnhancer_output` and says so. Files: `<name>_<method>_enhanced.wav` and
`<name>_<method>_spectrogram.png`.

From source: `pip install numpy matplotlib` then `python main.py` (GUI) or `python main.py --demo`.
Build the exe: run `build_exe.bat`, then test `dist\SpeechEnhancer` on a clean PC.

## Pipeline

noisy WAV → framing + Hann window (32 ms, 75 % overlap) → our radix-2 FFT →
|Y|² → noise PSD estimate → spectral subtraction gain (noisy phase kept) →
our IFFT → weighted overlap-add → cleaned WAV → SNR before/after.

- **Noise estimation**: `initial` = average of the first 0.25 s (stationary noise);
  `adaptive` = minimum statistics over a 1.5 s sliding window (follows changing noise).
- **Spectral subtraction**: |S|² = max(|Y|² − α·N, β·N), α from frame SNR (Berouti),
  β = 0.02 spectral floor to limit musical noise.
- **Wiener (extra)**: decision-directed a-priori SNR, smoother output.

## Which parts the team wrote

| File | Content | Written by |
|---|---|---|
| `dsp_core.py` | FFT, IFFT, Hann window, STFT, inverse STFT (WOLA) | team (from scratch) |
| `noise_estimation.py` | initial-silence and minimum-statistics estimators | team |
| `enhancement.py` | spectral subtraction, Wiener-DD, SNR / segmental SNR / blind SNR | team |
| `main.py`, `make_samples.py` | CLI/GUI, demo, plots, test-file generation | team |
| `audio_io.py` | WAV read/write via Python's built-in `wave` (permitted basic I/O) | team, std-lib |
| `verify_against_numpy.py` | compares our FFT/STFT with `numpy.fft` – **verification only** | team |

Libraries: numpy (arrays only, `numpy.fft` is never used in the solution),
matplotlib (spectrogram figures only), tkinter (file dialog). No speech-enhancement
or noise-reduction libraries are used.

## Samples and real noise

`samples/clean_speech.wav` is built from recordings of the Free Spoken Digit Dataset
(github.com/Jakobovski/free-spoken-digit-dataset, CC BY-SA 4.0), 8 kHz.
`make_samples.py` adds fan (0/5/10 dB), white (5 dB), traffic (5 dB, non-stationary),
changing (5 dB, non-stationary) and babble (5 dB, speech-shaped chatter built from shifted /
reversed copies of the speech) noise. The clean file is used only to score SNR.

**Real recordings**: the *Mix real noise* tab (or `make_samples.mix_files`) adds any noise WAV
you recorded (fan, street, cafe, people talking) to the clean speech at a chosen SNR, so real
noise is scored with exact numbers too. Any real noisy WAV can also be processed directly;
without a clean reference the program reports noise attenuation (see below).

## Metrics - what is and is not reliable

- **SNR / segmental SNR** need the clean reference and are exact. Segmental SNR is computed
  only on speech-active frames, so it shows how well speech is preserved, not just noise removal.
- **Without a reference** the output SNR is *not* reported: a blind estimator that takes the
  quietest frames as "noise" inflates the result after enhancement (the noise floor is pushed
  down by the processing itself). Instead the program reports the attenuation of noise-only
  frames and the level change of speech frames, with frames labelled on the *input*.
  The blind estimate of the input SNR was 3-12 dB too high on our own files, so it is not quoted.
- **Listening tests**: objective SNR is not perceived quality. Use the *Listening notes* tab to
  log musical noise and clarity per file (saved to `listening_notes.csv`).

## Results (`--demo --method both`, adaptive estimator, measured with clean reference)

| Input | SNR in | SNR specsub | SNR wiener | Seg in | Seg specsub | Seg wiener |
|---|---|---|---|---|---|---|
| fan 0 dB | 0.00 | 7.04 | 8.17 | -0.61 | 4.58 | 5.48 |
| fan 5 dB | 5.00 | 10.89 | 11.59 | 3.81 | 8.02 | 8.60 |
| fan 10 dB | 10.00 | 14.85 | 15.14 | 8.61 | 11.71 | 12.00 |
| white 5 dB | 5.00 | 11.76 | 12.45 | 3.54 | 8.90 | 9.82 |
| traffic 5 dB | 5.00 | 7.05 | 8.71 | 6.97 | 10.33 | 11.66 |
| changing 5 dB | 5.00 | 10.75 | 12.26 | 6.88 | 9.98 | 10.78 |
| babble 5 dB | 5.00 | 5.98 | 6.46 | 5.14 | 5.89 | 6.09 |

**Traffic.** Swells shorter than the 1.5 s window make the minimum-statistics estimate too low
exactly when the noise is loudest (measured: mean -2 dB, 10th percentile -9 dB, worst frame
-17 dB below the true noise). Spectral subtraction then subtracts too little and leaves loud
residual noise; Wiener gives +1.7 dB more here. Likely reason (not isolated experimentally):
its gain is a smooth function of the a-priori SNR averaged over time (decision-directed), so an
under-estimated noise level changes the gain gradually instead of leaving full-level noise.

**Babble.** Only about +1 dB for both methods: babble has the same spectrum and similar
modulation as the target speech, so a stationary-noise model cannot separate them. This is an
inherent limit of single-channel spectral subtraction, not a bug.
