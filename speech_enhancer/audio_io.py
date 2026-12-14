"""audio_io.py -- WAV loading/saving with Python's built-in `wave` module
(basic audio I/O is permitted by the project rules)."""
import wave
import numpy as np


def read_wav(path):
    try:
        with wave.open(path, "rb") as w:
            ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise ValueError("Cannot read '%s' as a PCM WAV file (%s). Float / compressed "
                         "WAVs are not supported - re-save it as 16-bit PCM." % (path, e))
    if n == 0:
        raise ValueError("'%s' contains no audio samples." % path)
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float64) / float(1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError("Unsupported sample width: %d bytes" % width)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)       # mix down to mono
    return x, sr


def resample_linear(x, sr_from, sr_to):
    """Simple linear-interpolation resampler (used only to mix test noise)."""
    if int(sr_from) == int(sr_to):
        return x
    n = int(round(len(x) * sr_to / sr_from))
    return np.interp(np.arange(n) * sr_from / sr_to, np.arange(len(x)), x)


def write_wav(path, x, sr):
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    data = (x * 32767).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(data)
