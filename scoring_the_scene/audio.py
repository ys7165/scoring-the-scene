"""Audio loading: mono, 22.05 kHz, loudness-normalized to -23 LUFS."""
import numpy as np

SR = 22050
WIN_S = 10.0


def normalize(y, sr):
    """Same loudness for every clip (-23 LUFS with pyloudnorm; RMS fallback)."""
    try:
        import pyloudnorm
        meter = pyloudnorm.Meter(sr)
        lufs = meter.integrated_loudness(y)
        if np.isfinite(lufs):
            return pyloudnorm.normalize.loudness(y, lufs, -23.0)
    except Exception:
        pass
    rms = np.sqrt(np.mean(y ** 2))
    return y / rms * 0.1 if rms > 1e-8 else y


def load(path, start_s, dur_s):
    import librosa
    y, sr = librosa.load(path, sr=SR, mono=True, offset=start_s, duration=dur_s)
    return normalize(y, sr), sr
