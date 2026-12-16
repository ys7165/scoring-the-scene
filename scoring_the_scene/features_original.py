"""
The four original features (the "4 original features" of the feature-set comparison),
each a curve over time summarized by an extreme percentile:

    dissonance_p90        90th percentile of per-frame sensory roughness (Sethares'
                          model; 20 strongest spectral peaks, 50 Hz - 5 kHz)
    loudness_change_p90   90th percentile of frame-to-frame loudness jumps (dB)
    onset_change_p90      90th percentile of the change in onset rate between
                          consecutive 2 s windows
    contrast_p10          10th percentile of spectral contrast (the noisiest moments)

Computed at 22.05 kHz (full band, no 4 kHz low-pass).
"""
import numpy as np

FEATURES = ["dissonance_p90", "loudness_change_p90", "onset_change_p90", "contrast_p10"]


def sethares_pair(f1, f2, a1, a2):
    """
    Roughness of two pure tones (Sethares 1993, after Plomp & Levelt 1965).
    Zero when the tones are identical, peaks when they are about a quarter
    of a critical band apart, and fades as they move further apart.
    """
    b1, b2 = 3.5, 5.75
    s = 0.24 / (0.0207 * np.minimum(f1, f2) + 18.96)
    d = np.abs(f2 - f1)
    return np.minimum(a1, a2) * (np.exp(-b1 * s * d) - np.exp(-b2 * s * d))


def dissonance_frames(y, sr, n_peaks=20, fmin=50, fmax=5000):
    """
    For each frame (4096-sample window, ~93 ms apart): find the strongest spectral peaks (the partials
    you hear) and add up the roughness of every pair. Returns one value per
    frame, so you can look at peaks over time, not just the average.

    Peak amplitudes are rescaled to sum to 1 in each frame, so the number
    depends on the intervals between partials, not on how loud the frame is.
    """
    import librosa
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=2048))   # ~5 Hz per bin
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    band = (freqs >= fmin) & (freqs <= fmax)
    S, freqs = S[band], freqs[band]

    frame_energy = S.sum(axis=0)
    loud_enough = frame_energy > 0.05 * np.median(frame_energy[frame_energy > 0] if
                                                   np.any(frame_energy > 0) else [1])
    values = []
    for t in np.where(loud_enough)[0]:
        col = S[:, t]
        # local maxima = peaks
        is_peak = (col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:])
        idx = np.where(is_peak)[0] + 1
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(col[idx])[-n_peaks:]]
        f, a = freqs[idx], col[idx]
        a = a / a.sum()
        i, j = np.triu_indices(len(f), k=1)
        values.append(sethares_pair(f[i], f[j], a[i], a[j]).sum())
    return np.array(values)


def loudness_change_series(y, sr):
    """Size of every frame-to-frame loudness jump (dB), ~23 ms apart."""
    import librosa
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    db = np.maximum(db, db.max() - 60)          # ignore near-silence
    return np.abs(np.diff(db))


def onset_change_series(y, sr, window=2.0):
    """Change in onsets-per-second between consecutive 2-second windows."""
    import librosa
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    n_win = int((len(y) / sr) // window)
    if n_win < 2:
        return np.array([])
    counts = np.histogram(onsets, bins=n_win, range=(0, n_win * window))[0]
    return np.abs(np.diff(counts / window))


def contrast_series(y, sr):
    """Spectral contrast per frame, averaged over the frequency bands."""
    import librosa
    return librosa.feature.spectral_contrast(y=y, sr=sr).mean(axis=0)


def original_features(y, sr):
    """The four feature curves, each summarized by its 90th (contrast: 10th) percentile."""
    curves = {"dissonance": dissonance_frames(y, sr),
              "loudness_change": loudness_change_series(y, sr),
              "onset_change": onset_change_series(y, sr),
              "contrast": contrast_series(y, sr)}
    out = {}
    for name, v in curves.items():
        pct = 10 if name == "contrast" else 90
        out[f"{name}_p{pct}"] = float(np.percentile(v, pct)) if len(v) else 0.0
    return out
