"""
The nine musical features (computed per whole clip or per 10 s window).

Everything is computed after resampling to 8 kHz, i.e. a 4 kHz low-pass, so
recording bandwidth above 4 kHz cannot drive these features (fundamentals and
rhythm live below that).

    key_clarity      best correlation of the pitch-class profile with the 24
                     Krumhansl-Kessler key profiles (12 major, 12 minor)
    major_minor      best major minus best minor correlation
    chroma_entropy   entropy of the pitch-class distribution, scaled to 0-1
    harmonic_change  mean cosine distance between pitch-class profiles of
                     consecutive 0.5 s blocks
    register_median  energy-weighted pitch (MIDI number) per frame, median over
                     frames, C1-B6
    register_spread  energy-weighted pitch spread (semitones) per frame, median
                     over frames
    low_share        share of C1-B6 energy below C3 (MIDI 48)
    tremolo          share of the loudness envelope's modulation energy at
                     4-12 Hz (out of 0.5-15 Hz)
    pulse_clarity    highest normalized autocorrelation of onset strength at
                     lags 0.3-2 s (200-30 BPM)

Pitch and register features use only frames with at least 5% of the median frame
energy. Caveat: noise and separation artifacts flatten the pitch-class profile,
which lowers key clarity and raises chroma entropy.
"""
import numpy as np

SR_LOW = 8000                    # 4 kHz low-pass
FMIN_MIDI, N_BINS = 24, 72       # C1 .. B6 (top bin ~1976 Hz)
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES = ["key_clarity", "major_minor", "chroma_entropy", "harmonic_change", "register_median",
         "register_spread", "low_share", "tremolo", "pulse_clarity"]


def _key_corrs(pc):
    pc = pc - pc.mean()
    if not np.any(pc):
        return 0.0, 0.0
    out = []
    for prof in (MAJOR, MINOR):
        best = -1.0
        for k in range(12):
            r = np.corrcoef(pc, np.roll(prof, k))[0, 1]
            best = max(best, r)
        out.append(best)
    return out[0], out[1]


def music_features(y, sr):
    import librosa
    y = librosa.resample(y, orig_sr=sr, target_sr=SR_LOW)
    sr = SR_LOW
    if np.sqrt(np.mean(y ** 2)) < 1e-6:
        return dict.fromkeys(NAMES, 0.0)
    hop = 256                                                   # 32 ms
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(FMIN_MIDI),
                           n_bins=N_BINS, bins_per_octave=12)) ** 2
    energy = C.sum(axis=0)
    active = energy > 0.05 * np.median(energy[energy > 0]) if np.any(energy > 0) else energy > 0
    Ca = C[:, active] if active.any() else C

    # pitch class, from the CQT (folded to 12 classes)
    pcs = Ca.reshape(N_BINS // 12, 12, -1).sum(axis=0)          # (12, frames); bin 0 = C
    pc_mean = pcs.sum(axis=1)
    pc_dist = pc_mean / pc_mean.sum()
    maj, mnr = _key_corrs(pc_dist)
    entropy = float(-(pc_dist * np.log(pc_dist + 1e-12)).sum() / np.log(12))

    # harmonic change over 0.5 s blocks
    block = max(1, int(round(0.5 * sr / hop)))
    nb = pcs.shape[1] // block
    if nb >= 2:
        B = pcs[:, :nb * block].reshape(12, nb, block).sum(axis=2)
        B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
        hchange = float(np.mean(1 - (B[:, 1:] * B[:, :-1]).sum(axis=0)))
    else:
        hchange = 0.0

    # register
    midi = FMIN_MIDI + np.arange(N_BINS)
    w = Ca / (Ca.sum(axis=0, keepdims=True) + 1e-12)
    centre = (midi[:, None] * w).sum(axis=0)
    spread = np.sqrt(((midi[:, None] - centre) ** 2 * w).sum(axis=0))
    low_share = float(Ca[midi < 48].sum() / (Ca.sum() + 1e-12))

    # tremolo: modulation spectrum of the loudness envelope
    env = librosa.feature.rms(y=y, frame_length=512, hop_length=hop)[0]
    env = np.log(env + 1e-6)
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    f = np.fft.rfftfreq(len(env), d=hop / sr)
    band, total = (f >= 4) & (f <= 12), (f >= 0.5) & (f <= 15)
    tremolo = float(spec[band].sum() / (spec[total].sum() + 1e-12))

    # pulse clarity
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    oenv = oenv - oenv.mean()
    ac = librosa.autocorrelate(oenv)
    lag = np.arange(len(ac)) * hop / sr
    rng = (lag >= 0.3) & (lag <= 2.0)
    pulse = float(ac[rng].max() / ac[0]) if ac[0] > 0 and rng.any() else 0.0

    return {"key_clarity": float(max(maj, mnr)), "major_minor": float(maj - mnr),
            "chroma_entropy": entropy, "harmonic_change": hchange,
            "register_median": float(np.median(centre)), "register_spread": float(np.median(spread)),
            "low_share": low_share, "tremolo": tremolo, "pulse_clarity": pulse}
