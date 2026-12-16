"""The sample, its analysis units (whole clips or 10 s windows), and cached feature extraction."""
import os

import numpy as np
import pandas as pd

from . import paths
from .audio import WIN_S, load

FEATURE_SETS = {
    "music": ["key_clarity", "major_minor", "chroma_entropy", "harmonic_change", "register_median",
              "register_spread", "low_share", "tremolo", "pulse_clarity"],
    "original": ["dissonance_p90", "loudness_change_p90", "onset_change_p90", "contrast_p10"],
}


def load_clips(clips_csv=None, audio_dir=None, classes=paths.CLASSES, strict=True):
    """One row per clip of the sample, in file order (the order fixes the CV folds).
    label = 1 for the first class (comedy)."""
    import soundfile as sf
    c = pd.read_csv(clips_csv or paths.CLIPS_CSV)
    c = c[c["genre"].isin(classes)].copy()
    audio_dir = audio_dir or paths.AUDIO
    c["path"] = [str(audio_dir / f"{i}.wav") for i in c["clip_id"]]
    present = c["path"].map(os.path.exists)
    if (~present).any():
        msg = (f"{int((~present).sum())} of {len(c)} clips are missing from {audio_dir} "
               f"(run scripts/02_get_audio.py). Results would not cover the full sample.")
        if strict:
            raise SystemExit(msg)
        print("WARNING:", msg)
    c = c[present].copy()
    c["file_s"] = [sf.info(p).duration for p in c["path"]]
    c = c[c["file_s"] >= WIN_S]
    c["label"] = (c["genre"] == classes[0]).astype(int)
    return c.reset_index(drop=True)


def whole_clips(c):
    return c.assign(start_s=0.0, dur_s=c["file_s"])


def windows(c):
    """Non-overlapping 10 s windows covering each clip, plus one aligned to the end
    if more than 1 s would be left over."""
    rows = []
    for r in c.to_dict("records"):
        starts = list(np.arange(0.0, r["file_s"] - WIN_S + 1e-9, WIN_S))
        if r["file_s"] - (starts[-1] + WIN_S) > 1.0:
            starts.append(r["file_s"] - WIN_S)
        rows += [{**r, "start_s": round(float(s), 3), "dur_s": WIN_S} for s in starts]
    return pd.DataFrame(rows)


def featurize(y, sr, feature_set):
    if feature_set == "music":
        from .features_music import music_features
        return music_features(y, sr)
    if feature_set == "original":
        from .features_original import original_features
        return original_features(y, sr)
    raise ValueError(feature_set)


def _one(task, feature_set):
    try:
        y, sr = load(task["path"], task["start_s"], task["dur_s"])
        return {"clip_id": task["clip_id"], "start_s": task["start_s"], **featurize(y, sr, feature_set)}
    except Exception as e:  # keep going; reported at the end
        return {"clip_id": task["clip_id"], "start_s": task["start_s"], "_error": str(e)}


def cache_path(feature_set, unit):
    return paths.CACHE / f"features_{feature_set}_{unit}.csv"


def _warm_up(feature_set):
    """Run the feature code once in this process before the parallel workers start.
    librosa's numba functions are compiled and cached to disk on first use; if several
    workers do that at the same time they can read a half-written cache file and crash
    (seen as a segmentation fault in librosa.util.peak_pick). Compiling once here first
    means the workers only load the finished cache. Results are unaffected."""
    from .audio import SR
    y = np.random.default_rng(0).standard_normal(int(SR * 12)).astype(np.float32) * 0.1
    featurize(y, SR, feature_set)


def extract(units, feature_set, unit, jobs=-1):
    """Features for every unit (clip_id, start_s), cached in cache/features_<set>_<unit>.csv.
    Returns the units with their feature columns."""
    cache = cache_path(feature_set, unit)
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["clip_id", "start_s"])
    key = lambda d: d["clip_id"].astype(str) + "@" + d["start_s"].round(3).astype(str)
    todo = units[~key(units).isin(set(key(have)))] if len(have) else units
    if len(todo):
        from joblib import Parallel, delayed
        print(f"  extracting {feature_set} features for {len(todo)} {unit} -> {cache.relative_to(paths.ROOT)}")
        _warm_up(feature_set)
        rows = Parallel(n_jobs=jobs, verbose=5)(delayed(_one)(r, feature_set) for r in todo.to_dict("records"))
        new = pd.DataFrame(rows)
        if "_error" in new:
            bad = new["_error"].notna()
            if bad.any():
                print(f"  {int(bad.sum())} units failed, e.g. {new.loc[bad, '_error'].iloc[0]}")
            new = new[~bad].drop(columns="_error")
        have = pd.concat([have, new], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache, index=False)
    have = have.assign(start_s=have["start_s"].round(3))
    return units.assign(start_s=units["start_s"].round(3)).merge(have, on=["clip_id", "start_s"], how="inner")


def units_with_features(clips, feature_sets, unit, jobs=-1):
    """Units ('clips' or 'windows') with the columns of one or more feature sets."""
    base = whole_clips(clips) if unit == "clips" else windows(clips)
    out = None
    for fs in feature_sets:
        u = extract(base, fs, unit, jobs)
        if out is None:
            out = u
        else:
            new = [c for c in u.columns if c not in out.columns]
            out = out.merge(u[["clip_id", "start_s"] + new], on=["clip_id", "start_s"], how="inner")
    feats = [f for fs in feature_sets for f in FEATURE_SETS[fs]]
    return out, feats


def film_table(clips, feature_set="music", unit="clips", jobs=-1):
    """One row per film: each feature averaged over the film's clips within a song, then
    over its songs. Returns films (imdb_id, genre, era), X (films x features), y (1 = comedy)."""
    units, feats = units_with_features(clips, [feature_set], unit, jobs)
    films = clips.drop_duplicates("imdb_id")[["imdb_id", "genre", "era"]].reset_index(drop=True)
    songs = units.groupby("song_id").agg(**{c: (c, "mean") for c in feats}, imdb_id=("imdb_id", "first"))
    X = songs.groupby("imdb_id")[feats].mean()
    lab = units.groupby("imdb_id")["label"].first()
    films = films[films["imdb_id"].isin(X.index)].reset_index(drop=True)
    return films, X.loc[films["imdb_id"]].values, lab.loc[films["imdb_id"]].values.astype(int), feats
