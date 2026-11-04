#!/usr/bin/env python3
"""
Extract features from the downloaded clips, then classify genre.

    python3 extract_and_classify.py clips_index.csv

Caches features in features.csv - delete that file to re-extract.

Runs three feature conditions through logistic regression with GroupKFold
grouped by imdb_id, so no film ever appears in both train and test:

    control   loudness, dynamic range, spectral centroid, onset rate
              -> can production style alone predict genre?
    timbral   MFCC means/stds + spectral statistics
    both      the two concatenated

Reports macro-F1 mean +/- sd across folds and writes a confusion matrix.

Needs: librosa numpy pandas scikit-learn matplotlib
       (pyloudnorm optional - falls back to RMS normalization)
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SR = 22050
N_MFCC = 20
TARGET_LUFS = -23.0

try:
    import pyloudnorm
    HAVE_LOUDNORM = True
except ImportError:
    HAVE_LOUDNORM = False


def normalize(y, sr):
    """Loudness-normalize so absolute level can't be a shortcut."""
    if HAVE_LOUDNORM and len(y) > sr * 0.4:
        try:
            meter = pyloudnorm.Meter(sr)
            loudness = meter.integrated_loudness(y)
            if np.isfinite(loudness):
                return pyloudnorm.normalize.loudness(y, loudness, TARGET_LUFS)
        except Exception:
            pass
    rms = np.sqrt(np.mean(y ** 2))
    return y / rms * 0.1 if rms > 1e-8 else y


def control_features(y, sr):
    """Five deliberately dumb measures. The Clever Hans check."""
    import librosa
    rms = librosa.feature.rms(y=y)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    dur = max(len(y) / sr, 1e-6)
    return {
        "ctl_rms_mean": float(np.mean(rms_db)),
        "ctl_dyn_range": float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5)),
        "ctl_centroid_mean": float(np.mean(centroid)),
        "ctl_centroid_std": float(np.std(centroid)),
        "ctl_onset_rate": float(len(onsets) / dur),
    }


def timbral_features(y, sr):
    """MFCCs plus a few spectral shape statistics, pooled over the clip."""
    import librosa
    out = {}
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    d_mfcc = librosa.feature.delta(mfcc)
    for i in range(N_MFCC):
        out[f"mfcc{i}_mean"] = float(np.mean(mfcc[i]))
        out[f"mfcc{i}_std"] = float(np.std(mfcc[i]))
        out[f"dmfcc{i}_mean"] = float(np.mean(d_mfcc[i]))
    for name, fn in (
        ("bandwidth", librosa.feature.spectral_bandwidth),
        ("rolloff", librosa.feature.spectral_rolloff),
        ("flatness", lambda y, sr: librosa.feature.spectral_flatness(y=y)),
    ):
        try:
            v = fn(y=y, sr=sr)[0]
            out[f"tim_{name}_mean"] = float(np.mean(v))
            out[f"tim_{name}_std"] = float(np.std(v))
        except Exception:
            out[f"tim_{name}_mean"] = 0.0
            out[f"tim_{name}_std"] = 0.0
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    out["tim_zcr_mean"] = float(np.mean(zcr))
    return out


def extract(index_csv, cache="features.csv"):
    if os.path.exists(cache):
        print(f"Using cached features in {cache} (delete it to re-extract)")
        return pd.read_csv(cache)

    import librosa
    idx = pd.read_csv(index_csv)
    print(f"Extracting features from {len(idx)} clips...")
    if not HAVE_LOUDNORM:
        print("  (pyloudnorm not installed - using RMS normalization; "
              "pip install pyloudnorm for proper LUFS)")

    rows, failed = [], 0
    for i, r in idx.iterrows():
        path = r["path"]
        if not isinstance(path, str) or not os.path.exists(path):
            failed += 1
            continue
        try:
            y, sr = librosa.load(path, sr=SR, mono=True)
            if len(y) < sr * 0.5:
                failed += 1
                continue
            y = normalize(y, sr)
            feats = {**control_features(y, sr), **timbral_features(y, sr)}
            feats.update({
                "clip_id": r["clip_id"], "movie_id": r["movie_id"],
                "imdb_id": r["imdb_id"],
                "genre": r["genre"], "era": r.get("era", ""),
                "year": r.get("year", ""), "duration": len(y) / sr,
            })
            rows.append(feats)
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"  failed on {os.path.basename(str(path))}: {e}")
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(idx)}")

    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    print(f"Extracted {len(df)} clips ({failed} failed) -> {cache}")
    return df


def classify(df, out_fig="confusion_matrix.png"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score, confusion_matrix, classification_report
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "imdb_id" not in df.columns:
        sys.exit("Features have no imdb_id, so folds can't be grouped by film. "
                 "Delete the cached features and re-extract.")

    df = df.dropna(subset=["genre"])
    genres = sorted(df["genre"].unique())
    groups = df["imdb_id"].values
    y = df["genre"].values

    ctl = [c for c in df.columns if c.startswith("ctl_")]
    tim = [c for c in df.columns if c.startswith(("mfcc", "dmfcc", "tim_"))]
    conditions = {"control": ctl, "timbral": tim, "both": ctl + tim}

    n_films = df["imdb_id"].nunique()
    n_splits = min(5, n_films // len(genres)) or 2
    print(f"\n{len(df)} clips, {n_films} films, {len(genres)} genres")
    print(f"Chance macro-F1 ~ {1/len(genres):.2f}; GroupKFold, {n_splits} folds, "
          f"grouped by film\n")

    results, best = {}, (None, -1, None, None)
    for name, cols in conditions.items():
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
        scores, all_true, all_pred = [], [], []
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=3000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            scores.append(f1_score(y[te], pred, average="macro"))
            all_true.extend(y[te])
            all_pred.extend(pred)
        m, s = float(np.mean(scores)), float(np.std(scores))
        results[name] = (m, s)
        print(f"  {name:<9} macro-F1 {m:.3f} +/- {s:.3f}  ({len(cols)} features)")
        if m > best[1]:
            best = (name, m, all_true, all_pred)

    print(f"\nBest condition: {best[0]}\n")
    print(classification_report(best[2], best[3], zero_division=0))

    cm = confusion_matrix(best[2], best[3], labels=genres)
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(genres)), genres, rotation=35, ha="right")
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"{best[0]} features — macro-F1 "
                 f"{results[best[0]][0]:.2f} ± {results[best[0]][1]:.2f}\n"
                 f"film-held-out, {n_splits}-fold", fontsize=11)
    for i in range(len(genres)):
        for j in range(len(genres)):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "#333", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of actual class")
    fig.tight_layout()
    fig.savefig(out_fig, dpi=200)
    print(f"Confusion matrix -> {out_fig}")

    ctl_m, both_m = results["control"][0], results["both"][0]
    print("\nRead it this way:")
    print(f"  control alone {ctl_m:.3f} vs nominal chance {1/len(genres):.2f}: if real, "
          f"that signal is production style, not composition")
    print(f"  timbral minus control {results['timbral'][0] - ctl_m:+.3f}, "
          f"both minus control {both_m - ctl_m:+.3f}: the gap is your actual finding")
    print("  none of these are significance tests; run permutation_test.py on "
          "the features before claiming a score or gap is real")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("index", help="clips_index.csv from download_clips.py")
    ap.add_argument("--cache", default="features.csv")
    ap.add_argument("--fig", default="confusion_matrix.png")
    args = ap.parse_args()
    df = extract(args.index, args.cache)
    if len(df) < 20:
        sys.exit("Too few clips extracted to classify.")
    classify(df, args.fig)
