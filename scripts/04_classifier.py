#!/usr/bin/env python3
"""
MODEL RESULTS: logistic regression, 5-fold cross-validation over films repeated 5 times,
scored at the film level (clip logits -> song means -> film means; each film's
predictions averaged over the 5 repeats).

    python scripts/04_classifier.py

Table 1 (feature sets, whole clips = condition A): 4 original, 9 musical, 9 + 4 combined.
Table 2 (9 musical features): condition A (whole clips) and B (10 s windows).
95% intervals: film-level bootstrap (2000 resamples within class).
Writes results/classifier_feature_sets.csv, results/classifier_conditions.csv,
the film-level predictions (results/films_<run>.csv) and mean standardized weights
(results/weights_<run>.csv).
"""
import _common  # noqa: F401
import pandas as pd

from scoring_the_scene import classify, data, paths

RUNS = {  # name: (feature sets, unit)
    "original_A": (["original"], "clips"),
    "music_A": (["music"], "clips"),
    "music+original_A": (["music", "original"], "clips"),
    "music_B": (["music"], "windows"),
}


def main():
    paths.ensure_dirs()
    clips = data.load_clips()
    films = clips.drop_duplicates("imdb_id")[["imdb_id", "genre", "era"]].reset_index(drop=True)
    print(f"cross-validation: {len(films)} films, 5 folds x 5 repeats")
    res, tables = {}, {}
    for name, (sets, unit) in RUNS.items():
        units, feats = data.units_with_features(clips, sets, unit)
        m, f, w = classify.cross_validate(units, feats, films)
        res[name], tables[name] = m, f
        f.to_csv(paths.RESULTS / f"films_{name}.csv", index=False)
        w.rename("mean_standardized_weight").to_csv(paths.RESULTS / f"weights_{name}.csv")
        print(f"  {name:<18} {len(feats):>2} features  {unit:<7}  film AUC {m['film_auc']:.3f}")

    boot = classify.bootstrap_auc(tables, ref="music_A")
    rows = []
    for name in RUNS:
        sets, unit = RUNS[name]
        rows.append({"run": name, "feature_set": " + ".join(sets), "features": len(sum((data.FEATURE_SETS[s] for s in sets), [])),
                     "condition": "A: whole clips" if unit == "clips" else "B: 10 s windows",
                     **res[name], "film_auc_lo": boot[name]["film_auc_lo"], "film_auc_hi": boot[name]["film_auc_hi"]})
    out = pd.DataFrame(rows)
    out[out["run"] != "music_B"].to_csv(paths.RESULTS / "classifier_feature_sets.csv", index=False)
    out[out["feature_set"] == "music"].to_csv(paths.RESULTS / "classifier_conditions.csv", index=False)
    show = ["run", "features", "film_auc", "film_auc_lo", "film_auc_hi", "film_acc", "film_logloss",
            "song_auc", "film_auc_repeat_mean", "film_auc_repeat_sd"]
    pd.set_option("display.width", 200)
    print("\n" + out[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
