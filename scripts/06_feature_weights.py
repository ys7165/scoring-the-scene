#!/usr/bin/env python3
"""
FEATURE ANALYSIS, learned feature weights (joint model): one logistic regression across
films of genre on all 9 standardized musical features + era, with negligible
regularization (C = 1e6); 95% intervals from 2000 bootstrap resamples of films (within
class).

    python scripts/06_feature_weights.py
Writes results/feature_weights.csv.
"""
import _common  # noqa: F401
import pandas as pd

from scoring_the_scene import data, paths, stats


def main():
    paths.ensure_dirs()
    clips = data.load_clips()
    films, X, y, feats = data.film_table(clips, "music", "clips")
    b, lo, hi = stats.joint_weights(films, X, y)
    res = pd.DataFrame({"feature": feats, "weight": b, "lo": lo, "hi": hi})
    res["independent_contribution"] = (res["lo"] > 0) | (res["hi"] < 0)
    res.to_csv(paths.RESULTS / "feature_weights.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(films)} films")
    print(res.sort_values("weight", key=abs, ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
