#!/usr/bin/env python3
"""
FEATURE ANALYSIS, per-feature tests: for each of the 9 musical features (whole clips,
averaged to songs, then films), fit  feature ~ genre + era  across films (OLS, HC3 robust
standard errors). Reports the comedy and drama means, the era-adjusted difference, its
standardized size d (difference / SD across all films) with 95% CI, and p.

    python scripts/05_feature_tests.py
Writes results/feature_tests.csv.
"""
import _common  # noqa: F401
import pandas as pd

from scoring_the_scene import data, paths, stats


def main():
    paths.ensure_dirs()
    clips = data.load_clips()
    units, feats = data.units_with_features(clips, ["music"], "clips")
    films = stats.film_means(units, feats).dropna()
    print(f"{len(films)} films (comedy {int(films['label'].sum())}, drama {int((1 - films['label']).sum())})")
    rows = []
    for f in feats:
        rows.append({"feature": f, "mean_comedy": films.loc[films["label"] == 1, f].mean(),
                     "mean_drama": films.loc[films["label"] == 0, f].mean(), **stats.class_effect(films, f)})
    res = pd.DataFrame(rows)
    res = res.sort_values("p")
    res.to_csv(paths.RESULTS / "feature_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[["feature", "mean_comedy", "mean_drama", "d", "d_lo", "d_hi", "p"]].to_string(index=False))


if __name__ == "__main__":
    main()
