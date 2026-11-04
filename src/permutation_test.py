#!/usr/bin/env python3
"""
Are the classifier's scores above chance? Permutation test on cached features.

    python3 permutation_test.py features.csv
    python3 permutation_test.py features.csv --n 1000 --jobs 4

Shuffles genre labels across whole films, within each era bin, then reruns the
same classifier and folds as extract_and_classify.py. Shuffling whole films
keeps clips from one film together, so the null reflects how few independent
films there are rather than how many clips. Shuffling within era keeps the
era mix of every class identical, as in the real sample.

Reports, per feature condition, observed macro-F1 against the null, and how
large a gap between conditions arises by chance.

Writes permutation_results.csv: one row per permutation (observed is row 0).

Needs: numpy pandas scikit-learn joblib
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261103
N_SPLITS = 5


def score(X, y, groups):
    """Mean macro-F1 across folds, the same way extract_and_classify.py does it."""
    scores = []
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        scores.append(f1_score(y[te], clf.predict(X[te]), average="macro"))
    return float(np.mean(scores))


def shuffled_labels(df, films, rng):
    """Genre per clip after shuffling genres across films within each era."""
    new = {}
    for _, group in films.groupby("era"):
        new.update(zip(group["imdb_id"], rng.permutation(group["genre"].values)))
    return df["imdb_id"].map(new).values


def one_run(df, films, matrices, groups, seed):
    y = shuffled_labels(df, films, np.random.default_rng(seed))
    return {name: score(X, y, groups) for name, X in matrices.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", help="features.csv from extract_and_classify.py")
    ap.add_argument("--n", type=int, default=1000, help="number of permutations")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="permutation_results.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.features).dropna(subset=["genre"])
    films = df.drop_duplicates("imdb_id")[["imdb_id", "genre", "era"]]
    groups = df["imdb_id"].values

    ctl = [c for c in df.columns if c.startswith("ctl_")]
    tim = [c for c in df.columns if c.startswith(("mfcc", "dmfcc", "tim_"))]
    matrices = {
        name: df[cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
        for name, cols in {"control": ctl, "timbral": tim, "both": ctl + tim}.items()
    }

    observed = {n: score(X, df["genre"].values, groups) for n, X in matrices.items()}

    seeds = np.random.SeedSequence(SEED).generate_state(args.n)
    null = pd.DataFrame(Parallel(n_jobs=args.jobs)(
        delayed(one_run)(df, films, matrices, groups, int(s)) for s in seeds))

    results = pd.concat([pd.DataFrame([observed]), null], ignore_index=True)
    results.insert(0, "run", ["observed"] + [f"perm{i}" for i in range(len(null))])
    results.to_csv(args.out, index=False)

    def p_value(null_values, obs):
        return (1 + int((null_values >= obs).sum())) / (1 + len(null_values))

    print(f"{len(df)} clips, {len(films)} films, {args.n} permutations\n")
    print(f"  {'condition':<9} {'observed':>8} {'null mean':>9} {'null 95th':>9} {'p':>7}")
    for name, obs in observed.items():
        print(f"  {name:<9} {obs:>8.3f} {null[name].mean():>9.3f} "
              f"{null[name].quantile(0.95):>9.3f} {p_value(null[name], obs):>7.3f}")

    print("\nGap between conditions (one-sided: first beats second by this much):")
    for a, b in [("timbral", "control"), ("both", "control")]:
        obs, gap = observed[a] - observed[b], null[a] - null[b]
        print(f"  {a} - {b:<8} {obs:+.3f}  chance 95% range "
              f"{gap.quantile(0.025):+.3f} to {gap.quantile(0.975):+.3f}  "
              f"p = {p_value(gap, obs):.3f}")


if __name__ == "__main__":
    main()
