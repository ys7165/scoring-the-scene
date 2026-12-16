#!/usr/bin/env python3
"""
Compare results/ with the findings: the DATASET counts (exact) and every classifier,
per-feature-test and feature-weight number in reference_results/ (from the original HPC
run), printed side by side.

    python scripts/07_compare_with_reference.py
"""
import _common  # noqa: F401
import sys

import numpy as np
import pandas as pd

from scoring_the_scene import paths

R, REF = paths.RESULTS, paths.REFERENCE
TOL = 0.005      # reported precision (findings show 2-3 decimals)
rows = []


def check(what, ours, ref):
    rows.append({"result": what, "local": ours, "reference": ref, "abs_diff": abs(ours - ref)})


# DATASET section of the findings (counts, so they must match exactly)
DATASET_ELIGIBLE = {("comedy", "1928-39"): 63, ("comedy", "1940-59"): 128, ("comedy", "total"): 191,
                    ("drama", "1928-39"): 200, ("drama", "1940-59"): 250, ("drama", "total"): 450}
DATASET_USED = {("comedy", "1928-39"): 63, ("comedy", "1940-59"): 128, ("comedy", "total"): 191,
                ("drama", "1928-39"): 63, ("drama", "1940-59"): 128, ("drama", "total"): 191}
DATASET_EXCLUDED = {"Duplicate IMDb id": 30, "Silent (< 1928)": 193, "1960 or later": 235,
                    "Musical / Music": 199, "Comedy + Drama tags": 69,
                    "Neither class (no Comedy or Drama tag)": 371,
                    "Less than 30 s of usable music": 74, "Total excluded": 1171}


def main():
    rules = pd.read_csv(R / "dataset_rules.csv").set_index(["class", "era"])
    for key, n in DATASET_ELIGIBLE.items():
        check(f"dataset eligible {key[0]} {key[1]}", rules.loc[key, "eligible"], n)
    for key, n in DATASET_USED.items():
        check(f"dataset used {key[0]} {key[1]}", rules.loc[key, "used"], n)
    excl = pd.read_csv(R / "dataset_excluded.csv").set_index("reason")["films"]
    for reason, n in DATASET_EXCLUDED.items():
        check(f"dataset excluded: {reason}", excl.get(reason, -1), n)

    cls = pd.read_csv(R / "classifier_feature_sets.csv").set_index("run")
    con = pd.read_csv(R / "classifier_conditions.csv").set_index("run")
    ref_runs = {"original_A": ("cv5x5_hr4_peak_results.csv", "A"), "music_A": ("cv5x5_music_results.csv", "A"),
                "music+original_A": ("cv5x5_music_hr4_peak_results.csv", "A"), "music_B": ("cv5x5_music_results.csv", "B")}
    for run, (f, cond) in ref_runs.items():
        ref = pd.read_csv(REF / f).set_index("condition").loc[cond]
        ours = (con if run == "music_B" else cls).loc[run]
        for k in ("film_auc", "film_auc_lo", "film_auc_hi", "film_acc", "film_logloss", "song_auc",
                  "film_auc_repeat_mean", "film_auc_repeat_sd"):
            check(f"{run}: {k}", ours[k], ref[k])
    ft = pd.read_csv(R / "feature_tests.csv").set_index("feature")
    rft = pd.read_csv(REF / "feature_tests_music_clips.csv").set_index("feature")
    for f in rft.index:
        for k_ours, k_ref in (("mean_comedy", "mean_comedy"), ("mean_drama", "mean_drama"), ("d", "d"),
                              ("d_lo", "d_lo"), ("d_hi", "d_hi")):
            check(f"tests {f}: {k_ours}", ft.loc[f, k_ours], rft.loc[f, k_ref])
        check(f"tests {f}: log10 p", np.log10(ft.loc[f, "p"]), np.log10(rft.loc[f, "p"]))
    fw = pd.read_csv(R / "feature_weights.csv").set_index("feature")
    rfw = pd.read_csv(REF / "feature_weights_joint.csv").set_index("feature")
    for f in rfw.index:
        for k_ours, k_ref in (("weight", "joint_coef"), ("lo", "lo"), ("hi", "hi")):
            check(f"weights {f}: {k_ours}", fw.loc[f, k_ours], rfw.loc[f, k_ref])
    out = pd.DataFrame(rows)
    out["match"] = np.where(out["result"].str.startswith("dataset"), out["abs_diff"] == 0,
                            np.where(out["result"].str.contains("log10 p"), out["abs_diff"] < 0.05, out["abs_diff"] < TOL))
    out.to_csv(R / "comparison_with_reference.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(out.round(4).to_string(index=False))
    bad = out[~out["match"]]
    print(f"\n{len(out) - len(bad)} of {len(out)} reported numbers match the reference "
          f"(dataset counts exact; |difference| < {TOL}; p values within 0.05 in log10).")
    if len(bad):
        print("Differences:\n" + bad.round(4).to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
