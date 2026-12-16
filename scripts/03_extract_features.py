#!/usr/bin/env python3
"""
Extract and cache the features every later script needs:
    9 musical features per whole clip and per 10 s window   (cache/features_music_*.csv)
    4 original features per whole clip                       (cache/features_original_clips.csv)

    python scripts/03_extract_features.py [--jobs N]

Cached: rerunning only extracts what is missing.
"""
import _common  # noqa: F401
import argparse

from scoring_the_scene import data, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    args = ap.parse_args()
    paths.ensure_dirs()
    clips = data.load_clips()
    print(f"{clips['imdb_id'].nunique()} films, {len(clips)} clips")
    for fs, unit in (("music", "clips"), ("music", "windows"), ("original", "clips")):
        u, feats = data.units_with_features(clips, [fs], unit, args.jobs)
        print(f"{fs:<9} {unit:<8} {len(u)} units x {len(feats)} features")


if __name__ == "__main__":
    main()
