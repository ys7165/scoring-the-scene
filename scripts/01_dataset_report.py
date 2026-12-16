#!/usr/bin/env python3
"""
DATASET tables: the class rules (eligible and used films per era) and the exclusions,
recomputed from OSSL-v2's metadata.csv and clip listing.

    python scripts/01_dataset_report.py

Each film is counted under the first rule it fails, in this order:
    duplicate IMDb id (the listing with the most usable clips is kept; ties: the most
    usable music; one tie follows the original run, see KEPT_LISTING), silent (< 1928),
    1960 or later, musical / music, Comedy + Drama tags, neither class, < 30 s of usable music
Usable music = total length of the film's clips that are at least 10 s long.
Also checks that every film of data/sample/films.csv is eligible under these rules.
Writes results/dataset_rules.csv and results/dataset_excluded.csv.
"""
import _common  # noqa: F401
from collections import defaultdict

import pandas as pd

from scoring_the_scene import paths

MUSICAL = {"Musical", "Music"}
MIN_CLIP_S, MIN_MUSIC_S = 10.0, 30.0
ORDER = ["Duplicate IMDb id", "Silent (< 1928)", "1960 or later", "Musical / Music",
         "Comedy + Drama tags", "Neither class (no Comedy or Drama tag)", "Less than 30 s of usable music"]


def norm_genres(raw):
    return {g.strip() for g in str(raw).replace("[", "").replace("]", "").replace("'", "")
            .replace('"', "").split(",") if g.strip()}


def norm_year(raw):
    digits = "".join(ch for ch in str(raw) if ch.isdigit())[:4]
    return int(digits) if len(digits) == 4 and 1880 <= int(digits) <= 2100 else None


def era_of(y):
    return "1928-39" if 1928 <= y <= 1939 else ("1940-59" if 1940 <= y <= 1959 else None)


# The original pipeline (build_sample_m30.py) deduplicated with pandas' default sort, which
# breaks ties arbitrarily. Only one tie changes eligibility: The Phantom Empire (1935) has two
# listings with 2 usable clips each; the original kept listing 603 (21.6 s of usable music, so
# the film fails the 30 s rule) rather than 597 (32.5 s). The drama sample was drawn from that
# pool (450 eligible dramas), so I keep the same listing here to describe it exactly.
KEPT_LISTING = {"tt0026867": 603}


def main():
    paths.ensure_dirs()
    lst = pd.read_csv(paths.CLIP_LISTING_CSV)
    p = lst["clip_id"].astype(str).str.rsplit("_", n=2, expand=True)
    lst["dur"] = (p[2].astype(int) - p[1].astype(int)) / 100
    lst = lst[lst["dur"] >= MIN_CLIP_S]
    n_clips, secs = defaultdict(int), defaultdict(float)
    for s, mv, d in zip(lst["ossl_split"].astype(str), lst["movie_id"].astype(str), lst["dur"]):
        n_clips[(s, mv)] += 1
        secs[(s, mv)] += d

    m = pd.read_csv(paths.METADATA_CSV)
    print(f"films in metadata.csv: {len(m)}")
    m["g"] = m["genres"].map(norm_genres)
    m["y"] = m["year"].map(norm_year)
    m["n"] = [n_clips[(str(s), str(i))] for s, i in zip(m["split"], m["movie_id"])]
    m["music_s"] = [secs[(str(s), str(i))] for s, i in zip(m["split"], m["movie_id"])]
    m["key"] = m["imdb_id"].fillna("").astype(str)
    m.loc[m["key"] == "", "key"] = "movie_" + m["movie_id"].astype(str)
    # one listing per IMDb id: the most usable clips, ties broken by the most usable music
    m = m.sort_values(["n", "music_s"], ascending=False, kind="mergesort")
    # ...except where the original sample was drawn with a different listing (see KEPT_LISTING)
    for imdb, movie_id in KEPT_LISTING.items():
        first = (m["key"] == imdb) & (m["movie_id"] == movie_id)
        m = pd.concat([m[first], m[~first]])
    dup = m.duplicated("key")

    def reason(r, d):
        g = r.g
        if d:
            return ORDER[0]
        if r.y is None or pd.isna(r.y):
            return "No release year"
        if r.y < 1928:
            return ORDER[1]
        if r.y >= 1960:
            return ORDER[2]
        if g & MUSICAL:
            return ORDER[3]
        if "Comedy" in g and "Drama" in g:
            return ORDER[4]
        if "Comedy" not in g and "Drama" not in g:
            return ORDER[5]
        if r.music_s < MIN_MUSIC_S:
            return ORDER[6]
        return "eligible"

    m["why"] = [reason(r, d) for r, d in zip(m.itertuples(), dup)]
    m["class"] = m["g"].map(lambda g: "comedy" if "Comedy" in g else "drama")
    el = m[m["why"] == "eligible"].copy()
    el["era"] = el["y"].map(era_of)

    films = pd.read_csv(paths.FILMS_CSV)
    not_eligible = set(films["imdb_id"].astype(str)) - set(el["imdb_id"].astype(str))
    if not_eligible:
        raise SystemExit(f"{len(not_eligible)} sample films are not eligible under these rules: {sorted(not_eligible)[:5]}")
    used = films.groupby(["genre", "era"]).size()

    rows = []
    for cls in ("comedy", "drama"):
        for era in ("1928-39", "1940-59"):
            rows.append({"class": cls, "era": era, "eligible": int(((el["class"] == cls) & (el["era"] == era)).sum()),
                         "used": int(used.get((cls, era), 0))})
        rows.append({"class": cls, "era": "total", "eligible": int((el["class"] == cls).sum()),
                     "used": int(used.get(cls, pd.Series(dtype=int)).sum())})
    rules = pd.DataFrame(rows)
    counts = m["why"].value_counts()
    ex = pd.DataFrame({"reason": ORDER, "films": [int(counts.get(r, 0)) for r in ORDER]})
    if counts.get("No release year", 0):
        ex.loc[len(ex)] = ["No release year", int(counts["No release year"])]
    ex.loc[len(ex)] = ["Total excluded", int(ex["films"].sum())]

    rules.to_csv(paths.RESULTS / "dataset_rules.csv", index=False)
    ex.to_csv(paths.RESULTS / "dataset_excluded.csv", index=False)
    print("\nRULES (eligible / used films)\n" + rules.to_string(index=False))
    print("\nEXCLUDED\n" + ex.to_string(index=False))
    print(f"\neligible films: {len(el)} ({(el['class'] == 'comedy').sum()} comedy, {(el['class'] == 'drama').sum()} drama); "
          f"all {len(films)} sample films are eligible")
    nz = m[m["why"] == ORDER[5]]["g"].explode().value_counts()
    print("most common tags among 'neither class':", ", ".join(nz.index[:21]))


if __name__ == "__main__":
    main()
