#!/usr/bin/env python3
"""
Build a genre- and era-balanced, film-held-out sample from OSSL-v2 metadata.csv.

    python build_sample.py OSSL-v2/metadata.csv

Writes:
    sample_films.csv   one row per selected film: movie_id, imdb_id, genre, year,
                       era, clip_budget, split  (this is your manifest)
    sample_report.txt  the counts, for your slides
    clip_listing.csv   next to metadata.csv: every clip in the dataset, fetched
                       once from the Hub - delete it to re-fetch

Design decisions, all changeable at the top:
  - 4 classes, one label each. Films carrying more than one target genre are
    dropped, because "is this horror or comedy" is not a question the audio
    can answer if you can't answer it either.
  - pre-1960 only, split into two era bins. The 1960+ bin is discarded because
    romance has only 20 films there, which would cap every class at 20.
  - Equal films per (genre, era) cell, so release era cannot correlate with
    the label.
  - A per-film clip cap, so one long film can't dominate its class.
  - Clips shorter than MIN_SPAN don't count towards a film, the same rule
    download_clips.py applies, so every selected film can fill its clip budget.
  - One row per IMDb id. OSSL-v2 lists some films under several movie_ids, which
    would otherwise put the same film on both sides of a split.
"""

import os
import sys
import csv
import random
from collections import defaultdict

from download_clips import MIN_SPAN, list_all_clips, span_of

TARGET_GENRES = ["Horror", "Action", "Romance", "Comedy"]
ERA_BINS = [(0, 1939, "pre-1940"), (1940, 1959, "1940-59")]
CLIP_CAP_PER_FILM = 12      # max clips taken from any one film
SEED = 20261015             # fixed so the sample is reproducible


def norm_genres(raw):
    return [g.strip() for g in str(raw).replace("[", "").replace("]", "")
            .replace("'", "").replace('"', "").split(",") if g.strip()]


def norm_year(raw):
    digits = "".join(ch for ch in str(raw) if ch.isdigit())[:4]
    return int(digits) if len(digits) == 4 and 1880 <= int(digits) <= 2100 else None


def era_of(year):
    if year is None:
        return None
    for lo, hi, label in ERA_BINS:
        if lo <= year <= hi:
            return label
    return None


def usable_clip_counts(cache):
    """(ossl_split, movie_id) -> number of clips at least MIN_SPAN long."""
    if not os.path.exists(cache):
        print("Listing clips from the Hub (about a minute)...")
        with open(cache, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ossl_split", "movie_id", "clip_id"])
            w.writerows(list_all_clips())

    counts = defaultdict(int)
    with open(cache, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            span = span_of(row["clip_id"])
            if span is not None and span >= MIN_SPAN:
                counts[(row["ossl_split"], row["movie_id"])] += 1
    return counts


def main(path):
    random.seed(SEED)

    usable = usable_clip_counts(os.path.join(os.path.dirname(path), "clip_listing.csv"))

    by_imdb = {}                # imdb_id -> film dict with the most usable clips
    cells = defaultdict(list)   # (genre, era) -> [film dicts]
    dropped_multi = 0
    dropped_era = 0
    dropped_dup = 0
    dropped_short = 0
    total = 0

    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            genres = norm_genres(row.get("genres", ""))
            hits = [g for g in genres if g in TARGET_GENRES]
            if len(hits) != 1:
                if len(hits) > 1:
                    dropped_multi += 1
                continue
            year = norm_year(row.get("year"))
            era = era_of(year)
            if era is None:
                dropped_era += 1
                continue
            film = {
                "movie_id": row.get("movie_id", ""),
                "imdb_id": row.get("imdb_id", ""),
                "title": row.get("movie_title", ""),
                "genre": hits[0],
                "year": year,
                "era": era,
                "n_clips": usable[(row.get("split", ""), row.get("movie_id", ""))],
                "their_split": row.get("split", ""),
            }
            key = film["imdb_id"] or film["movie_id"]
            if key in by_imdb:
                dropped_dup += 1
                if film["n_clips"] <= by_imdb[key]["n_clips"]:
                    continue
            by_imdb[key] = film

    for film in by_imdb.values():
        if film["n_clips"] < 3:
            dropped_short += 1
            continue
        cells[(film["genre"], film["era"])].append(film)

    # the binding constraint: smallest cell decides every cell
    sizes = {k: len(v) for k, v in cells.items()}
    per_cell = min(sizes.values()) if sizes else 0

    selected = []
    for (genre, era), films in sorted(cells.items()):
        # prefer films with enough clips to fill the cap, then sample
        films.sort(key=lambda d: -min(d["n_clips"], CLIP_CAP_PER_FILM))
        pool = films[:max(per_cell * 2, per_cell)]
        pick = random.sample(pool, per_cell)
        for d in pick:
            d["clip_budget"] = min(d["n_clips"], CLIP_CAP_PER_FILM)
            selected.append(d)

    # film-held-out split: 70/30 by film, stratified within each cell
    by_cell = defaultdict(list)
    for d in selected:
        by_cell[(d["genre"], d["era"])].append(d)
    for cell, films in by_cell.items():
        random.shuffle(films)
        cut = int(round(len(films) * 0.7))
        for i, d in enumerate(films):
            d["split"] = "train" if i < cut else "test"

    with open("sample_films.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["movie_id", "imdb_id", "title", "genre", "year",
                                          "era", "n_clips", "clip_budget",
                                          "split", "their_split"])
        w.writeheader()
        for d in sorted(selected, key=lambda d: (d["genre"], d["era"], d["year"])):
            w.writerow(d)

    lines = []
    lines.append(f"Films in metadata.csv: {total}")
    lines.append(f"Dropped, >1 target genre: {dropped_multi}")
    lines.append(f"Dropped, outside era bins: {dropped_era}")
    lines.append(f"Dropped, repeat of a film already listed (same IMDb id): {dropped_dup}")
    lines.append(f"Dropped, fewer than 3 clips of at least {MIN_SPAN / 100:g} s: {dropped_short}")
    lines.append("")
    lines.append("Available per cell (genre x era), single-label only:")
    for k in sorted(sizes):
        lines.append(f"  {k[0]:<10} {k[1]:<10} {sizes[k]:>4} films")
    lines.append("")
    lines.append(f"Binding constraint -> {per_cell} films per cell")
    lines.append(f"Clip cap per film  -> {CLIP_CAP_PER_FILM}")
    lines.append("")
    lines.append("SELECTED:")
    tot_clips = 0
    for g in TARGET_GENRES:
        gc = [d for d in selected if d["genre"] == g]
        c = sum(d["clip_budget"] for d in gc)
        tot_clips += c
        tr = sum(1 for d in gc if d["split"] == "train")
        lines.append(f"  {g:<10} {len(gc):>3} films  {c:>5} clips "
                     f"({tr} train / {len(gc)-tr} test films)")
    lines.append("")
    lines.append(f"TOTAL: {len(selected)} films, {tot_clips} clips, "
                 f"chance = {1/len(TARGET_GENRES):.2f}")

    report = "\n".join(lines)
    print(report)
    with open("sample_report.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
