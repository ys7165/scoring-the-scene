#!/usr/bin/env python3
"""
Explore OSSL-V2 metadata to decide whether a balanced sample is feasible.

Usage:
    python explore_ossl_metadata.py path/to/metadata.json

Handles .json (list of records, or dict keyed by clip id), .jsonl, .csv, .tsv.
Field names are guessed defensively, since the released format may differ from
what the paper shows -- the script prints the fields it actually found so you
can correct the candidate lists at the top if it guesses wrong.

Answers four questions:
  1. What genre labels exist, and how many clips / films carry each?
  2. How is release year distributed, overall and per target genre?
  3. How many films carry one clean genre label vs. several?
  4. Can I draw an era-balanced, film-held-out sample?
"""

import sys
import json
import csv
from collections import Counter, defaultdict
from pathlib import Path

# --- edit these if the label vocabulary printed in section 1 differs ---------
TARGET_GENRES = ["Horror", "Action", "Romance", "Comedy"]

ERA_BINS = [(0, 1959, "pre-1960"), (1960, 1989, "1960-89"), (1990, 2099, "1990+")]

# candidate field names, tried in order
F_GENRES = ["genres", "genre", "film_genres", "tmdb_genres", "imdb_genres"]
F_YEAR = ["release_year", "year", "releaseYear", "release_date", "date"]
F_TITLE = ["title", "film_title", "movie_title", "name"]
F_FILM_ID = ["imdb_id", "imdbId", "tconst", "film_id", "movie_id", "youtube_id"]


def pick(record, candidates):
    """Return the first present, non-empty field from candidates, else None."""
    for key in candidates:
        if key in record and record[key] not in (None, "", [], "nan"):
            return record[key]
    return None


def load(path):
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    if suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            records = []
            for key, value in data.items():
                if isinstance(value, dict):
                    value.setdefault("clip_id", key)
                    records.append(value)
            if records:
                return records
        raise ValueError("Unrecognized JSON structure -- open it by hand first")

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with open(path, newline="") as f:
            return list(csv.DictReader(f, delimiter=delim))

    raise ValueError(f"Don't know how to read {suffix}")


def norm_genres(raw):
    """Return a list of genre strings from whatever shape the field is in."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(g).strip() for g in raw if str(g).strip()]
    text = str(raw).strip()
    if text.startswith("["):  # stringified list
        try:
            return [str(g).strip() for g in json.loads(text.replace("'", '"'))]
        except Exception:
            text = text.strip("[]")
    for sep in ("|", ",", ";"):
        if sep in text:
            return [p.strip().strip("'\"") for p in text.split(sep) if p.strip()]
    return [text] if text else []


def norm_year(raw):
    if raw is None:
        return None
    text = str(raw)
    for i in range(max(1, len(text) - 3)):
        chunk = text[i:i + 4]
        if chunk.isdigit() and 1880 <= int(chunk) <= 2099:
            return int(chunk)
    return None


def era_of(year):
    if year is None:
        return "unknown"
    for low, high, label in ERA_BINS:
        if low <= year <= high:
            return label
    return "unknown"


def main(path):
    records = load(path)
    print(f"Loaded {len(records):,} clip records from {path}\n")
    if not records:
        return

    print("Fields present in the first record:")
    print("  " + ", ".join(sorted(str(k) for k in records[0].keys())) + "\n")

    clips_per_genre = Counter()
    films_per_genre = defaultdict(set)
    genre_vocab = Counter()
    label_count_per_film = {}
    film_year = {}
    film_genres = {}
    clips_per_film = Counter()
    missing_year = 0

    for rec in records:
        genres = norm_genres(pick(rec, F_GENRES))
        year = norm_year(pick(rec, F_YEAR))
        film = pick(rec, F_FILM_ID) or pick(rec, F_TITLE) or "UNKNOWN"

        clips_per_film[film] += 1
        if year is None:
            missing_year += 1
        else:
            film_year[film] = year
        film_genres[film] = genres
        label_count_per_film[film] = len(genres)

        for g in genres:
            genre_vocab[g] += 1
            clips_per_genre[g] += 1
            films_per_genre[g].add(film)

    # --- 1. genre vocabulary --------------------------------------------
    print("=" * 64)
    print("1. GENRE LABELS  (clips, unique films)")
    print("=" * 64)
    for g, n in genre_vocab.most_common(30):
        mark = "   <-- target" if g in TARGET_GENRES else ""
        print(f"  {g:<22} {n:>8,} clips  {len(films_per_genre[g]):>5} films{mark}")
    print(f"\n  {len(genre_vocab)} distinct labels; "
          f"{len(clips_per_film):,} unique films total")

    # --- 2. year distribution -------------------------------------------
    print("\n" + "=" * 64)
    print("2. RELEASE YEAR")
    print("=" * 64)
    years = list(film_year.values())
    if years:
        print(f"  Range {min(years)}-{max(years)}; "
              f"{missing_year:,} clips with no usable year")
        overall = Counter(era_of(y) for y in years)
        print("\n  Films by era (all genres):")
        for _, _, label in ERA_BINS:
            print(f"    {label:<10} {overall.get(label, 0):>5} films")

        print("\n  Films by era, per target genre:")
        print("    " + "genre".ljust(12)
              + "".join(label.rjust(11) for _, _, label in ERA_BINS))
        for g in TARGET_GENRES:
            counts = Counter(era_of(film_year.get(f))
                             for f in films_per_genre.get(g, []))
            row = "    " + g.ljust(12)
            row += "".join(str(counts.get(label, 0)).rjust(11)
                           for _, _, label in ERA_BINS)
            print(row)
    else:
        print("  No usable year field -- era balancing not possible from this "
              "file alone; you'd need to join against TMDB/IMDb.")

    # --- 3. label purity -------------------------------------------------
    print("\n" + "=" * 64)
    print("3. GENRE LABELS PER FILM")
    print("=" * 64)
    dist = Counter(label_count_per_film.values())
    for k in sorted(dist):
        print(f"  {k} label(s): {dist[k]:>5} films")

    print("\n  Films whose ONLY label is a target genre (cleanest case):")
    for g in TARGET_GENRES:
        pure = [f for f in films_per_genre.get(g, [])
                if label_count_per_film.get(f) == 1]
        clips = sum(clips_per_film[f] for f in pure)
        print(f"    {g:<12} {len(pure):>4} films, {clips:>8,} clips")

    overlap = sum(1 for gs in film_genres.values()
                  if len([g for g in gs if g in TARGET_GENRES]) > 1)
    print(f"\n  Films labeled with MORE THAN ONE target genre "
          f"(ambiguous, consider excluding): {overlap}")

    # --- 4. feasibility ---------------------------------------------------
    print("\n" + "=" * 64)
    print("4. CAN I BUILD A BALANCED SAMPLE?")
    print("=" * 64)
    print("  Target: equal clips per genre, spread across eras, "
          "no film in both train and test.\n")
    for g in TARGET_GENRES:
        films = films_per_genre.get(g, set())
        if not films:
            print(f"  {g:<12} NOT FOUND -- check the spelling in section 1")
            continue
        counts = Counter(era_of(film_year.get(f)) for f in films)
        usable = [lab for _, _, lab in ERA_BINS if counts.get(lab, 0) >= 5]
        print(f"  {g:<12} {len(films):>4} films, {clips_per_genre[g]:>8,} clips, "
              f"eras with >=5 films: {', '.join(usable) or 'none'}")

    sizes = [len(films_per_genre.get(g, set())) for g in TARGET_GENRES]
    smallest = min(sizes) if sizes else 0
    print(f"\n  Smallest target genre has {smallest} films -- that caps how "
          "many films you can hold out per class.")
    print("  Rule of thumb: >=15 films per genre so a film-held-out split "
          "has something to hold out.")

    if clips_per_film:
        ordered = sorted(clips_per_film.values())
        print(f"\n  Clips per film: median {ordered[len(ordered)//2]}, "
              f"max {ordered[-1]}")
        print("  If one film contributes hundreds of clips, cap clips-per-film "
              "when sampling or it will dominate its class.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
