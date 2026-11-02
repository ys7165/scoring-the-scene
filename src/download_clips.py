#!/usr/bin/env python3
"""
Download only the OSSL-v2 audio clips your sample needs.

    python3 download_clips.py sample_films.csv                 # everything (~10 GB)
    python3 download_clips.py sample_films.csv --per-genre 4   # pilot (~1 GB)
    python3 download_clips.py sample_films.csv --dry-run       # just report sizes

Stdlib only - no huggingface_hub, no hf CLI, nothing to break.

Writes:
    clips/<genre>/<clip_id>.wav
    clips_index.csv    one row per downloaded clip: clip_id, movie_id, imdb_id,
                       genre, era, year, split, span, path

Audio lives at <ossl_split>/audio/<movie_id>/<clip_id>.wav where ossl_split is
OSSL's own train/test assignment (the `their_split` column), NOT your 70/30
split. Your split is recorded in the index for modelling.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

REPO = "McAuley-Lab/OSSL-v2"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"

# clip_id = <movie>_<idx>_<start>_<end>; spans are in hundredths of a second.
# Anything under this is too short to be a usable excerpt. build_sample.py
# applies the same floor when choosing films, so raising it can't unbalance the
# sample after the fact. 10 s is OSSL-v2's own minimum clip length: it keeps
# every clip. Raising it shrinks the sample (15 s: 136 films, 20 s: 120, 40 s: 16).
MIN_SPAN = 1000


def fetch_json(url, tries=3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ossl-sampler"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == tries - 1:
                raise
        except Exception:
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return None


def span_of(clip_id):
    """Relative duration from the clip id, or None if it doesn't parse."""
    parts = clip_id.split("_")
    if len(parts) < 4:
        return None
    try:
        return int(parts[-1]) - int(parts[-2])
    except ValueError:
        return None


def list_all_clips():
    """Every .wav in the dataset as (ossl_split, movie_id, clip_id), in one
    paged sequential listing. Listing per film trips the Hub's rate limit when
    done for hundreds of films."""
    out = []
    for ossl_split in ("train", "test"):
        url = f"{API}{ossl_split}/audio?recursive=true"
        while url:
            req = urllib.request.Request(url, headers={"User-Agent": "ossl-sampler"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    entries = json.load(r)
                    link = r.headers.get("Link") or ""
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(min(int(e.headers.get("Retry-After") or 60), 120))
                continue
            for e in entries:
                parts = e.get("path", "").split("/")
                if e.get("type") == "file" and parts[-1].endswith(".wav"):
                    out.append((ossl_split, parts[-2], parts[-1][:-4]))
            match = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = match.group(1) if match else None
            time.sleep(1)
    return out


def list_clips(ossl_split, movie_id):
    """Every .wav for one movie, longest first."""
    entries = fetch_json(f"{API}{ossl_split}/audio/{movie_id}")
    if not entries:
        return []
    out = []
    for e in entries:
        path = e.get("path", "")
        if not path.endswith(".wav"):
            continue
        clip_id = os.path.basename(path)[:-4]
        span = span_of(clip_id)
        if span is None or span < MIN_SPAN:
            continue
        out.append({"clip_id": clip_id, "path": path,
                    "size": e.get("size", 0), "span": span})
    out.sort(key=lambda d: -d["span"])
    return out


def download(path, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return True, os.path.getsize(dest)
    tmp = dest + ".part"
    req = urllib.request.Request(RAW + path, headers={"User-Agent": "ossl-sampler"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, dest)
        return True, os.path.getsize(dest)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", help="sample_films.csv from build_sample.py")
    ap.add_argument("--per-genre", type=int, default=0,
                    help="films per genre (0 = all). Use 4 for a pilot.")
    ap.add_argument("--out", default="clips")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be downloaded, fetch nothing")
    args = ap.parse_args()

    with open(args.manifest, newline="", encoding="utf-8") as f:
        films = list(csv.DictReader(f))
    if not films:
        sys.exit("manifest is empty")

    missing = {"movie_id", "imdb_id", "genre", "clip_budget", "their_split"} - set(films[0])
    if missing:
        sys.exit(f"manifest is missing columns: {sorted(missing)}")

    # pilot: take films spread across era bins, not all from one
    if args.per_genre:
        by_cell = defaultdict(list)
        for d in films:
            by_cell[(d["genre"], d.get("era", ""))].append(d)
        eras = sorted({d.get("era", "") for d in films})
        per_cell = max(1, args.per_genre // max(1, len(eras)))
        films = []
        for (genre, era), group in sorted(by_cell.items()):
            films.extend(group[:per_cell])

    print(f"{len(films)} films to fetch\n")

    index, total_bytes, failures = [], 0, []

    for i, film in enumerate(films, 1):
        movie_id = film["movie_id"].strip()
        genre = film["genre"].strip()
        budget = int(film["clip_budget"])
        ossl_split = (film["their_split"] or "train").strip()

        clips = list_clips(ossl_split, movie_id)
        if not clips:
            failures.append((movie_id, "no clips listed"))
            print(f"[{i}/{len(films)}] movie {movie_id} ({genre}) - NOT FOUND")
            continue

        picked = clips[:budget]
        size_mb = sum(c["size"] for c in picked) / 1e6
        total_bytes += sum(c["size"] for c in picked)
        print(f"[{i}/{len(films)}] movie {movie_id} ({genre}, {ossl_split}) "
              f"- {len(picked)} clips, {size_mb:.1f} MB")

        if args.dry_run:
            for c in picked:
                index.append({**{k: film.get(k, "") for k in
                                 ("movie_id", "imdb_id", "genre", "era", "year", "split")},
                              "clip_id": c["clip_id"], "span": c["span"],
                              "path": ""})
            continue

        folder = os.path.join(args.out, genre)
        os.makedirs(folder, exist_ok=True)
        for c in picked:
            dest = os.path.join(folder, c["clip_id"] + ".wav")
            ok, info = download(c["path"], dest)
            if not ok:
                failures.append((c["clip_id"], info))
                continue
            index.append({**{k: film.get(k, "") for k in
                             ("movie_id", "imdb_id", "genre", "era", "year", "split")},
                          "clip_id": c["clip_id"], "span": c["span"],
                          "path": dest})

    with open("clips_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "movie_id", "imdb_id", "genre",
                                          "era", "year", "split", "span", "path"])
        w.writeheader()
        for row in index:
            w.writerow(row)

    per_genre = defaultdict(int)
    for row in index:
        per_genre[row["genre"]] += 1

    print("\n" + "=" * 50)
    print(f"{'WOULD DOWNLOAD' if args.dry_run else 'DOWNLOADED'}: "
          f"{len(index)} clips, {total_bytes/1e9:.2f} GB")
    for g in sorted(per_genre):
        print(f"  {g:<10} {per_genre[g]:>5} clips")
    print("\nIndex written to clips_index.csv")
    if failures:
        print(f"\n{len(failures)} failures:")
        for what, why in failures[:10]:
            print(f"  {what}: {why}")


if __name__ == "__main__":
    main()
