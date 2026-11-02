# Scoring the Scene: Classifying Film Music by Dramatic Genre

Can the dramatic job a film cue was written for be recovered from its audio?
This project samples film score excerpts from
[OSSL-v2](https://huggingface.co/datasets/McAuley-Lab/OSSL-v2), controls for
release era, and tests whether a classifier can predict a film's genre
(horror / action / romance / comedy) from the sound of its score.

Semester project, Advanced Projects in MIR, NYU Steinhardt, Fall 2026.

## Why the era control matters

Genre and release decade are badly entangled in the source data: 43% of horror
films are from 1960 or later against 4.5% of romance, a 22-year gap in median
year that straddles the shift from optical to magnetic recording. Left alone, a
classifier can score well by hearing recording age rather than compositional
choices. The sampling step gives every class an identical era mix so release
decade cannot predict the label.

A control-feature condition (loudness, dynamic range, spectral centroid, onset
rate) tests the same worry from the other side: if those four alone predict
genre, the result is about production style, not music.

## Pipeline

```
metadata.csv  ->  build_sample.py        ->  sample_films.csv
sample_films.csv  ->  download_clips.py  ->  clips/ + clips_index.csv
clips_index.csv   ->  extract_and_classify.py  ->  features.csv, confusion_matrix.png
```

## Run it

```bash
pip install -r requirements.txt

curl -L -o data/metadata.csv \
  https://huggingface.co/datasets/McAuley-Lab/OSSL-v2/resolve/main/metadata.csv

python3 src/build_sample.py data/metadata.csv
python3 src/download_clips.py sample_films.csv --dry-run
python3 src/download_clips.py sample_films.csv --per-genre 4   # pilot
python3 src/extract_and_classify.py clips_index.csv
```

The pilot fetches about 1 GB. Drop `--per-genre` for the full sample (192 films,
~10 GB of audio). `build_sample.py` lists the dataset's clips once and caches
them in `data/clip_listing.csv`.

## Sampling

| Step | Dropped | Left |
|---|---|---|
| Films with genre labels in OSSL-v2 | — | 1,812 |
| Carrying >1 target genre | 268 | |
| Outside the era bins (pre-1940, 1940–59) | 135 | |
| Repeat of a film already listed (same IMDb id) | 14 | |
| Fewer than 3 clips of at least 10 s | 97 | |
| Era quota: 24 films per genre per era bin | — | 192 films, 48 per genre |

Evaluation is film-held-out: every clip from a film goes entirely to train or
entirely to test. Clips from one film share a composer, orchestra and recording
chain, so a clip-level split would let the model identify the film instead of
the genre — the album effect (Flexer & Pampalk, 2005) applied to films. Folds
group by IMDb id rather than `movie_id`, because OSSL-v2 lists some films under
several `movie_id`s.

## What's in the repo

`sample_films.csv` and `clips_index.csv` are committed; the audio is not.
Anyone can regenerate the exact sample from those manifests without
redistributing copyrighted material.

## Limitations

- All films are pre-1960 public domain, so findings apply to classic-era
  scoring, not film music generally.
- 41 of the 192 films predate 1927 (18 comedy, 9 romance, 8 horror, 6 action).
  Silent films may carry scores added long after release, in which case release
  year dates neither the music nor the recording, and the era control is weaker
  for those films. They are kept because Action and Horror have no spare
  pre-1940 films to replace them.
- OSSL-v2's audio is Demucs-separated from full film mixes. Separation quality
  likely varies with how loud the dialogue and effects were, which itself
  correlates with genre.
- Film genre is a coarse proxy for what a cue is doing: a horror film contains
  tender cues. Films carrying more than one target genre are dropped rather
  than forced into a label.

## Data

OSSL-v2 is CC-BY-4.0. Kim, Chen, Wang, Dong & McAuley, *Open Screen Soundtrack
Library Version 2*, ISMIR 2025 late-breaking demo.
