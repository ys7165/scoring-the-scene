# Scoring the Scene: comedy vs. drama from film-score audio

Camera-ready code for the comedy-vs-drama findings: which musical properties of
1928–59 film scores distinguish comedies from dramas, and how well nine
interpretable musical features classify them.

Everything here reproduces the reported results from public data
([OSSL-v2](https://huggingface.co/datasets/McAuley-Lab/OSSL-v2): public-domain films with
their music separated from dialogue and effects). All paths are relative to this
folder, so it runs from anywhere.

## Quick start

1. Make a Python 3.12 environment and install the pinned packages, with venv:

   ```bash
   cd "scoring-the-scene-(camera-ready)"
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

   or with conda (needed on Intel Macs, where numba has no pip wheels):

   ```bash
   cd "scoring-the-scene-(camera-ready)"
   conda create -y -p ./.venv python=3.12 && conda activate ./.venv
   conda install -y -c conda-forge --override-channels numba=0.68.1 llvmlite=0.50.0
   pip install -r requirements.txt
   ```

2. Run everything (downloads ~7 GB of audio first):

   ```bash
   python run_all.py --get-audio
   ```

`run_all.py` without `--get-audio` skips the download (use it once `audio/` is filled).
The last step compares every reported number (dataset counts and results) with the
findings and lists any difference.

## What each script produces

| Script | Description | Output |
|---|---|---|
| `scripts/01_dataset_report.py` | Applies the eligibility rules to the OSSL-v2 metadata, counts eligible and used films per class and era, lists exclusions by reason, and checks that every sample film is eligible | `results/dataset_rules.csv`, `results/dataset_excluded.csv` |
| `scripts/02_get_audio.py` | Downloads the sample's 3,261 clips from Hugging Face (or copies them from a local folder with `--copy-from`) | `audio/<clip_id>.wav` |
| `scripts/03_extract_features.py` | Loads each clip (mono, 22.05 kHz, −23 LUFS) and computes the 9 musical features per whole clip and per 10 s window, and the 4 original features per whole clip | `cache/features_*.csv` |
| `scripts/04_classifier.py` | Logistic regression with 5×5 cross-validation over films: compares the 4 original, 9 musical and 13 combined features (whole clips), and whole clips vs 10 s windows (musical features); film AUC with bootstrap CIs | `results/classifier_feature_sets.csv`, `results/classifier_conditions.csv`, `results/films_*.csv`, `results/weights_*.csv` |
| `scripts/05_feature_tests.py` | Tests each musical feature on its own: comedy–drama difference adjusted for era (d, 95% CI, HC3 p) | `results/feature_tests.csv` |
| `scripts/06_feature_weights.py` | Fits all 9 standardized musical features together (plus era) on films; bootstrap CIs for each weight | `results/feature_weights.csv` |
| `scripts/07_compare_with_reference.py` | Compares every reported number with the original run in `reference_results/` and lists any that differ | `results/comparison_with_reference.csv` |

The scripts share the analysis code in `scoring_the_scene/` (paths, audio loading, the two
feature sets, cross-validation, statistics).

`01` and `02` need no audio processing; `03` is the slow step (feature extraction is
cached, so later scripts and reruns are fast).

## Data

* `data/ossl/metadata.csv`, `data/ossl/clip_listing.csv`: OSSL-v2's film metadata
  (IMDb genre tags, year) and its list of music clips.
* `data/sample/films.csv`: the 382 films (191 comedy / 191 drama, matched within the era
  bins 1928–39 and 1940–59).
* `data/sample/clips.csv`: their 3,261 clips (the 12 longest per film, each at least
  10 s), with the song each belongs to (clips less than 60 s apart in a film).

Class rules: **comedy** = IMDb Comedy tag without Drama; **drama** = Drama tag without
Comedy. All comedies are used; dramas are drawn at random to match the comedies within
each era. `01_dataset_report.py` recomputes the eligibility and exclusion counts from
the metadata and checks every sample film against the rules.

## Method in brief

* **Features** are computed per whole clip (and per 10 s window for condition B) after
  loudness normalization (−23 LUFS). The nine musical features use audio resampled to
  8 kHz (anti-aliased), so only content below 4 kHz contributes.
* **Classifier:** standardize → logistic regression (L2, C = 1, classes weighted
  equally). 5-fold cross-validation over films (stratified by genre × era), repeated
  5 times. Held-out clip (or, in condition B, window) logits are averaged to songs, then films; each film's predictions are
  averaged over the repeats. Film AUC with a 95% bootstrap interval (2,000 resamples).
* **Per-feature tests:** film means of each feature; feature ~ genre + era (OLS, HC3
  robust standard errors). d = era-adjusted difference / SD across films.
* **Feature weights:** logistic regression of genre on all 9 standardized film-level
  features + era (negligible regularization), with percentile-bootstrap intervals.

Comedy is label 1: positive d and weights mean higher in / pointing toward comedy.

## Reproducibility notes

* Folds, bootstraps and draws use fixed seeds; the row order of `data/sample/clips.csv`
  determines the folds, so keep it unchanged.
* `requirements.txt` pins the versions of the original run. Other versions of librosa or
  its resampler can change feature values slightly (and so results in the third decimal).
* `reference_results/features/` holds the original run's feature values, for tracing any
  difference to individual clips.
* Feature extraction runs once in the main process before starting the parallel workers, so
  librosa's numba code is compiled and cached a single time. Without this, workers compiling
  simultaneously on a fresh install could crash with a segmentation fault.
* Duplicate OSSL listings of one film are reduced to the listing with the most usable clips
  (ties: the most usable music). One tie, The Phantom Empire (1935), keeps the listing the
  original run kept, so the report gives the pool the sample was drawn from (74 films under
  30 s of music; 450 eligible dramas). See `KEPT_LISTING` in `scripts/01_dataset_report.py`.
