"""Every path is relative to the project folder, so the code runs from any location."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OSSL = DATA / "ossl"                  # OSSL-v2 metadata (inputs)
SAMPLE = DATA / "sample"              # the 382-film sample used in the findings
AUDIO = ROOT / "audio"                # downloaded clips: audio/<clip_id>.wav
CACHE = ROOT / "cache"                # extracted features
RESULTS = ROOT / "results"            # everything the scripts produce
REFERENCE = ROOT / "reference_results"  # the results reported in the findings (from the HPC run)

CLIPS_CSV = SAMPLE / "clips.csv"
FILMS_CSV = SAMPLE / "films.csv"
METADATA_CSV = OSSL / "metadata.csv"
CLIP_LISTING_CSV = OSSL / "clip_listing.csv"

CLASSES = ("comedy", "drama")         # label 1 = comedy, 0 = drama


def ensure_dirs():
    for d in (AUDIO, CACHE, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
