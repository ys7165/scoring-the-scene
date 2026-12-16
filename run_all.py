#!/usr/bin/env python3
"""
Run every experiment in the findings, in order, then compare with the reported numbers.

    python run_all.py                 # assumes the audio is in audio/ (scripts/02_get_audio.py)
    python run_all.py --get-audio     # download the audio first (~7.4 GB)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_dataset_report.py", "03_extract_features.py", "04_classifier.py",
         "05_feature_tests.py", "06_feature_weights.py", "07_compare_with_reference.py"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--get-audio", action="store_true")
    args = ap.parse_args()
    steps = (["02_get_audio.py"] if args.get_audio else []) + STEPS
    for s in sorted(steps):
        print(f"\n===================== {s} =====================", flush=True)
        r = subprocess.run([sys.executable, str(HERE / "scripts" / s)])
        if r.returncode:
            sys.exit(f"{s} failed (exit {r.returncode})")
