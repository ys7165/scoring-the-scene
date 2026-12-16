#!/usr/bin/env python3
"""
Get the audio for every clip of the sample into audio/<clip_id>.wav.

    python scripts/02_get_audio.py                         # download from Hugging Face (OSSL-v2)
    python scripts/02_get_audio.py --copy-from PATH/TO/clips_cd   # copy from an existing folder

Downloads only the clips listed in data/sample/clips.csv (3,261 files, ~7.4 GB),
from https://huggingface.co/datasets/McAuley-Lab/OSSL-v2 (public; no account needed).
Already-present files are skipped, so it can be stopped and restarted. Standard library only.
"""
import _common  # noqa: F401
import argparse
import csv
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from scoring_the_scene import paths

RAW = "https://huggingface.co/datasets/McAuley-Lab/OSSL-v2/resolve/main/"


def download(clip, tries=4):
    dest = paths.AUDIO / f"{clip['clip_id']}.wav"
    if dest.exists() and dest.stat().st_size > 1000:
        return "skip"
    url = f"{RAW}{clip['ossl_split']}/audio/{clip['movie_id']}/{clip['clip_id']}.wav"
    tmp = dest.with_suffix(".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "scoring-the-scene"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 16)
            os.replace(tmp, dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After") or 30))
            elif e.code == 404:
                return f"missing (404): {url}"
            else:
                time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    if tmp.exists():
        tmp.unlink()
    return f"failed: {url}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy-from", help="folder that already holds the clips (searched recursively)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    paths.ensure_dirs()
    with open(paths.CLIPS_CSV, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    print(f"{len(clips)} clips in {paths.CLIPS_CSV.relative_to(paths.ROOT)} -> {paths.AUDIO.relative_to(paths.ROOT)}/")

    if args.copy_from:
        index = {}
        for root, _, files in os.walk(args.copy_from):
            for name in files:
                if name.endswith(".wav"):
                    index[name[:-4]] = os.path.join(root, name)
        n = 0
        for c in clips:
            dest = paths.AUDIO / f"{c['clip_id']}.wav"
            if not dest.exists() and c["clip_id"] in index:
                shutil.copy2(index[c["clip_id"]], dest)
                n += 1
        print(f"copied {n} clips from {args.copy_from}")
    else:
        done, problems = 0, []
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(download, c) for c in clips]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                if r not in ("ok", "skip"):
                    problems.append(r)
                done += 1
                if done % 100 == 0 or done == len(clips):
                    print(f"  {done}/{len(clips)}", flush=True)
        for p in problems[:10]:
            print("  " + p)

    missing = [c["clip_id"] for c in clips if not (paths.AUDIO / f"{c['clip_id']}.wav").exists()]
    if missing:
        sys.exit(f"{len(missing)} clips still missing (e.g. {missing[0]}); rerun to retry.")
    print("all clips present.")


if __name__ == "__main__":
    main()
