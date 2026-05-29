"""
inject_subtitles.py
-------------------
Injects downloaded subtitle data into an existing data.jsonl record
without re-downloading the video or re-extracting frames.

Usage:
    python inject_subtitles.py
    python inject_subtitles.py --vtt downloads/is-SY9qlRCk/is-SY9qlRCk.en.vtt
"""

import json
import os
import sys
import argparse
import glob

# Reuse the subtitle parser from extractor
from extractor import parse_subtitles


def find_subtitle_file(video_id: str) -> str | None:
    """Search for a subtitle file matching the video ID."""
    patterns = [
        f"downloads/{video_id}/{video_id}*.vtt",
        f"downloads/{video_id}/*.vtt",
        f"downloads/{video_id}/{video_id}*.srv1",
        f"downloads/{video_id}/*.srv1",
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    return None


def main():
    parser = argparse.ArgumentParser("Inject subtitles into data.jsonl")
    parser.add_argument("--dataset", default="data.jsonl", help="Path to data.jsonl")
    parser.add_argument("--vtt", default=None, help="Explicit path to .vtt subtitle file")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"[ERROR] Dataset not found: {args.dataset}")
        sys.exit(1)

    # Read all records
    records = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    updated = 0
    for rec in records:
        video_id = rec.get("video_id", "unknown")
        existing_transcripts = rec.get("transcripts", [])

        if existing_transcripts:
            print(f"[SKIP] {video_id} already has {len(existing_transcripts)} transcript segments.")
            continue

        # Find subtitle file
        vtt_path = args.vtt if args.vtt else find_subtitle_file(video_id)
        if not vtt_path or not os.path.exists(vtt_path):
            print(f"[WARN] No subtitle file found for {video_id}")
            continue

        transcripts = parse_subtitles(vtt_path)
        if transcripts:
            rec["transcripts"] = transcripts
            print(f"[OK] Injected {len(transcripts)} transcript segments for {video_id}")
            updated += 1
        else:
            print(f"[WARN] Subtitle file was empty or unparseable: {vtt_path}")

    if updated > 0:
        # Rewrite the dataset
        with open(args.dataset, "w", encoding="utf-8") as f:
            for rec in records:
                json.dump(rec, f, ensure_ascii=False)
                f.write("\n")
        print(f"\n[DONE] Updated {updated} record(s) in {args.dataset}")
    else:
        print(f"\n[INFO] No records were updated.")


if __name__ == "__main__":
    main()
