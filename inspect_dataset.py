"""
inspect_dataset.py
------------------
Quick utility to inspect and pretty-print records from data.jsonl.

Usage:
  python inspect_dataset.py              # Shows first 3 records
  python inspect_dataset.py --n 5        # Shows first N records
  python inspect_dataset.py --all        # Shows all records
"""

import json
import argparse
import os


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def summarize_record(r: dict) -> str:
    transcript_count = len(r.get("transcripts", []))
    frame_count = len(r.get("frames", []))
    snippet = ""
    if r.get("transcripts"):
        snippet = r["transcripts"][0].get("text", "")[:80]

    return (
        f"  title       : {r.get('title')}\n"
        f"  upload_date : {r.get('upload_date')}\n"
        f"  channel     : {r.get('channel')}\n"
        f"  duration    : {r.get('duration_sec')}s\n"
        f"  transcripts : {transcript_count} segments\n"
        f"  frames      : {frame_count} images\n"
        f"  snippet     : \"{snippet.encode('ascii', errors='replace').decode()}...\"\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="data.jsonl", help="Path to the JSONL dataset")
    parser.add_argument("--n", type=int, default=3, help="Number of records to display")
    parser.add_argument("--all", action="store_true", help="Display all records")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"[ERROR] Dataset file not found: {args.file}")
        return

    records = load_jsonl(args.file)
    print(f"[INFO] Total records in dataset: {len(records)}\n")

    n = len(records) if args.all else min(args.n, len(records))
    for i, r in enumerate(records[:n], 1):
        print(f"== Record {i} ==============================================")
        print(summarize_record(r))

    print(f"[INFO] Showing {n}/{len(records)} records.")


if __name__ == "__main__":
    main()
