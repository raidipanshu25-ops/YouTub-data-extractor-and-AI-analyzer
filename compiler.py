"""
compiler.py
-----------
Combines metadata, subtitles, and frame info into a single JSON record
ready for AI model training.
"""

import os
import json
import datetime


def compile_record(
    metadata: dict,
    transcripts: list[dict],
    frames: list[dict],
    source_url: str,
) -> dict:
    """
    Build the final training JSON record for one video.

    Args:
        metadata:    Raw yt-dlp metadata dict.
        transcripts: List of {start, end, text} dicts from extractor.parse_subtitles.
        frames:      List of {timestamp, image_path} dicts from extractor.extract_frames.
        source_url:  Original YouTube URL used for download.

    Returns:
        A dict ready to be serialized to JSON.
    """
    upload_raw = metadata.get("upload_date", "")          # YYYYMMDD
    try:
        upload_date = datetime.datetime.strptime(upload_raw, "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        upload_date = upload_raw

    record = {
        "video_id":       metadata.get("id", "unknown"),
        "title":          metadata.get("title", ""),
        "channel":        metadata.get("channel", metadata.get("uploader", "")),
        "channel_url":    metadata.get("channel_url", ""),
        "source_url":     source_url,
        "upload_date":    upload_date,
        "duration_sec":   metadata.get("duration", None),
        "description":    (metadata.get("description") or "")[:2000],  # cap length
        "tags":           metadata.get("tags", []),
        "view_count":     metadata.get("view_count", None),
        "extracted_at":   datetime.datetime.utcnow().isoformat() + "Z",
        "transcripts":    transcripts,
        "frames":         frames,
    }
    return record


def append_to_dataset(record: dict, output_json: str = "data.json"):
    """
    Append a compiled record to the master JSONL dataset file.
    Uses JSON-Lines format (one JSON object per line) so the file can
    grow incrementally without loading the entire file into memory.

    Args:
        record:      The compiled record dict.
        output_json: Path to the output file (default: data.json / actually .jsonl).
    """
    # Use .jsonl extension convention
    output_path = output_json if output_json.endswith(".jsonl") else output_json.replace(".json", ".jsonl")

    with open(output_path, "a", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.write("\n")

    print(f"[INFO] Record for '{record.get('title', record['video_id'])}' appended to {output_path}")
