"""
pipeline.py
-----------
Main orchestrator for the YouTube Trading Data Extractor.

Rolling / Space-Saving Design:
  1. Collect list of video URLs (from channel or provided list).
  2. For each video:
       a. Download video file + subtitles.
       b. Extract frames and transcript.
       c. Compile into a JSON record and append to data.jsonl.
       d. DELETE the raw video file immediately (subtitle + frames are kept).
  3. Repeat for all videos.

Usage:
  python pipeline.py                        # Uses config below
  python pipeline.py --url <channel_url>    # Override with a channel URL
  python pipeline.py --urls url1 url2 ...   # Override with individual video URLs
"""

import os
import sys
import glob
import argparse

import downloader
import extractor
import compiler


# ══════════════════════════════════════════════════════════════════════════════
# ── USER CONFIGURATION ────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

# Option A: Provide a YouTube channel URL — the pipeline will automatically
#           fetch all videos uploaded within the last 365 days.
CHANNEL_URL = ""   # e.g. "https://www.youtube.com/@SomeTrader/videos"

# Option B: Provide a list of specific video URLs to process.
VIDEO_URLS = [
    # "https://www.youtube.com/watch?v=XXXXXXX",
    # "https://www.youtube.com/watch?v=YYYYYYY",
]

# Output paths
OUTPUT_DIR   = "downloads"     # Temporary folder for video downloads
FRAMES_DIR   = "frames"        # Permanent folder for extracted frame images
DATA_FILE    = "data.jsonl"    # Master training dataset (JSON-Lines format)

# ══════════════════════════════════════════════════════════════════════════════


def delete_video_file(video_path: str | None):
    """Delete the raw video file after data has been extracted."""
    if video_path and os.path.exists(video_path):
        os.remove(video_path)
        print(f"[INFO] Deleted video file: {os.path.basename(video_path)}")


def process_video(url: str) -> bool:
    """
    Full pipeline for a single video URL:
      Download → Extract Frames → Parse Subtitles → Compile JSON → Delete Video.

    Returns:
        True if processed successfully, False otherwise.
    """
    print(f"\n{'=' * 70}")
    print(f"[START] Processing: {url}")
    print(f"{'=' * 70}")

    # ── 1. Download ────────────────────────────────────────────────────────
    meta = downloader.fetch_video_metadata(url)
    if not meta:
        print(f"[SKIP] Could not fetch metadata for: {url}")
        return False

    video_id = meta.get("id", "unknown")
    video_dir = os.path.join(OUTPUT_DIR, video_id)

    dl = downloader.download_video_and_subtitles(url, video_dir)
    video_path    = dl["video_path"]
    subtitle_path = dl["subtitle_path"]
    metadata      = dl["metadata"] or meta

    # ── 2. Extract Frames ──────────────────────────────────────────────────
    frames_subdir = os.path.join(FRAMES_DIR, video_id)
    frames = extractor.extract_frames(video_path, frames_subdir)

    # ── 3. Parse Subtitles ─────────────────────────────────────────────────
    transcripts = extractor.parse_subtitles(subtitle_path)
    print(f"[INFO] Parsed {len(transcripts)} transcript segments.")

    # ── 4. Compile & Append to Dataset ────────────────────────────────────
    record = compiler.compile_record(
        metadata=metadata,
        transcripts=transcripts,
        frames=frames,
        source_url=url,
    )
    compiler.append_to_dataset(record, DATA_FILE)

    # ── 5. Clean up downloaded subtitle file (subtitle is embedded in JSON) ──
    try:
        if subtitle_path and os.path.exists(subtitle_path):
            os.remove(subtitle_path)
            print(f"[INFO] Deleted subtitle file: {os.path.basename(subtitle_path)}")
        os.rmdir(video_dir)
    except OSError:
        pass  # Folder not empty or already gone — harmless

    print(f"[DONE ] Processed: {metadata.get('title', video_id)}")
    return True


def main():
    parser = argparse.ArgumentParser(description="YouTube Trading Data Extractor")
    parser.add_argument("--url",   type=str, default="", help="YouTube channel URL")
    parser.add_argument("--urls",  type=str, nargs="+", default=[], help="Individual video URLs")
    parser.add_argument("--limit", type=int, default=None, help="Only process the N most recent videos from a channel")
    args = parser.parse_args()

    # Resolve URL list
    channel_url = args.url or CHANNEL_URL
    video_urls  = args.urls or VIDEO_URLS

    if channel_url:
        video_urls = downloader.fetch_video_urls_from_channel(channel_url, max_videos=args.limit)

    
    if not video_urls:
        print("[ERROR] No videos to process. Set CHANNEL_URL or VIDEO_URLS in pipeline.py, "
              "or pass --url / --urls as arguments.")
        sys.exit(1)

    print(f"\n[INFO] Total videos to process: {len(video_urls)}")
    print(f"[INFO] Output dataset: {os.path.abspath(DATA_FILE)}")
    print(f"[INFO] Frames stored in: {os.path.abspath(FRAMES_DIR)}")
    print(f"[INFO] Rolling mode: video files deleted after extraction.\n")

    # Ensure output directories exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)

    succeeded = 0
    failed = 0

    for i, url in enumerate(video_urls, start=1):
        print(f"\n[PROGRESS] Video {i}/{len(video_urls)}")
        ok = process_video(url)
        if ok:
            succeeded += 1
        else:
            failed += 1

    print(f"\n" + "=" * 70)
    print(f"[SUMMARY] Completed  : {succeeded} videos")
    print(f"[SUMMARY] Failed/Skip: {failed} videos")
    print(f"[SUMMARY] Dataset    : {os.path.abspath(DATA_FILE)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
