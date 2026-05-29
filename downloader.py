"""
downloader.py
-------------
Handles fetching video metadata and downloading videos + subtitles
from a YouTube channel URL or a list of individual video URLs.
"""

import os
import json
import datetime
import subprocess
import sys


# -- Configuration -----------------------------------------------------------
OUTPUT_DIR = "downloads"          # Root folder for all downloaded content
FRAME_INTERVAL_SEC = 5            # Seconds between frame captures (used by extractor)
VIDEO_FORMAT = "best[height<=720][ext=mp4]/best[height<=720]"
DAYS_LOOKBACK = 365               # Only fetch videos from the past N days
# ----------------------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    """Run a subprocess command and return stdout as a string."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] Command error: {result.stderr[:500]}", file=sys.stderr)
    return result.stdout.strip()


def _date_cutoff() -> str:
    """Return the start date (YYYYMMDD) for the lookback window."""
    cutoff = datetime.date.today() - datetime.timedelta(days=DAYS_LOOKBACK)
    return cutoff.strftime("%Y%m%d")


def fetch_video_urls_from_channel(channel_url: str, max_videos: int | None = None) -> list[str]:
    """
    Fetch video URLs from a YouTube channel.

    Args:
        channel_url: e.g. "https://www.youtube.com/@SomeTrader/videos"
        max_videos:  If set, only fetch the N most recent videos (ignores date filter).
                     If None, fetch all videos uploaded within DAYS_LOOKBACK days.

    Returns:
        List of YouTube video URLs.
    """
    print(f"[INFO] Fetching video list from channel: {channel_url}")

    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--no-warnings",
        "--print", "%(id)s",
    ]

    if max_videos is not None:
        # Grab only the N latest entries from the playlist
        cmd += ["--playlist-end", str(max_videos)]
        print(f"[INFO] Fetching latest {max_videos} video(s).")
    else:
        cutoff = _date_cutoff()
        cmd += ["--dateafter", cutoff]
        print(f"[INFO] Filtering videos uploaded after: {cutoff}")

    cmd.append(channel_url)

    output = _run(cmd)
    video_ids = [line.strip() for line in output.splitlines() if line.strip()]
    urls = [f"https://www.youtube.com/watch?v={vid}" for vid in video_ids]
    print(f"[INFO] Found {len(urls)} video(s).")
    return urls


def fetch_video_metadata(url: str) -> dict:
    """
    Fetch metadata (title, upload_date, description, channel, etc.) for a single video.
    Returns a dict or empty dict on failure.
    """
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--dump-json",
        "--skip-download",
        url,
    ]
    output = _run(cmd)
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        print(f"[WARN] Failed to fetch metadata for {url}", file=sys.stderr)
        return {}


def download_video_and_subtitles(url: str, video_dir: str) -> dict:
    """
    Download a single YouTube video and its subtitles.

    Two-phase download:
      Phase 1 - Video stream URL (no file download; passes URL to OpenCV)
      Phase 2 - Subtitles only (--skip-download; failure is tolerated)

    Args:
        url:       YouTube video URL.
        video_dir: Directory to save files into. Created if it doesn't exist.

    Returns:
        A dict with keys:
          - video_path  (str | None)  Path to the downloaded video file or stream URL.
          - subtitle_path (str | None) Path to the downloaded subtitle file.
          - metadata (dict)           Video metadata.
    """
    os.makedirs(video_dir, exist_ok=True)

    result = {"video_path": None, "subtitle_path": None, "metadata": {}}

    # -- Fetch metadata --------------------------------------------------------
    meta = fetch_video_metadata(url)
    result["metadata"] = meta
    video_id = meta.get("id", "unknown")

    video_template = os.path.join(video_dir, f"{video_id}.%(ext)s")

    # -- Phase 1: Retrieve streaming URL directly (No download) ----------------
    stream_cmd = [
        "yt-dlp",
        "-f", VIDEO_FORMAT,
        "--get-url",
        "--ignore-errors",
        url,
    ]
    print(f"[INFO] Fetching direct stream URL for: {meta.get('title', url)}")
    stream_out = _run(stream_cmd)

    # yt-dlp might return multiple URLs (e.g., video + audio separated).
    # The first URL is the video stream.
    stream_lines = stream_out.splitlines()
    stream_url = stream_lines[0].strip() if stream_lines else None

    # -- Phase 2: Download subtitles only (failure tolerated) ------------------
    # Try multiple subtitle languages: original Hindi first, then English auto-translate
    sub_lang_attempts = ["hi-orig,hi,en", "en"]
    sub_downloaded = False

    for sub_langs in sub_lang_attempts:
        if sub_downloaded:
            break
        sub_cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs", sub_langs,
            "--sub-format", "vtt/srv1/best",
            "--output", video_template,
            "--ignore-errors",
            "--no-warnings",
            url,
        ]
        try:
            print(f"[INFO] Attempting subtitle download with langs: {sub_langs}")
            subprocess.run(sub_cmd, check=False, timeout=45)
            # Check if any subtitle file was created
            if os.path.exists(video_dir):
                for f in os.listdir(video_dir):
                    ext = os.path.splitext(f)[1].lower()
                    if ext in {".vtt", ".srv1", ".json3"}:
                        sub_downloaded = True
                        break
        except subprocess.TimeoutExpired:
            print(f"[WARN] Timed out downloading subtitles ({sub_langs}) for {video_id}.")

    # -- Locate downloaded files -----------------------------------------------
    if os.path.exists(video_dir):
        for f in os.listdir(video_dir):
            full_path = os.path.join(video_dir, f)
            if not f.startswith(video_id):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in {".vtt", ".srv1", ".json3"}:
                result["subtitle_path"] = full_path

    if stream_url:
        result["video_path"] = stream_url  # Pass the direct URL to OpenCV
        print("[INFO] Successfully retrieved direct video stream URL.")
    else:
        print(f"[WARN] Failed to get stream URL for {video_id}")

    if result["subtitle_path"]:
        print(f"[INFO] Subtitle file: {os.path.basename(result['subtitle_path'])}")
    else:
        print(f"[INFO] No subtitles available for {video_id} (will skip transcript)")

    return result
