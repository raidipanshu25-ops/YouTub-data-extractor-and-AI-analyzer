"""
extractor.py
------------
Extracts:
  1. Video frames (JPEGs) at a fixed interval using OpenCV.
  2. Timestamped transcript segments from .vtt subtitle files.
"""

import os
import re
import cv2

from downloader import FRAME_INTERVAL_SEC


# ── VTT Subtitle Parsing ────────────────────────────────────────────────────────

_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})"
)

def _vtt_time_to_seconds(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_subtitles(vtt_path: str) -> list[dict]:
    """
    Parse a .vtt subtitle file into a list of transcript segments.

    Returns:
        List of dicts: [{"start": float, "end": float, "text": str}, ...]
    """
    if not vtt_path or not os.path.exists(vtt_path):
        return []

    segments = []
    seen_texts = set()                # deduplicate overlapping auto-sub cues

    with open(vtt_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Split on blank lines to get cue blocks
    blocks = re.split(r"\n\s*\n", content)
    for block in blocks:
        lines = block.strip().splitlines()
        time_line = None
        for i, line in enumerate(lines):
            m = _TIME_RE.match(line.strip())
            if m:
                time_line = (i, m)
                break

        if time_line is None:
            continue

        idx, m = time_line
        start = _vtt_time_to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _vtt_time_to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))

        # Everything after the timestamp line is text; strip VTT tags
        text_lines = lines[idx + 1:]
        raw_text = " ".join(text_lines).strip()
        # Remove VTT markup like <00:00:01.000><c> and </c>
        clean_text = re.sub(r"<[^>]+>", "", raw_text).strip()
        # Normalize whitespace
        clean_text = re.sub(r"\s+", " ", clean_text)

        if not clean_text or clean_text in seen_texts:
            continue

        seen_texts.add(clean_text)
        segments.append({"start": round(start, 3), "end": round(end, 3), "text": clean_text})

    segments.sort(key=lambda x: x["start"])
    return segments


# ── Visual Frame Extraction ────────────────────────────────────────────────────

def extract_frames(video_path: str, frames_dir: str, interval_sec: int = FRAME_INTERVAL_SEC) -> list[dict]:
    """
    Extract frames from a video file every `interval_sec` seconds.

    Args:
        video_path:   Path to the .mp4 (or other) video file.
        frames_dir:   Directory to save extracted frames.
        interval_sec: Capture one frame every N seconds.

    Returns:
        List of dicts: [{"timestamp": float, "image_path": str}, ...]
    """
    if not video_path:
        print(f"[WARN] No video path provided.")
        return []
        
    if not video_path.startswith("http") and not os.path.exists(video_path):
        print(f"[WARN] Video file not found: {video_path}")
        return []

    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Cannot open video: {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0  # fallback

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    frame_step = int(fps * interval_sec)

    frames_info = []
    frame_idx = 0

    while True:
        # Grab frames to advance the pointer quickly without full decoding
        ret = cap.grab()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            timestamp = round(frame_idx / fps, 3)
            img_name = f"{timestamp:010.3f}.jpg"
            img_path = os.path.join(frames_dir, img_name)

            cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frames_info.append({"timestamp": timestamp, "image_path": img_path})

        frame_idx += 1

    cap.release()
    print(f"[INFO] Extracted {len(frames_info)} frames into {frames_dir}")
    return frames_info
