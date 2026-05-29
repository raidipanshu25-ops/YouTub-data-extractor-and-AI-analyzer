"""
analyzer.py
-----------
Uses Google Gemini's Multimodal API to watch extracted trading video frames
and detect:
 - Trading Strategies
 - Support/Resistance Levels
 - Trade Entries/Exits and Management
 - Psychology & Emotion

This produces high-quality "Semantic Data" to fine-tune your own AI models.

Features:
 - Auto-retry with exponential backoff for rate limits (429/ResourceExhausted)
 - Incremental save after every batch (crash-safe)
 - Resume support: skips batches that were already analyzed
 - Progress percentage & ETA display
"""

import os
import json
import sys
import time
import argparse
from typing import List, Dict

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("[ERROR] Missing dependency. Run: pip install google-genai")
    sys.exit(1)


# -- CONFIGURATION -----------------------------------------------------------

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_PROMPT = """
You are an elite, highly-profitable Day Trader, Market Analyst, and Financial AI Data Labeler.
I am providing you with a sequence of frames from a live trading video, accompanied by the exact words the trader spoke during this timeframe.

YOUR OBJECTIVE:
Extract deep, high-fidelity trading intelligence to be used for training an advanced autonomous trading model. You must not miss any technical or psychological nuance.

Analyze the visual charts, the trader's on-screen actions (drawing trendlines, Fibonacci, S/R boxes), and listen to their vocal reasoning.

Extract the following data points meticulously:
1. Visual Instrument Analysis: What specific instrument is being analyzed? What timeframe? What visual tools is the trader using (trendlines, moving averages, VWAP, support/resistance zones)?
2. Market Context & Bias: Is the market trending, ranging, or chopping? What is the trader's directional bias?
3. Trade Actions & Management: Did they enter LONG, SHORT, or SCALE IN/OUT? What is the strict Stop Loss or Take Profit placement?
4. Setup & Strategy Reasoning: What is the exact logical trigger for the trade? (e.g. "Liquidity sweep into a 15m Fair Value Gap", "Breakout retest"). If no trade is taken, why are they waiting?
5. Psychological Discipline & FOMO Control: This is CRITICAL. How is the trader explicitly staying calm? Quote their rules. Are they actively suppressing the urge to chase a candle (FOMO)? Are they waiting for closure? Document their mental state precisely.

Your output MUST be a strict, valid JSON object following this format EXACTLY:
{
  "timestamp_approx": "00:00:00",
  "instrument_and_timeframe": "...",
  "visual_analysis_noted": "...",
  "market_context": "...",
  "trade_action_or_management": "...",
  "strategy_reasoning": "...",
  "psychological_discipline_and_fomo": "...",
  "support_levels": [1234.5],
  "resistance_levels": [1250.0]
}
Return ONLY the raw JSON block. Do not include markdown formatting like ```json.
"""

BATCH_SIZE = 4  # frames per API call (smaller = higher fidelity per timeframe)

# ----------------------------------------------------------------------------


def log(msg: str):
    """Print and flush immediately (Windows buffering workaround)."""
    print(msg, flush=True)


def load_dataset(jsonl_path: str) -> List[Dict]:
    records = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def load_existing_output(output_path: str) -> list:
    """Load any previously saved training data for resume support."""
    if os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, IOError):
            pass
    return []


def save_output(data: list, output_path: str):
    """Atomically save training data (write to temp, then rename)."""
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    # Atomic rename (Windows: need to remove existing first)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.rename(tmp_path, output_path)


def analyze_frame_batch(client, frames: List[Dict], transcript_chunk: str) -> dict:
    """
    Sends a batch of frames + audio transcript to Gemini for deep intelligence extraction.
    Retries automatically on transient/rate-limit errors.
    """
    contents = []

    prompt = "Analyze this chronological sequence of trading frames and the trader's vocal context to extract training data points.\n"
    if transcript_chunk:
        prompt += f'\nTrader\'s spoken audio transcript during these frames:\n"{transcript_chunk}"'
    else:
        prompt += "\nNo audio transcript available for these frames. Rely heavily on visual chart analysis."

    contents.append(prompt)

    # Attach images
    images_attached = 0
    for frame in frames:
        img_path = frame["image_path"]
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                img_data = f.read()
            contents.append(
                types.Part.from_bytes(data=img_data, mime_type="image/jpeg")
            )
            images_attached += 1

    if images_attached == 0:
        log("     [SKIP] No images found for this batch.")
        return {}

    max_retries = 5
    backoff_base = 5.0
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                )
            )

            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)

        except Exception as e:
            err_msg = str(e)
            log(f"     [WARN] Attempt {attempt}/{max_retries} failed: {err_msg[:200]}")

            if attempt == max_retries:
                log(f"     [ERROR] Max retries reached. Skipping this chunk.")
                return {}

            # Longer sleep for rate limit errors
            if "429" in err_msg or "ResourceExhausted" in err_msg or "quota" in err_msg.lower() or "rate" in err_msg.lower():
                sleep_time = 20.0 * attempt
                log(f"     => Rate limit hit. Sleeping {sleep_time:.0f}s ...")
            else:
                sleep_time = backoff_base * attempt
                log(f"     => Transient error. Sleeping {sleep_time:.0f}s ...")

            time.sleep(sleep_time)

    return {}


def format_time(seconds: float) -> str:
    """Format seconds into mm:ss or hh:mm:ss."""
    if seconds < 0:
        return "??:??"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def process_video_record(record: dict, client, existing_intelligence: list) -> list:
    """
    Process a single video record. Returns the list of trading intelligence dicts.
    Supports resuming from previously saved data.
    """
    video_id = record.get("video_id")
    title = record.get("title")
    frames = record.get("frames", [])
    transcripts = record.get("transcripts", [])

    total_batches = (len(frames) + BATCH_SIZE - 1) // BATCH_SIZE
    log(f"\n[AI] Deep Analyzing Video: {title}")
    log(f"     Frames: {len(frames)} | Batches: {total_batches} | Batch size: {BATCH_SIZE}")

    # Determine which batches are already done (for resume)
    already_done = len(existing_intelligence)
    if already_done > 0:
        log(f"     [RESUME] Found {already_done} previously analyzed batches. Skipping them.")

    semantic_data = list(existing_intelligence)  # start from what we have
    start_time_wall = time.time()
    batches_processed_this_run = 0

    for batch_idx in range(total_batches):
        # Skip already-processed batches
        if batch_idx < already_done:
            continue

        i = batch_idx * BATCH_SIZE
        batch_frames = frames[i : i + BATCH_SIZE]
        if not batch_frames:
            break

        start_time = batch_frames[0]["timestamp"]
        end_time = batch_frames[-1]["timestamp"]

        # Extract audio transcript spoken during these frames
        relevant_text_parts = []
        for t in transcripts:
            if not (t["end"] < start_time or t["start"] > end_time):
                relevant_text_parts.append(t["text"])
        relevant_text = " ".join(relevant_text_parts)

        # Progress & ETA
        pct = ((batch_idx + 1) / total_batches) * 100
        if batches_processed_this_run > 0:
            elapsed = time.time() - start_time_wall
            avg_per_batch = elapsed / batches_processed_this_run
            remaining_batches = total_batches - batch_idx - 1
            eta = format_time(avg_per_batch * remaining_batches)
        else:
            eta = "calculating..."

        log(f"     [{batch_idx+1}/{total_batches}] ({pct:.1f}%) "
            f"Window {start_time:.0f}s-{end_time:.0f}s  ETA: {eta}")

        analysis_json = analyze_frame_batch(client, batch_frames, relevant_text)

        if analysis_json:
            analysis_json["timestamp_approx"] = f"{start_time:.1f}s - {end_time:.1f}s"
            semantic_data.append(analysis_json)

        batches_processed_this_run += 1

        # Rate limit: stay well under 15 RPM on Free Tier
        time.sleep(5)

    return semantic_data


def main():
    parser = argparse.ArgumentParser("AI Semantic Trace Analyzer")
    parser.add_argument("--input", default="data.jsonl", help="Raw dataset file")
    parser.add_argument("--output", default="training_data.json", help="Final semantic intelligence dataset")
    args = parser.parse_args()

    # Validate input exists
    if not os.path.exists(args.input):
        log(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)

    if not API_KEY:
        log("[ERROR] Gemini API key not found. Please set the GEMINI_API_KEY environment variable.")
        log("On Windows PowerShell:")
        log("  $env:GEMINI_API_KEY=\"your_api_key_here\"")
        log("On Windows CMD:")
        log("  set GEMINI_API_KEY=your_api_key_here")
        sys.exit(1)

    client = genai.Client(api_key=API_KEY)

    records = load_dataset(args.input)
    if not records:
        log(f"[WARN] No records found in {args.input}")
        return

    log(f"[INFO] Loaded {len(records)} video(s). Starting AI Deep Intelligence Extraction...")
    log(f"[INFO] Output will be saved to: {os.path.abspath(args.output)}")
    log(f"[INFO] Model: {MODEL_NAME}")

    # Load any existing output for resume
    existing_output = load_existing_output(args.output)
    finetuning_dataset = list(existing_output) if existing_output else []

    for idx, rec in enumerate(records):
        log(f"\n== Video {idx + 1}/{len(records)} ===============================")

        # Check if this video was already partially/fully analyzed
        existing_for_video = None
        existing_idx = None
        for i, existing_rec in enumerate(finetuning_dataset):
            if existing_rec.get("video_id") == rec.get("video_id"):
                existing_for_video = existing_rec
                existing_idx = i
                break

        existing_intelligence = []
        if existing_for_video:
            existing_intelligence = existing_for_video.get("trading_intelligence", [])

        try:
            semantic_data = process_video_record(rec, client, existing_intelligence)

            video_result = {
                "video_id": rec.get("video_id"),
                "title": rec.get("title"),
                "trading_intelligence": semantic_data
            }

            # Update or append
            if existing_idx is not None:
                finetuning_dataset[existing_idx] = video_result
            else:
                finetuning_dataset.append(video_result)

            # Save after every video (incremental save)
            save_output(finetuning_dataset, args.output)
            log(f"[SAVED] Progress saved ({len(semantic_data)} data points for this video)")

        except KeyboardInterrupt:
            log("\n[INTERRUPTED] Saving progress before exit...")
            save_output(finetuning_dataset, args.output)
            log(f"[SAVED] Progress saved to {args.output}")
            sys.exit(0)

        except Exception as e:
            log(f"[ERROR] Fatal error analyzing video {rec.get('video_id')}: {e}")
            # Still save what we have
            save_output(finetuning_dataset, args.output)

    total_points = sum(len(v.get("trading_intelligence", [])) for v in finetuning_dataset)
    log(f"\n[DONE] High-fidelity training data saved to {os.path.abspath(args.output)}")
    log(f"[DONE] Total data points extracted: {total_points}")


if __name__ == "__main__":
    main()
