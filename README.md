# 📊 YouTube Trading Data Extractor & AI Semantic Analyzer

A high-performance, multi-stage **multimodal AI pipeline** designed to ingest live-trading streams from YouTube, extract high-fidelity chart frames and vocal transcripts, and analyze them using **Google Gemini 2.5 Flash**. 

The result is a highly structured, semantically rich JSON dataset optimized for training and fine-tuning advanced autonomous AI trading models in:
- **Technical Analysis**: Support/Resistance levels, moving averages, trendlines, and Fibonacci zones.
- **Strategic Discretion**: Stop Loss/Take Profit settings, trade triggers (FVG sweeps, breakouts), and trade management.
- **Trading Psychology & FOMO Control**: Vocal cues, rules-based discipline, emotional calmness, and candle-close patience.

---

## 🏗️ Architecture & Pipeline Flow

The system runs as an end-to-end 5-stage pipeline, maximizing efficiency by streaming content directly from YouTube without downloading massive video files to your hard drive.

```mermaid
flowchart TD
    YT["🔴 YouTube Video URL"] -->|"yt-dlp"| META["Video Metadata\n(Title, Tags, Upload Date)"]
    YT -->|"yt-dlp --get-url"| STREAM["HTTP Video Stream URL"]
    YT -->|"yt-dlp --subs"| VTT[".vtt Subtitle File"]

    STREAM -->|"OpenCV Fast Frame Grab"| FRAMES["JPEG Chart Frames\n(1 frame every 5s)"]
    VTT -->|"Regex Caption Parser"| TRANS["Transcript Segments\n{start, end, text}"]

    META --> COMPILER["compiler.py"]
    FRAMES --> COMPILER
    TRANS --> COMPILER

    COMPILER -->|"Unified JSON-Lines"| JSONL[("data.jsonl")]

    JSONL -->|"Multimodal Frame Batches\n(4 frames + spoken words)"| GEMINI["🧠 Gemini 2.5 Flash API"]

    GEMINI -->|"Semantic Intelligence"| DATASET[("training_data.json\n(Fine-Tuning Dataset)")]

    style YT fill:#ff4444,stroke:#333,color:#fff
    style STREAM fill:#ffbb33,stroke:#333,color:#fff
    style JSONL fill:#00C851,stroke:#333,color:#fff
    style GEMINI fill:#33b5e5,stroke:#333,color:#fff
    style DATASET fill:#2BBBAD,stroke:#333,color:#fff
```

---

## ⚡ Key Features

- **💡 Zero-Storage Streaming**: OpenCV reads and decodes video frames directly from YouTube’s temporary HTTP stream URLs. No video files are saved locally, saving gigabytes of disk space.
- **🚀 Multi-Language Subtitle Fallback**: Fetches original Hindi (`hi-orig`), standard Hindi (`hi`), or English (`en`) automatic captions, with a robust 45-second download timeout.
- **⚡ Fast Frame Skipping**: OpenCV advances via `cap.grab()` and only decodes pixels via `cap.retrieve()` at target intervals (every 5 seconds), boosting processing speed by **10x**.
- **💾 Crash-Safe & Resume Support**: The AI Analyzer runs incrementally. If a rate limit or crash occurs, it saves state atomically and skips already-analyzed batches upon restart.
- **🛡️ Rate Limit Resiliency**: Implements an automatic 5-retry exponential backoff with longer wait times specifically tuned for the Google Gemini Free Tier quota (15 RPM).

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ and Git installed.

### 2. Setup & Installation
```powershell
# Clone the repository
git clone https://github.com/raidipanshu25/yttradinngdata.git
cd yttradinngdata

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Windows CMD:
.\venv\Scripts\activate.bat
# On Linux/macOS:
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Configure API Keys
The AI Analyzer relies on **Google Gemini**. Set your API key as an environment variable:
```powershell
# Windows PowerShell
$env:GEMINI_API_KEY="AIzaSyYourGeminiApiKeyHere"

# Windows CMD
set GEMINI_API_KEY=AIzaSyYourGeminiApiKeyHere

# Linux/macOS
export GEMINI_API_KEY="AIzaSyYourGeminiApiKeyHere"
```

---

## 📖 How to Run

### Step 1: Run the Extraction Pipeline
Extract frames, transcripts, and metadata from a live trading video directly into `data.jsonl`:
```powershell
python pipeline.py --urls "https://www.youtube.com/live/is-SY9qlRCk"
```

*To crawl an entire channel for videos uploaded in the past year:*
```powershell
python pipeline.py --urls "https://www.youtube.com/@BoomingBulls/videos" --limit 5
```

### Step 2: Run the Multimodal AI Analyzer
Send chronological frame sequences and matched spoken transcripts to Gemini to construct the structured intelligence dataset:
```powershell
python analyzer.py --input data.jsonl --output training_data.json
```

---

## 🛠️ Utility Scripts

### Ingest Subtitles Separately
If YouTube subtitles rate-limited or failed during the initial pipeline run, you can download the `.vtt` file manually and inject it directly into the dataset without re-extracting frames:
```powershell
python inject_subtitles.py --vtt downloads/is-SY9qlRCk/is-SY9qlRCk.hi.vtt
```

### Inspect the Dataset
Quickly preview and inspect structured records from the JSON-Lines file:
```powershell
# Inspect the first 3 records
python inspect_dataset.py --n 3

# Inspect all records
python inspect_dataset.py --all
```

---

## 📁 Directory Structure

```
yttradinngdata/
├── pipeline.py            # Master orchestrator (Downloader -> Extractor -> Compiler)
├── downloader.py          # Handles yt-dlp metadata & streaming link resolution
├── extractor.py           # Handles OpenCV frame extraction & VTT subtitle parsing
├── compiler.py            # Compiles frames, transcript, & metadata into data.jsonl
├── analyzer.py            # Multi-modal Gemini AI agent (produces training_data.json)
├── inject_subtitles.py    # Utility to manually inject subtitles into data.jsonl
├── inspect_dataset.py     # Utility to pretty-print data.jsonl records in the terminal
├── requirements.txt       # Python dependencies
├── .gitignore             # Configured to exclude heavy local frames & logs
├── data.jsonl             # Working local dataset (JSONL)
└── README.md              # Premium documentation (this file)
```

---

## 📜 Dependencies
- `google-genai` (Official modern Google Gemini API Client)
- `opencv-python` (High-performance computer vision)
- `yt-dlp` (Advanced YouTube stream downloader)
- `webvtt-py` (VTT Subtitle parser)
