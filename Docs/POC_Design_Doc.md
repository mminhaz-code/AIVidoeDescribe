# AI Video Describe — Core Engine POC Design Document

**Status:** Draft v1.3  
**Date:** 2026-12-29  
**Source Intent:** `Docs/AIVideoDescribe.md`  
**Reference Snippets:** `CodeSnippets/VideoDecode.py`, `CodeSnippets/FindingAPerson.py`

---

## 1. Executive Summary & Goals

### 1.1 Long-Term Vision
Build an assistive memory system for people living with dementia or Alzheimer's disease. A wearable camera (such as smart glasses) periodically captures first-person video, which a backend analyzes for **(1) what is happening** and **(2) who is present**. The user can later ask a companion phone app natural-language questions such as *"Did I take my medicine?"* or *"Who am I looking at right now?"*

### 1.2 POC Scope
This Proof of Concept (POC) validates the **core offline video-understanding and memory-consolidation engine** on local video files before introducing live wearable streaming, mobile apps, or cloud databases.

| Delivery Phase | Scope (from `AIVideoDescribe.md`) | Output Artifacts |
| :--- | :--- | :--- |
| **Phase 1: Video Describe** | Tasks 1 & 2 — Local CPU frame filtering + contact-sheet encoding + VideoLLM action description with timestamps | `actions.json` and `actions.md` |
| **Phase 2: Face Finder & Story Consolidation** | Tasks 3, 4 & 5 — Sparse frame sampling, hybrid face recognition (InsightFace + optional VLM fallback), 5-minute story consolidation with compaction, and Q&A validation | `faces.json`, `stories.json`, `stories.md`, and optional CLI Q&A |

### 1.3 Key Architectural Decisions
- **Docker-Only Installation & Execution:** All dependencies (Python 3.11, FFmpeg, OpenCV, Pillow, InsightFace, CPU-only ONNX Runtime) are installed and executed exclusively inside Docker, keeping the Windows host clean.
- **Unified Host Workspace (`WORKSPACE_DIR` / `--workspace`):** A single host folder (configured via `WORKSPACE_DIR` in `.env`, defaulting to `./workspace`) holds `videos/`, `known_faces/`, `runs/`, and `.llm_cache/`, bind-mounted to `/workspace` inside the container.
- **Local Pre-Encoding for Constrained VLMs:** Default to **`input_mode: "grid"`** (3×2 timestamped contact-sheet JPEGs at 1 candidate frame every 5s, ViT-friendly 256px tiles, plus local OpenCV blur/duplicate/static-scene filtering) to cut VLM image tokens by ~5x and skip static chunks completely (0 tokens). `frames` and compressed `video` modes remain selectable in `config.yaml`.
- **Hybrid Face Recognition (CPU-Only):** Use **local InsightFace** on `CPUExecutionProvider` as the fast, offline primary matcher, with an **optional VLM fallback** (`google/gemma-4-31b-it:free`, adapted from `FindingAPerson.py`) triggered only for low-confidence or ambiguous detections.
- **Content-Addressed LLM/VLM Caching:** Exact API calls (hashed by model, temperature, prompts, and media payload) are cached on disk in `<workspace>/.llm_cache/` so repeat runs incur 0 tokens, with `clear-cache`, `--clear-cache`, and `--no-cache` controls.
- **Externalized Config & Prompts:** All models, thresholds, and encoding parameters live strictly in `config.yaml` (never `.env`), and all LLM/VLM prompts live in plain-text files under `prompts/`—both bind-mounted so edits require no code changes or Docker rebuilds.
- **Functional Naming:** Modules, config keys, CLI subcommands, and output files use domain names (`video`, `faces`, `memory`, `actions.json`, `faces.json`, `stories.json`) rather than phase prefixes.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    V["Input Video (<workspace>/videos/)"] --> Pre["Local CPU Pre-Encoder (FFmpeg + OpenCV + Pillow)"]
    V --> Sample["Sparse Frame Sampler (default every 30s)"]

    Pre -->|"Static chunk (diff < threshold)"| Skip["Skip VLM (0 tokens)"]
    Pre -->|"Active chunk: 1 Contact Sheet (3x2 JPEG)"| VLM["VLM Describer (google/gemma-4-26b-a4b-it:free)"]
    Cache["Disk LLM Cache (.llm_cache/)"] <--> VLM
    Skip --> OutActions["actions.json + actions.md"]
    VLM --> OutActions

    Faces["Known Faces (<workspace>/known_faces/)"] --> Emb["Cached ArcFace Embeddings"]
    Sample --> IF["InsightFace Local Matcher (CPU)"]
    Emb --> IF

    IF -->|"sim >= high_threshold"| FaceLog["faces.json"]
    IF -->|"low <= sim < high (optional fallback)"| VLM_Face["VLM Fallback (google/gemma-4-31b-it:free)"]
    Cache <--> VLM_Face
    Faces -.->|"Reference Photos"| VLM_Face
    VLM_Face --> FaceLog

    OutActions --> Merge["5-Min Window Aligner & Merger"]
    FaceLog --> Merge
    Merge --> StoryLLM["Story & Compaction LLM (nvidia/nemotron-3.5-lightning:free)"]
    Cache <--> StoryLLM
    StoryLLM --> OutStory["stories.json + stories.md"]

    OutStory --> QA["Q&A Verification (Gemini or Nemotron CLI)"]
    Cache <--> QA
```

### 2.1 Repository & Workspace Layout
```text
AIVidoeDescribe/
├── Docs/
│   ├── AIVideoDescribe.md
│   └── POC_Design_Doc.md
├── CodeSnippets/
│   ├── VideoDecode.py
│   └── FindingAPerson.py
├── Dockerfile                   # Python 3.11-slim + FFmpeg + CPU InsightFace runtime
├── docker-compose.yml           # Bind-mounts WORKSPACE_DIR, config.yaml, prompts/, src/, model cache
├── requirements.txt             # Python dependencies installed inside container
├── env.example                  # Template for .env (OPENROUTER_API_KEY, WORKSPACE_DIR)
├── config.yaml                  # Single source of truth for models, thresholds, encoding, cache
├── prompts/                     # External plain-text prompt templates (bind-mounted)
│   ├── video_describe_system.txt
│   ├── video_describe_user.txt
│   ├── face_vlm_fallback.txt
│   ├── consolidate_system.txt
│   └── qa_system.txt
├── .cache/insightface/          # Host-mounted InsightFace ONNX model cache (gitignored)
└── src/
    ├── cli.py                   # Entry point: describe, faces, consolidate, run, qa, clear-cache
    ├── config.py                # Pydantic config loader (reads config.yaml only)
    ├── openrouter_client.py     # Shared client: SHA-256 disk cache, pacing, Retry-After, JSON parser
    ├── video/
    │   ├── chunker.py           # FFmpeg extraction + OpenCV blur/dedup/static filter + Pillow contact sheet
    │   └── describer.py         # VLM chunk describer, static-chunk bypass & checkpointing
    ├── faces/
    │   ├── registry.py          # Load known_faces/ & build/cache InsightFace embeddings
    │   └── finder.py            # Frame sampling + CPU InsightFace + optional VLM fallback
    ├── memory/
    │   ├── consolidator.py      # 5-min window alignment, story synthesis & compaction guardrails
    │   └── qa.py                # CLI Q&A over stories.md using Nemotron
    └── utils/
        ├── prompts.py           # Prompt file loader
        ├── time_utils.py        # Video offset <-> wall-clock timestamp conversion
        └── markdown_export.py   # Render JSON artifacts to clean Markdown

<WORKSPACE_DIR>/ (any host folder, defaults to ./workspace, gitignored)
├── videos/                      # Input test videos (e.g., sample.mp4)
├── known_faces/                 # Reference photos (<Name>/*.jpg) + people.json + embeddings_cache.npz
├── .llm_cache/                  # SHA-256 cached LLM/VLM JSON responses
└── runs/<run_id>/
    ├── chunks/                  # Extracted frames, contact sheets (*_grid.jpg), or MP4 chunks
    ├── frames/                  # Sparse frames for face matching
    ├── actions.json & actions.md
    ├── faces.json
    └── stories.json & stories.md
```

---

## 3. Configuration (`config.yaml`)

All tunable parameters—models, compression, frame rate, local filters, thresholds, and caching—live strictly in `config.yaml`. `.env` holds only `OPENROUTER_API_KEY` and `WORKSPACE_DIR`.

```yaml
openrouter:
  base_url: "https://openrouter.ai/api/v1"
  api_key_env: "OPENROUTER_API_KEY"
  request_delay_sec: 5.0          # Respect free-tier RPM/TPM limits
  max_retries: 5
  backoff_base_sec: 10.0
  cache_enabled: true             # Cache exact LLM/VLM responses on disk
  cache_dir: ".llm_cache"         # Relative to --workspace (or absolute path)

prompts:
  video_describe_system: "prompts/video_describe_system.txt"
  video_describe_user: "prompts/video_describe_user.txt"
  face_vlm_fallback: "prompts/face_vlm_fallback.txt"
  consolidate_system: "prompts/consolidate_system.txt"
  qa_system: "prompts/qa_system.txt"

video_describe:
  model: "google/gemma-4-26b-a4b-it:free"
  input_mode: "grid"              # "grid" (1 tiled contact sheet, lowest tokens), "frames", or "video"
  chunk_duration_sec: 30          # Default 30-60s; tunable down to 10s
  fps: 0.2                        # 0.2 fps = 1 candidate frame every 5s (up to 6 tiles per 30s chunk)
  max_width: 384                  # Used for "frames" and "video" modes
  crf: 34                         # High MP4 compression (used when input_mode="video")
  jpeg_qscale: 8                  # FFmpeg JPEG quality 2(best)-31(smallest)
  grid_cols: 3
  grid_rows: 2
  tile_width: 256                 # ViT-friendly multiple of 16/32 (3x2 sheet stays ~768x384-512)
  jpeg_quality: 75                # Pillow JPEG quality for stitched contact sheet
  skip_static_chunks: true        # Skip VLM API call (0 tokens) when chunk matches prior scene
  static_scene_threshold: 4.5     # 0-255 grayscale MAD; lower = stricter (0 disables)
  frame_diff_threshold: 4.5       # Drop near-identical consecutive frames inside a chunk (0 disables)
  min_blur_variance: 25.0         # Drop motion-blurred frames below Laplacian variance (0 disables)
  strip_audio: true
  temperature: 0.2
  pass_prev_summary_context: true

face_recognition:
  sample_interval_sec: 30
  known_faces_dir: "known_faces"  # Relative to --workspace (or absolute path)
  insightface:
    model_pack: "buffalo_l"       # Or "buffalo_sc" for lighter/faster CPU inference
    det_size: [640, 640]
    providers: ["CPUExecutionProvider"]
    high_confidence_threshold: 0.45
    low_confidence_threshold: 0.30
  vlm_fallback:
    enabled: true
    model: "google/gemma-4-31b-it:free"
    temperature: 0.1
    max_fallback_calls_per_run: 20
    max_reference_people: 10

consolidation:
  model: "nvidia/nemotron-3.5-lightning:free"
  window_minutes: 5
  max_compacted_minutes: 30
  temperature: 0.2
  never_compact_tags: ["medication", "person_arrived", "person_left", "safety_event"]

qa:
  model: "nvidia/nemotron-3.5-lightning:free"
  temperature: 0.1
```

> **Note from existing snippets:** `CodeSnippets/FindingAPerson.py` uses `base_url="https://openrouter.ai"`, which is missing `/api/v1`. All OpenRouter calls share `src/openrouter_client.py` configured with `https://openrouter.ai/api/v1` (as in `VideoDecode.py`).

---

## 4. Phase 1 Design: Video Describe Engine

**Objective:** Turn a raw input video file into a reliable, timestamped sequence of structured action descriptions saved in `actions.json` and `actions.md`, while minimizing VLM token and RPM usage.

### 4.1 Local CPU Pre-Encoding & Filtering (`src/video/chunker.py`)
To stay comfortably within constrained free-tier VLM context and TPM/RPM limits, `chunker.py` runs three local CPU optimizations before calling OpenRouter:
1. **Contact-Sheet Tiling (`input_mode: "grid"`, default):**
   - Extracts candidate frames at `fps: 0.2` (1 frame every 5s, up to 6 tiles per 30s chunk) and stitches the surviving keyframes into **one single 3×2 RGB JPEG** (`chunk_XXXX_grid.jpg`) with `+MM:SS (HH:MM:SS)` burned onto each tile's top bar.
   - Avoids server-side 1 fps MP4 resampling and pays the per-image vision encoder token overhead **once per chunk** instead of 6–30 times.
2. **Local OpenCV Static-Scene, Duplicate & Blur Filtering:**
   - **Cross-Chunk Static-Scene Skip (`skip_static_chunks: true`):** Compares candidate frames (downscaled 64×64 grayscale MAD) against the previous chunk's last kept frame. If all frames fall below `static_scene_threshold` (`4.5`), marks `is_static=True` so `describer.py` skips the VLM call completely (**0 tokens**).
   - **Blur Rejection (`min_blur_variance: 25.0`):** Drops motion-blurred frames using OpenCV Laplacian variance (always retaining the sharpest frame if all are blurry).
   - **Intra-Chunk Deduplication (`frame_diff_threshold: 4.5`):** Drops near-identical consecutive frames so every tile in the contact sheet adds visual information.
3. **ViT-Friendly Color Sizing:**
   - Resizes each tile to `tile_width: 256` with aspect-matched height rounded to a multiple of 16, keeping the full 3×2 contact sheet compact (~768×384–512, typically **30–80 KB**) while preserving full color (important for pill bottles, food, and stove cues).
- **Alternative Modes:** `input_mode: "frames"` (individual JPEGs) and `input_mode: "video"` (compressed H.264 MP4 at `crf: 34`) remain selectable via `config.yaml`.
- **Wall-Clock Anchoring:** Optional `--start-time` flag (falling back to container `creation_time` metadata or relative `00:00:00`).

### 4.2 VideoLLM Description (`src/video/describer.py`)
- **Model & Prompts:** Calls `video_describe.model` using `prompts/video_describe_system.txt` and `prompts/video_describe_user.txt`.
- **Deterministic Loop & Checkpointing:** Python controls the chunk loop (passing an optional 1-sentence prior summary for continuity) and flushes `actions.json` after every chunk. Re-running with the same `--run-id` resumes from the next unfinished chunk.
- **Static-Chunk Bypass:** When `chunk.is_static` is true, records a local `"ok"` entry (`skipped_vlm_static: true`, `activity_tags: ["static_scene"]`) carrying forward `scene_location` without calling OpenRouter.
- **Action Log Schema (`actions.json` & `actions.md`):** Stores `chunk_index`, `start_offset_sec`, `end_offset_sec`, `wall_clock_start`, `wall_clock_end`, `scene_location`, `summary`, timestamped `events`, `key_objects`, `activity_tags`, `people_visible_count`, `skipped_vlm_static`, and `status`.

---

## 5. Phase 2 Design: Face Finder & Story Consolidation

**Objective:** Identify known individuals across sparsely sampled frames, merge actor sightings with `actions.json` into 5-minute narrative stories, compact uneventful consecutive windows, and support Q&A.

### 5.1 Known-Face Registry (`src/faces/registry.py`)
- Loads 1–5 reference photos per person from `<workspace>/known_faces/<Name>/` and optional relationship metadata from `<workspace>/known_faces/people.json`.
- Extracts and caches 512-d L2-normalized ArcFace embeddings in `<workspace>/known_faces/embeddings_cache.npz` (auto-invalidated when photo sizes or mtimes change).

### 5.2 Sparse Frame Sampling & Hybrid Face Identification (`src/faces/finder.py`)
1. Extracts 1 JPEG frame every `sample_interval_sec` (default `30s`) via `ffmpeg`.
2. **Primary Matcher — Local InsightFace (CPU):** Runs `FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])` with three-band cosine-similarity routing:
   - `sim >= 0.45`: Confirmed match (`match_source: "insightface"`).
   - `0.30 <= sim < 0.45`: Ambiguous → optional VLM fallback (`prompts/face_vlm_fallback.txt` + `google/gemma-4-31b-it:free`, capped by `max_fallback_calls_per_run`).
   - `sim < 0.30`: Logged as `"Unknown"` (never force-assigned a known name).
3. Outputs `<workspace>/runs/<run_id>/faces.json`.

### 5.3 Five-Minute Story Consolidation & Compaction (`src/memory/consolidator.py`)
1. Partitions the timeline into `window_minutes` buckets (default **5 minutes**) and aligns overlapping `actions.json` chunks with deduplicated `faces.json` actor sightings.
2. Calls `consolidation.model` (`nvidia/nemotron-3.5-lightning:free`) with `prompts/consolidate_system.txt` to produce a factual narrative and compaction recommendation.
3. **Python Compaction Guardrails:** Blocks compaction if the merged block would exceed `max_compacted_minutes` (`30m`), contains any tag in `never_compact_tags` (`medication`, `person_arrived`, `person_left`, `safety_event`), or has a changed confirmed actor set.
4. Outputs `<workspace>/runs/<run_id>/stories.json` and `<workspace>/runs/<run_id>/stories.md`.

### 5.4 Q&A Verification Layer (`src/memory/qa.py`)
- **Gemini Direct Q&A:** Upload `<workspace>/runs/<run_id>/stories.md` directly to Gemini.
- **Containerized CLI Q&A:** `docker compose run --rm engine qa --run-id <id> --question "Did I take my medicine?"` using `prompts/qa_system.txt` with strict `[S###]` + timestamp citations.

---

## 6. Reliability, Caching, Safety & Container Runtime

### 6.1 LLM/VLM Caching & Rate-Limit Resilience (`src/openrouter_client.py`)
- **Content-Addressed Disk Cache:** Every call is SHA-256 hashed by `(mode, model, temperature, messages)` and stored in `<workspace>/.llm_cache/<hash>.json`. Exact repeat calls return immediately with **0 tokens** and skip pacing delays.
- **Force-Clear & Bypass Controls:** `clear-cache` subcommand, `--clear-cache` flag, and `--no-cache` flag.
- **Rate-Limit Handling:** Pacing delay (`5.0s`), `Retry-After` header support, exponential backoff with jitter on `429`/`5xx`, detailed error logging, and 1 automatic JSON-repair retry on malformed outputs.

### 6.2 Dementia-Specific Safety & Privacy Principles
- **Zero-Hallucination Bias:** Prompts explicitly forbid inferring unseen actions (e.g., medication or stove use) and require reporting absence honestly.
- **Face Identification Conservatism:** Prefer `"Unknown"` over low-confidence guesses.
- **Local Privacy:** Reference face photos, embeddings, raw videos, and caches remain on the host workspace.

### 6.3 Docker Container & Host Workspace (CPU-Only)
- **Base Image:** `python:3.11-slim` with `ffmpeg`, `build-essential`, `libgl1`, `libglib2.0-0`, `opencv-python-headless`, `pillow`, `onnxruntime`, and `insightface`.
- **Host Bind Mounts (`docker-compose.yml`):**
  - `${WORKSPACE_DIR:-./workspace}:/workspace`
  - `./config.yaml:/app/config.yaml:ro`
  - `./prompts:/app/prompts:ro`
  - `./src:/app/src:ro`
  - `./.cache/insightface:/root/.insightface`
- **Standard Commands:**
  ```powershell
  docker compose build
  docker compose run --rm engine run --video sample.mp4 --run-id test01
  docker compose run --rm engine qa --run-id test01 --question "Did I take my medicine?"
  docker compose run --rm engine clear-cache
  ```

---

## 7. Implementation Checklist & Acceptance Criteria

### 7.1 Phase 1 (Video Describe)
- [x] Docker setup (`Dockerfile`, `docker-compose.yml`, `requirements.txt`, `env.example`, `.gitignore`) and `config.yaml`.
- [x] Shared `openrouter_client.py` with SHA-256 disk cache, `Retry-After` handling, and JSON parsing.
- [x] Externalized `prompts/` templates and `src/video/chunker.py` (contact-sheet `grid` tiling, ViT sizing, OpenCV blur/dedup/static filtering, plus `frames` and `video` modes).
- [x] `src/video/describer.py` with static-chunk VLM bypass, per-chunk checkpointing, and `actions.json` / `actions.md` export.
- [ ] **Acceptance Verification (User Testing):**
  1. `docker compose run --rm engine describe --video sample.mp4 --run-id test01` completes without hitting rate limits using compact `grid` sheets.
  2. Static segments skip VLM calls (0 tokens), and re-running hits `.llm_cache/`.
  3. Changing `chunk_duration_sec`, `fps`, `input_mode`, or `prompts/*.txt` works with zero code changes or rebuilds.

### 7.2 Phase 2 (Face Finder & Story Consolidation)
- [x] `src/faces/registry.py` and `src/faces/finder.py` (CPU InsightFace + optional Gemma 4 VLM fallback).
- [x] `src/memory/consolidator.py` (5-min alignment, Nemotron synthesis, Python compaction guardrails, `stories.json` & `stories.md`).
- [x] `src/memory/qa.py` and unified `src/cli.py`.
- [ ] **Acceptance Verification (User Testing):**
  1. Known faces in `<workspace>/known_faces/` are tagged accurately in `faces.json`; unknown faces stay `"Unknown"`.
  2. Consecutive static 5-minute windows compact while protected events (`medication`, actor changes) stay uncompacted.
  3. Q&A via Gemini or `qa` returns timestamp-grounded answers and honestly reports unrecorded events.

---

## 8. Post-POC Path to Production (Out of Scope for POC)
1. **Live Ingestion:** Replace local file input with a rolling buffer from wearable smart glasses / companion phone upload.
2. **Local Event Triggering:** Optionally add a lightweight CPU ONNX detector (e.g., YOLOv8n) to gate VLM calls on target objects/people.
3. **Persistent Store & Retrieval:** Replace JSON/Markdown files with SQLite/PostgreSQL + vector/keyword search for multi-day memory queries.
4. **Real-Time "Who Am I Looking At?" Path:** Expose `src/faces/finder.py` as a low-latency (<1s) endpoint.
5. **Audio Integration:** Add speech-to-text (e.g., Whisper) alongside visual descriptions.
