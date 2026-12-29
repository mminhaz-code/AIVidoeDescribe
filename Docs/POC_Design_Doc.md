# AI Video Describe — Core Engine POC Design Document

**Status:** Draft v1.2  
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
| **Phase 1: Video Describe** | Tasks 1 & 2 — Configurable video chunking + VideoLLM action description with timestamps | `actions.json` and `actions.md` |
| **Phase 2: Face Finder & Story Consolidation** | Tasks 3, 4 & 5 — Sparse frame sampling, hybrid face recognition (InsightFace + optional VLM fallback), 5-minute story consolidation with compaction, and Q&A validation | `faces.json`, `stories.json`, `stories.md`, and optional CLI Q&A |

### 1.3 Key Architectural Decisions
- **Docker-Only Installation & Execution:** All dependencies (Python 3.11, FFmpeg, InsightFace, CPU-only ONNX Runtime) are installed and run exclusively inside a Docker container, keeping the Windows host clean while accessing host files via bind mounts (`data/`, `runs/`, `config.yaml`).
- **Configurable Chunking:** Default to **30–60 second chunks at 1 fps** (matching `VideoDecode.py` to conserve free-tier OpenRouter API quota), while remaining configurable down to **10 seconds** (as noted in `AIVideoDescribe.md`) via `config.yaml`.
- **Hybrid Face Recognition (CPU-Only):** Use **local InsightFace** on `CPUExecutionProvider` as the fast, offline primary matcher, with an **optional VLM fallback** (`google/gemma-4-31b-it:free`, adapted from `FindingAPerson.py`) triggered only for low-confidence or ambiguous detections.
- **File-First Storage:** Store all intermediate and final outputs as **plain JSON and Markdown files** per run so outputs are human-readable, diffable, resumable, and directly usable for Gemini Q&A or Nemotron CLI Q&A.
- **Functional Naming:** Modules, config keys, CLI subcommands, and output files use domain names (`video`, `faces`, `memory`, `actions.json`, `faces.json`, `stories.json`) rather than phase prefixes.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    V["Input Video File (.mp4)"] --> Split["FFmpeg Chunker (30-60s @ 1fps, tunable to 10s)"]
    V --> Sample["Sparse Frame Sampler (default every 30s)"]

    Split --> VLM["VideoLLM Describer (google/gemma-4-26b-a4b-it:free)"]
    VLM --> OutActions["actions.json + actions.md"]

    Faces["Known Faces Registry (data/known_faces/)"] --> Emb["Cached ArcFace Embeddings"]
    Sample --> IF["InsightFace Local Matcher (CPU)"]
    Emb --> IF

    IF -->|"sim >= high_threshold"| FaceLog["faces.json"]
    IF -->|"low <= sim < high (optional fallback)"| VLM_Face["VLM Fallback (google/gemma-4-31b-it:free)"]
    Faces -.->|"Reference Photos"| VLM_Face
    VLM_Face --> FaceLog

    OutActions --> Merge["5-Min Window Aligner & Merger"]
    FaceLog --> Merge
    Merge --> StoryLLM["Story & Compaction LLM (nvidia/nemotron-3.5-lightning:free)"]
    StoryLLM --> OutStory["stories.json + stories.md"]

    OutStory --> QA["Q&A Verification (Gemini or Nemotron CLI)"]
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
├── docker-compose.yml           # Host bind mounts (data, runs, config, model cache)
├── requirements.txt             # Python dependencies installed inside container
├── .env.example                 # Template for OPENROUTER_API_KEY
├── config.yaml                  # Runtime parameters, model IDs, thresholds
├── .cache/                      # Host-mounted InsightFace ONNX model cache (gitignored)
│   └── insightface/
├── data/                        # Host-mounted inputs
│   ├── videos/                  # Input test videos
│   └── known_faces/             # Reference photos + people.json metadata
│       ├── people.json
│       ├── embeddings_cache.npz
│       ├── Alice/
│       │   ├── alice_1.jpg
│       │   └── alice_2.jpg
│       └── Bob/
│           └── bob_1.jpg
├── runs/                        # Host-mounted per-video run outputs (gitignored)
│   └── <run_id>/
│       ├── chunks/              # Temporary downsampled .mp4 chunks
│       ├── frames/              # Temporary sampled .jpg frames + uncertain crops
│       ├── actions.json
│       ├── actions.md
│       ├── faces.json
│       ├── stories.json
│       └── stories.md
└── src/
    ├── cli.py                   # Entry point: describe, faces, consolidate, run, qa
    ├── config.py                # Config loader & validation
    ├── openrouter_client.py     # Shared OpenAI-compatible client, retries, rate limiting
    ├── video/
    │   ├── chunker.py           # FFmpeg video splitting & downsampling
    │   └── describer.py         # Gemma 4 video description & checkpointing
    ├── faces/
    │   ├── registry.py          # Load known_faces/ & build/cache InsightFace embeddings
    │   └── finder.py            # Frame sampling + InsightFace + optional VLM fallback
    ├── memory/
    │   ├── consolidator.py      # 5-min window alignment, story synthesis & compaction
    │   └── qa.py                # CLI Q&A over stories.md using Nemotron
    └── utils/
        ├── time_utils.py        # Video offset <-> wall-clock timestamp conversion
        └── markdown_export.py   # Render JSON artifacts to clean Markdown
```

---

## 3. Configuration (`config.yaml`)

All tunable parameters live in a single config file so chunk durations, sampling intervals, thresholds, and OpenRouter model slugs can be adjusted without modifying code or rebuilding the Docker image.

```yaml
openrouter:
  base_url: "https://openrouter.ai/api/v1"
  api_key_env: "OPENROUTER_API_KEY"
  request_delay_sec: 3.0          # Respect free-tier RPM limits
  max_retries: 4
  backoff_base_sec: 5.0

video_describe:
  model: "google/gemma-4-26b-a4b-it:free"
  chunk_duration_sec: 30          # Default 30-60s; tunable down to 10s
  fps: 1                          # 1 fps drastically shrinks payload size
  max_width: 640                  # Downscale width (preserving aspect ratio)
  strip_audio: true               # Keep POC payloads small; audio can be enabled later
  temperature: 0.2
  pass_prev_summary_context: true # Pass 1-sentence prior context for continuity

face_recognition:
  sample_interval_sec: 30         # Sparse frame sampling interval
  insightface:
    model_pack: "buffalo_l"       # Or "buffalo_sc" for lighter/faster CPU inference
    det_size: [640, 640]
    providers: ["CPUExecutionProvider"]
    high_confidence_threshold: 0.45     # Cosine similarity >= 0.45 -> confirmed match
    low_confidence_threshold: 0.30      # 0.30..0.45 -> ambiguous (eligible for VLM fallback)
  vlm_fallback:
    enabled: true
    model: "google/gemma-4-31b-it:free"
    temperature: 0.1
    max_fallback_calls_per_run: 20      # Safety cap on free-tier API calls
    max_reference_people: 10

consolidation:
  model: "nvidia/nemotron-3.5-lightning:free"
  window_minutes: 5
  max_compacted_minutes: 30             # Force a new block after 30 mins even if static
  temperature: 0.2
  never_compact_tags: ["medication", "person_arrived", "person_left", "safety_event"]

qa:
  model: "nvidia/nemotron-3.5-lightning:free"
  temperature: 0.1
```

> **Note from existing snippets:** `CodeSnippets/FindingAPerson.py` uses `base_url="https://openrouter.ai"`, which is missing `/api/v1`. All OpenRouter calls must share `src/openrouter_client.py` configured with `https://openrouter.ai/api/v1` (as in `VideoDecode.py`).

---

## 4. Phase 1 Design: Video Describe Engine

**Objective:** Turn a raw input video file into a reliable, timestamped sequence of structured action descriptions saved in `actions.json` and `actions.md`.

### 4.1 Video Chunking & Preprocessing (`src/video/chunker.py`)
- **Tooling:** Invoke `ffmpeg` (installed inside the Docker container) via `subprocess` to segment the input video into fixed-duration MP4 chunks.
- **Downsampling:** Re-encode chunks to `fps=1`, `scale='min(640,iw)':-2`, `libx264` (`-crf 28`, `-preset veryfast`), and `-an` (no audio). A 30–60s clip at 1 fps / 640px typically weighs **200 KB–800 KB**, keeping base64 payloads fast and well within OpenRouter request limits.
- **Wall-Clock Anchoring:** Accept an optional `--start-time "2026-12-27T08:00:00"` CLI flag (defaulting to the video file's metadata creation time or `00:00:00` relative time). Every chunk stores both relative offsets (`start_offset_sec`, `end_offset_sec`) and resolved wall-clock timestamps (`wall_clock_start`, `wall_clock_end`).

### 4.2 VideoLLM Description (`src/video/describer.py`)
- **Model:** `google/gemma-4-26b-a4b-it:free` via OpenRouter `video_url` base64 data URI.
- **Stateless Chunk Processing vs. Tool-Calling Loop:**
  - `VideoDecode.py` used a tool-calling loop (`request_next_chunk`) where the LLM controls iteration. For the POC engine, **Python should control the chunk loop deterministically**, passing only a brief 1-sentence summary of the previous chunk as optional context. This prevents early termination, eliminates tool-call parsing drift on free-tier models, and enables clean per-chunk checkpointing.
- **Prompting Strategy (Alzheimer's / Assistive Focus):**
  - Instruct Gemma 4 to return **strict JSON only** describing:
    1. Concrete physical actions observed (especially daily-living activities: taking pills/medicine, eating, drinking, cooking/stove use, placing objects like keys/glasses/wallet, walking, resting, talking).
    2. Discrete sub-events with approximate timestamps inside the chunk (`MM:SS` relative to chunk start, which Python converts to absolute video offset and wall-clock time).
    3. Apparent location/setting (e.g., kitchen, living room, patio) and key objects.
    4. Whether any people are visible (count/brief visual cue, without guessing names—naming is handled by `src/faces/`).
    5. A strict anti-hallucination rule: *only describe what is visually evident; never infer off-camera actions.*
- **Checkpointing & Resumability:** After each chunk succeeds, immediately flush `actions.json` to disk. On restart with the same `--run-id`, skip already-completed `chunk_index` entries.

### 4.3 Action Log Schema (`actions.json`)
```json
{
  "run_id": "20261227_morning_walk",
  "video_path": "data/videos/morning_routine.mp4",
  "video_duration_sec": 600,
  "wall_clock_origin": "2026-12-27T08:00:00",
  "chunk_duration_sec": 30,
  "fps": 1,
  "model": "google/gemma-4-26b-a4b-it:free",
  "chunks": [
    {
      "chunk_index": 0,
      "start_offset_sec": 0,
      "end_offset_sec": 30,
      "wall_clock_start": "2026-12-27T08:00:00",
      "wall_clock_end": "2026-12-27T08:00:30",
      "scene_location": "kitchen",
      "summary": "The wearer walks to the kitchen counter, picks up a white pill bottle, takes a tablet with a glass of water, and sets the bottle back down.",
      "events": [
        {
          "offset_sec": 8,
          "wall_clock": "2026-12-27T08:00:08",
          "description": "Picked up a white pill bottle from the kitchen counter."
        },
        {
          "offset_sec": 18,
          "wall_clock": "2026-12-27T08:00:18",
          "description": "Swallowed a pill and drank from a clear glass of water."
        }
      ],
      "key_objects": ["pill bottle", "water glass", "kitchen counter"],
      "activity_tags": ["medication", "drinking"],
      "people_visible_count": 0,
      "status": "ok"
    }
  ]
}
```
A companion `actions.md` is automatically generated at the end of the `describe` step for quick human review.

---

## 5. Phase 2 Design: Face Finder & Story Consolidation

**Objective:** Identify known individuals across sparsely sampled frames, merge actor sightings with `actions.json` into 5-minute narrative stories, compact uneventful consecutive windows, and support Q&A.

### 5.1 Known-Face Registry (`src/faces/registry.py`)
- **Directory Structure:** Each known person has a subfolder under `data/known_faces/<Name>/` containing 1–5 clear reference photos (varied lighting/angles improve ArcFace accuracy).
- **Optional Relationship Metadata (`data/known_faces/people.json`):**
  ```json
  {
    "Alice": { "relationship": "daughter", "notes": "Usually visits in the morning" },
    "Bob": { "relationship": "caregiver", "notes": "Helps with afternoon medication" }
  }
  ```
  Attaching relationship labels directly improves answers to *"Who am I talking to?"* (e.g., *"Alice, your daughter"*).
- **Embedding Cache:** On first run (or when photo mtimes change), InsightFace extracts a 512-d L2-normalized ArcFace embedding for each reference photo and stores both per-photo embeddings and per-person mean embeddings in `data/known_faces/embeddings_cache.npz`.

### 5.2 Sparse Frame Sampling & Hybrid Face Identification (`src/faces/finder.py`)
1. **Frame Extraction:** Extract 1 JPEG frame every `sample_interval_sec` (default `30s`) using `ffmpeg` or OpenCV (`cv2.VideoCapture`), recording exact `offset_sec` and `wall_clock`.
2. **Primary Matcher — Local InsightFace (CPU):**
   - Run `FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])` on each sampled frame (or `"buffalo_sc"` for even faster CPU execution).
   - If zero faces are detected, log an empty `detections` list and move on (zero API calls).
   - For each detected face, compute cosine similarity against all known-person embeddings (using max similarity across a person's reference photos for better pose tolerance).
   - **Three-Band Routing:**
     - **High Confidence (`sim >= 0.45`):** Record confirmed match (`match_source: "insightface"`).
     - **Ambiguous Band (`0.30 <= sim < 0.45`)** or **Low-Quality/Side-Profile Face:** If `vlm_fallback.enabled` is `true` and fallback budget remains, route to VLM fallback.
     - **Below Low Threshold (`sim < 0.30`):** Record as `name: "Unknown"` (`match_source: "insightface"`). Never force-assign a known name.
3. **Optional Fallback — VLM Reference Matching:**
   - Uses `google/gemma-4-31b-it:free` via `openrouter_client.py` (adapted from `FindingAPerson.py`).
   - Sends the reference photos of the top candidate(s) (or all known faces up to `max_reference_people: 10`) interleaved with the target video frame (and optionally the cropped face) at `temperature=0.1`.
   - Prompt explicitly allows `"Unknown"` / empty match list if no reference person clearly matches.
   - Records `match_source: "vlm_fallback"` alongside the VLM's confidence and brief visual reason.

#### Face Log Schema (`faces.json`)
```json
{
  "run_id": "20261227_morning_walk",
  "sample_interval_sec": 30,
  "vlm_fallback_calls_used": 1,
  "samples": [
    {
      "sample_index": 4,
      "offset_sec": 120,
      "wall_clock": "2026-12-27T08:02:00",
      "frame_path": "runs/20261227_morning_walk/frames/frame_000120.jpg",
      "detections": [
        {
          "name": "Alice",
          "relationship": "daughter",
          "confidence": 0.68,
          "match_source": "insightface",
          "bbox": [210, 88, 340, 245]
        }
      ]
    }
  ]
}
```

### 5.3 Five-Minute Story Consolidation & Compaction (`src/memory/consolidator.py`)
1. **Temporal Windowing:** Partition the video timeline into consecutive `window_minutes` buckets (default **5 minutes**, e.g., `[0:00–5:00)`, `[5:00–10:00)`).
2. **Action + Actor Alignment:** For each 5-minute window, collect:
   - All chunks from `actions.json` overlapping the window (summaries, sub-events, locations, `activity_tags`, `key_objects`).
   - All detections from `faces.json` within the window, deduplicated into unique actors with first/last seen timestamps and relationships.
3. **Story Synthesis (`nvidia/nemotron-3.5-lightning:free`):**
   - Pass the aligned 5-minute JSON bundle **plus the immediately preceding story block** (if any) to Nemotron in a single structured JSON call.
   - Ask Nemotron to return:
     - `should_compact_with_previous` (`bool`) and `compaction_reason` (`string`): `true` **only** if the setting, actors, and ongoing activity are substantially unchanged from the previous block (e.g., sitting in the living room watching TV).
     - `narrative` (`string`): A clear, factual 2–4 sentence story (either for the new 5-minute window, or the merged narrative covering the extended timeframe if compacted).
     - `actors` (`list[str]`): Named people present (e.g., `["Alice (daughter)"]`).
     - `key_events` (`list[str]`): Bullet-ready notable events (medication, meals, visitors, placing items).
     - `location` (`string`).
4. **Compaction Guardrails (Enforced in Python):**
   - Even if the LLM suggests compacting, Python **blocks compaction** if:
     - The merged block would exceed `max_compacted_minutes` (default `30` minutes), OR
     - Either window contains a protected tag in `never_compact_tags` (e.g., `medication`, `person_arrived`, `person_left`, `safety_event`), OR
     - The set of confirmed known actors changed between the previous block and the current window.
   - This guarantees high-value memory events are never diluted into long idle summaries.

#### Consolidated Stories Schema (`stories.json`)
```json
{
  "run_id": "20261227_morning_walk",
  "window_minutes": 5,
  "model": "nvidia/nemotron-3.5-lightning:free",
  "stories": [
    {
      "story_id": "S001",
      "start_offset_sec": 0,
      "end_offset_sec": 300,
      "wall_clock_start": "2026-12-27T08:00:00",
      "wall_clock_end": "2026-12-27T08:05:00",
      "compacted_windows": 1,
      "location": "kitchen",
      "actors": ["Alice (daughter)"],
      "activity_tags": ["medication", "drinking", "conversation"],
      "key_events": [
        "08:00:18 - Took a pill from a white pill bottle with a glass of water.",
        "08:02:00 - Alice (daughter) entered the kitchen and spoke briefly."
      ],
      "narrative": "At 8:00 AM in the kitchen, you took a tablet from a white pill bottle with a glass of water. Around 8:02 AM, your daughter Alice joined you in the kitchen and chatted with you.",
      "source_chunk_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    }
  ]
}
```

#### Markdown Journal Output (`stories.md`)
`stories.md` formats each story block cleanly so it can be read by a human or uploaded directly to Gemini for Q&A:
```markdown
# Activity & People Log — 2026-12-27

## [S001] 08:00 – 08:05 | Kitchen
- **People Present:** Alice (daughter)
- **Key Events:**
  - `08:00:18` — Took a pill from a white pill bottle with a glass of water.
  - `08:02:00` — Alice (daughter) entered the kitchen.
- **Summary:** At 8:00 AM in the kitchen, you took a tablet from a white pill bottle with a glass of water. Around 8:02 AM, your daughter Alice joined you in the kitchen and chatted with you.
```

### 5.4 Q&A Verification Layer (`src/memory/qa.py`)
Two supported verification paths for Task 5:
1. **Gemini Direct Q&A (Zero-Code Path):** Open or attach `runs/<run_id>/stories.md` directly from the Windows host in Gemini and ask target questions.
2. **Containerized CLI Q&A (`docker compose run --rm engine qa --run-id <id> --question "Did I take my medicine?"`):**
   - Loads `runs/<run_id>/stories.md` into the context of `nvidia/nemotron-3.5-lightning:free`.
   - Enforces a strict grounding prompt: cite the `[S###]` block ID and timestamp for every claim; if an event is not in the log, reply *"I do not see a record of that in the video log."*

---

## 6. Reliability, Safety & Container Runtime

### 6.1 API Rate Limits & JSON Robustness
- **Free-Tier OpenRouter Limits:** Free endpoints (`:free`) enforce strict requests-per-minute and daily limits and can return HTTP `429` or `502`/`503`. `openrouter_client.py` will implement:
  - Fixed pacing delay (`request_delay_sec: 3.0`) between calls.
  - Exponential backoff with jitter on `429` / `5xx`.
  - Strict JSON extraction helper (stripping markdown code fences like ```` ```json ```` if the model wraps JSON) with 1 retry on malformed JSON before marking a chunk `status: "error"` and continuing.
- **Cost & Quota Math:** For a 15-minute test video:
  - At `chunk_duration_sec: 60` → **15 video-describe calls** + **3 story-consolidation calls** + **0–5 VLM face fallbacks** (~20 total calls).
  - At `chunk_duration_sec: 10` → **90 video-describe calls** (likely to hit free-tier daily caps on long videos; best reserved for short 1–3 minute fine-grained tests).

### 6.2 Dementia-Specific Safety & Accuracy Principles
- **Zero-Hallucination Bias:** For medication or safety questions (*"Did I take my medicine?"*, *"Did I turn off the stove?"*), a false positive is dangerous. Both video-describe and consolidation prompts must instruct models to report uncertainty explicitly rather than guessing.
- **Face Identification Conservatism:** Prefer `"Unknown"` over a low-confidence guess. The three-band InsightFace + VLM fallback design prevents mislabeling a stranger as a family member.
- **Local Privacy:** Reference face photos, embeddings, and raw video chunks remain local on the host disk (mounted into the container). Only downsampled chunks and ambiguous frames (when VLM fallback is enabled) leave the machine via OpenRouter.

### 6.3 Docker Container & Host File Access (CPU-Only)
All runtime dependencies are built and executed inside Docker (Docker Desktop is already installed on the host), eliminating host-side FFmpeg, Python 3.14, or MSVC Build Tools setup:

- **Base Image:** `python:3.11-slim` (Linux `x86_64`, clean wheel and build support for `insightface` and `onnxruntime`).
- **System Packages (in `Dockerfile`):** `ffmpeg`, `build-essential`, `libgl1`, `libglib2.0-0`.
- **Python Packages (in `requirements.txt`):** `openai`, `pyyaml`, `pydantic`, `opencv-python-headless`, `numpy`, `onnxruntime`, `insightface`.
- **CPU-Only Execution:** `onnxruntime` runs on `CPUExecutionProvider`. At a 30-second frame sampling rate (~2 frames/minute), CPU inference with `buffalo_l` (~0.3–1.0s/frame) or `buffalo_sc` (~0.1–0.3s/frame) is fast enough without GPU passthrough.
- **Host Bind Mounts (`docker-compose.yml`):**
  - `./data:/app/data` — Read input videos and known-face photos directly from the host.
  - `./runs:/app/runs` — Persist all run outputs (`actions.json`, `actions.md`, `faces.json`, `stories.json`, `stories.md`) directly to the host.
  - `./config.yaml:/app/config.yaml:ro` — Tune chunk size, models, or thresholds on the host without rebuilding the image.
  - `./.cache/insightface:/root/.insightface` — Cache downloaded InsightFace ONNX model packs on the host so they are only fetched once.
- **Secrets:** Pass `OPENROUTER_API_KEY` via a gitignored `.env` file (`env_file: .env`).
- **Standard Workflow:**
  ```powershell
  # Build once
  docker compose build

  # Run video description
  docker compose run --rm engine describe --video /app/data/videos/sample.mp4

  # Run full pipeline (describe + faces + consolidate)
  docker compose run --rm engine run --video /app/data/videos/sample.mp4

  # Ask a question against saved stories
  docker compose run --rm engine qa --run-id <run_id> --question "Did I take my medicine?"
  ```

---

## 7. Implementation Plan & Acceptance Criteria

### 7.1 Phase 1 Implementation Checklist (Video Describe)
- [ ] Create `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.env.example`, and `config.yaml`.
- [ ] Set up `src/` scaffold and shared `openrouter_client.py` with retry/backoff and JSON parsing.
- [ ] Implement `src/video/chunker.py` using `ffmpeg` with configurable `chunk_duration_sec` (default 30–60s, tunable to 10s), `fps=1`, and downscaling.
- [ ] Implement `src/video/describer.py` calling `google/gemma-4-26b-a4b-it:free` with per-chunk checkpointing to `actions.json`.
- [ ] Implement Markdown exporter to generate `actions.md`.
- [ ] **Phase 1 Acceptance Criteria:**
  1. `docker compose build` succeeds cleanly with zero host-side Python or FFmpeg installations.
  2. `docker compose run --rm engine describe --video /app/data/videos/sample.mp4` completes on a 3–5 minute test video and writes outputs directly to the host `runs/<run_id>/` folder.
  3. Changing `chunk_duration_sec` in `config.yaml` from `60` to `10` works without rebuilding the Docker image.
  4. Stopping the container mid-run and re-running with the same `--run-id` resumes from the next unprocessed chunk.
  5. `actions.json` and `actions.md` accurately capture timestamped actions (e.g., picking up an object, walking rooms).

### 7.2 Phase 2 Implementation Checklist (Face Finder & Story Consolidation)
- [ ] Implement `src/faces/registry.py` to load `data/known_faces/` + `people.json` and cache InsightFace embeddings.
- [ ] Implement `src/faces/finder.py` for sparse frame sampling (`30s`), local CPU InsightFace matching inside the container, and three-band routing to optional `google/gemma-4-31b-it:free` fallback.
- [ ] Implement `src/memory/consolidator.py` to align `actions.json` + `faces.json` into 5-minute windows, synthesize stories via `nvidia/nemotron-3.5-lightning:free`, and apply compaction + guardrails.
- [ ] Export `stories.json` and `stories.md`, and implement `src/memory/qa.py` for CLI Q&A testing.
- [ ] **Phase 2 Acceptance Criteria:**
  1. Known faces appearing in a test video are correctly tagged with names and timestamps in `faces.json`; unknown faces are logged as `"Unknown"` (no false-positive name assignments).
  2. Ambiguous test frames (e.g., partial side profile) trigger the VLM fallback when enabled, and skip it cleanly when `vlm_fallback.enabled: false`.
  3. Two consecutive uneventful 5-minute windows compact into a single story block, while a window containing a medication event or a newly arriving person is **not** compacted away.
  4. Asking *"Did I take my medicine?"* and *"Who did I see?"* against `stories.md` (via Gemini or containerized `qa`) returns accurate, timestamp-grounded answers—and honestly reports when an asked-about event did not occur.

---

## 8. Post-POC Path to Production (Out of Scope for POC)

Once both POC phases are validated, the modular boundaries in `src/` map cleanly to the production system:
1. **Live Ingestion:** Replace `src/video/chunker.py`'s local file input with a rolling buffer from wearable smart glasses / companion phone upload.
2. **Persistent Store & Retrieval:** Replace JSON/Markdown files with SQLite/PostgreSQL + vector/keyword search for multi-day memory queries.
3. **Real-Time "Who Am I Looking At?" Path:** Bypass the 5-minute batch consolidator and expose `src/faces/finder.py` as a low-latency (<1s) endpoint using local InsightFace.
4. **Audio Integration:** Add speech-to-text (e.g., Whisper) alongside visual descriptions to capture spoken reminders and conversations.
