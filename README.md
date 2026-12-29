# AI Video Describe — Core Engine POC

Dockerized proof-of-concept engine that chunks video into timestamped action descriptions, identifies known people via local CPU InsightFace (with optional VLM fallback), consolidates 5-minute compacted stories, and answers grounded memory questions.

Full architecture details are in `Docs/POC_Design_Doc.md`.

## Quick Start (Docker Only)

### 1. Configure `.env`
Create a `.env` file in `C:\w\AIVidoeDescribe` (ignored by `.gitignore`):

```env
OPENROUTER_API_KEY=sk-or-v1-...
WORKSPACE_DIR=C:/path/to/your/workspace
```

- If you omit `WORKSPACE_DIR`, it defaults to `./workspace` inside this project folder.
- You can also override it per command in PowerShell: `$env:WORKSPACE_DIR="C:\my_test_folder"`.

### 2. Organize your workspace folder
Inside your chosen `WORKSPACE_DIR` on the host, place your inputs like this (outputs are created automatically in `runs/`):

```text
<WORKSPACE_DIR>/
├── videos/                  # Put input videos here (e.g., sample.mp4)
├── known_faces/             # Optional reference photos + people.json
│   ├── people.json          # Copy from data/known_faces/people.example.json
│   ├── Alice/
│   │   └── alice_1.jpg
│   └── Bob/
│       └── bob_1.jpg
└── runs/                    # Auto-created outputs: actions.json, actions.md, faces.json, stories.json, stories.md
```

### 3. Build the container image
```powershell
docker compose build
```

### 4. Run the pipeline
You only need to pass the video filename (e.g., `sample.mp4` inside `<WORKSPACE_DIR>\videos\`)—no container paths needed:

**Full pipeline (describe → faces → consolidate):**
```powershell
docker compose run --rm engine run --video sample.mp4 --run-id test01
```

**Or run each step individually:**
```powershell
# 1. Video action description (outputs <WORKSPACE_DIR>\runs\test01\actions.json & actions.md)
docker compose run --rm engine describe --video sample.mp4 --run-id test01

# Optional: override chunk length to 10s without editing config.yaml
docker compose run --rm engine describe --video sample.mp4 --run-id test01 --chunk-sec 10

# 2. Sparse face recognition (outputs <WORKSPACE_DIR>\runs\test01\faces.json)
docker compose run --rm engine faces --video sample.mp4 --run-id test01

# 3. 5-minute story consolidation & compaction (outputs <WORKSPACE_DIR>\runs\test01\stories.json & stories.md)
docker compose run --rm engine consolidate --run-id test01

# 4. Ask questions against saved stories (or upload <WORKSPACE_DIR>\runs\test01\stories.md to Gemini)
docker compose run --rm engine qa --run-id test01 --question "Did I take my medicine?"
```

All outputs are written directly to `<WORKSPACE_DIR>\runs\<run_id>\` on your host, and downloaded InsightFace models are cached in `.cache/insightface/` so they are only fetched once.

## Changing Models & Editing Prompts (No Code Changes or Rebuilds)

- **Models, Sampling & Compression:** Edit `config.yaml` directly (`video_describe.*`, `face_recognition.*`, `consolidation.model`, `qa.model`, and `openrouter.*`). `.env` is only for `OPENROUTER_API_KEY` and `WORKSPACE_DIR`.
- **Prompts:** Edit the plain-text files directly in `prompts/` (bind-mounted into the container):
  - `prompts/video_describe_system.txt` & `prompts/video_describe_user.txt`
  - `prompts/face_vlm_fallback.txt`
  - `prompts/consolidate_system.txt`
  - `prompts/qa_system.txt`

## LLM / VLM Response Caching

Exact API calls (hashed by model, temperature, prompts, and media payload) are automatically cached in `<WORKSPACE_DIR>\.llm_cache\` so repeated runs consume **0 tokens** and skip rate-limit delays. Changing a model, prompt, or video chunk automatically creates a fresh request.

```powershell
# Force-clear the cache on its own
docker compose run --rm engine clear-cache

# Force-clear the cache and immediately run a command
docker compose run --rm engine --clear-cache run --video sample.mp4 --run-id test02

# Bypass the cache for a single run without deleting cached entries
docker compose run --rm engine --no-cache qa --run-id test01 --question "Did I take my medicine?"
```
