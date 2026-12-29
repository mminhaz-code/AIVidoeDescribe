from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import load_config
from src.faces.finder import run_face_finder
from src.memory.consolidator import run_consolidator
from src.memory.qa import run_qa
from src.openrouter_client import OpenRouterClient, clear_llm_cache
from src.video.describer import run_video_describe


def _default_run_id(video_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_") or "video"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{stem}"


def _resolve_video_path(workspace: Path, video_arg: str) -> Path:
    """Resolve a video filename or path inside the workspace."""
    candidate = Path(video_arg)
    if candidate.exists():
        return candidate
    for rel in (workspace / video_arg, workspace / "videos" / video_arg):
        if rel.exists():
            return rel
    return workspace / "videos" / video_arg


def _resolve_under_workspace(workspace: Path, configured_dir: str) -> Path:
    p = Path(configured_dir)
    if p.is_absolute():
        return p
    return workspace / p


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aivideodescribe",
        description="AI Video Describe core engine CLI (Dockerized POC).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--workspace",
        default="/workspace",
        help=(
            "Workspace directory containing videos/, known_faces/, runs/, and .llm_cache/ "
            "(default: /workspace inside Docker)"
        ),
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Force-clear the LLM/VLM response cache before running the command.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the LLM/VLM response cache for this run without deleting cached entries.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # clear-cache
    sub.add_parser("clear-cache", help="Force-clear all cached LLM/VLM responses in the workspace.")

    # describe
    p_desc = sub.add_parser("describe", help="Chunk video and generate timestamped action descriptions.")
    p_desc.add_argument("--video", required=True, help="Video filename in <workspace>/videos/ or path inside workspace.")
    p_desc.add_argument("--run-id", default=None, help="Run identifier (reuse to resume a run).")
    p_desc.add_argument("--start-time", default=None, help="Optional ISO start time, e.g. 2026-12-27T08:00:00.")
    p_desc.add_argument("--chunk-sec", type=int, default=None, help="Override chunk_duration_sec from config.")

    # faces
    p_faces = sub.add_parser("faces", help="Sample frames and identify known faces (InsightFace + optional VLM).")
    p_faces.add_argument("--video", required=True, help="Video filename in <workspace>/videos/ or path inside workspace.")
    p_faces.add_argument("--run-id", required=True, help="Run identifier matching the describe run.")
    p_faces.add_argument("--start-time", default=None, help="Optional ISO start time.")
    p_faces.add_argument("--no-vlm-fallback", action="store_true", help="Disable VLM fallback for this run.")

    # consolidate
    p_cons = sub.add_parser("consolidate", help="Merge actions.json and faces.json into 5-minute compacted stories.")
    p_cons.add_argument("--run-id", required=True, help="Run identifier containing actions.json (and optional faces.json).")

    # run (full pipeline)
    p_run = sub.add_parser("run", help="Run full pipeline: describe -> faces -> consolidate.")
    p_run.add_argument("--video", required=True, help="Video filename in <workspace>/videos/ or path inside workspace.")
    p_run.add_argument("--run-id", default=None, help="Run identifier (auto-generated if omitted).")
    p_run.add_argument("--start-time", default=None, help="Optional ISO start time, e.g. 2026-12-27T08:00:00.")
    p_run.add_argument("--chunk-sec", type=int, default=None, help="Override chunk_duration_sec from config.")
    p_run.add_argument("--no-vlm-fallback", action="store_true", help="Disable VLM fallback for face matching.")

    # qa
    p_qa = sub.add_parser("qa", help="Ask a question grounded in <workspace>/runs/<run_id>/stories.md.")
    p_qa.add_argument("--run-id", required=True, help="Run identifier containing stories.md.")
    p_qa.add_argument("--question", required=True, help="Natural-language question to ask.")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    workspace = Path(args.workspace)
    runs_base = workspace / "runs"
    known_faces_dir = _resolve_under_workspace(workspace, cfg.face_recognition.known_faces_dir)
    cache_dir = _resolve_under_workspace(workspace, cfg.openrouter.cache_dir)

    if args.command == "clear-cache":
        removed = clear_llm_cache(cache_dir)
        print(f"[cache] Cleared {removed} cached LLM/VLM entry(s) from {cache_dir}")
        return 0

    if args.clear_cache:
        removed = clear_llm_cache(cache_dir)
        print(f"[cache] Force-cleared {removed} cached LLM/VLM entry(s) from {cache_dir}")

    cache_enabled = False if args.no_cache else cfg.openrouter.cache_enabled
    client = OpenRouterClient(
        cfg.openrouter,
        cache_dir=cache_dir,
        cache_enabled=cache_enabled,
    )

    if args.command == "describe":
        video_path = _resolve_video_path(workspace, args.video)
        run_id = args.run_id or _default_run_id(video_path)
        run_dir = runs_base / run_id
        run_video_describe(
            video_path=video_path,
            run_dir=run_dir,
            run_id=run_id,
            cfg=cfg,
            client=client,
            start_time=args.start_time,
            chunk_duration_override=args.chunk_sec,
        )
        print(f"[cli] Run ID: {run_id}")
        return 0

    if args.command == "faces":
        video_path = _resolve_video_path(workspace, args.video)
        run_dir = runs_base / args.run_id
        run_face_finder(
            video_path=video_path,
            run_dir=run_dir,
            run_id=args.run_id,
            cfg=cfg,
            client=client,
            known_faces_dir=known_faces_dir,
            start_time=args.start_time,
            disable_vlm_fallback=args.no_vlm_fallback,
        )
        return 0

    if args.command == "consolidate":
        run_dir = runs_base / args.run_id
        run_consolidator(run_dir=run_dir, run_id=args.run_id, cfg=cfg, client=client)
        return 0

    if args.command == "run":
        video_path = _resolve_video_path(workspace, args.video)
        run_id = args.run_id or _default_run_id(video_path)
        run_dir = runs_base / run_id
        print(f"[cli] Starting full pipeline for run_id='{run_id}' in workspace '{workspace}'...")
        run_video_describe(
            video_path=video_path,
            run_dir=run_dir,
            run_id=run_id,
            cfg=cfg,
            client=client,
            start_time=args.start_time,
            chunk_duration_override=args.chunk_sec,
        )
        run_face_finder(
            video_path=video_path,
            run_dir=run_dir,
            run_id=run_id,
            cfg=cfg,
            client=client,
            known_faces_dir=known_faces_dir,
            start_time=args.start_time,
            disable_vlm_fallback=args.no_vlm_fallback,
        )
        run_consolidator(run_dir=run_dir, run_id=run_id, cfg=cfg, client=client)
        print(f"[cli] Pipeline complete. Outputs saved under {run_dir}")
        return 0

    if args.command == "qa":
        run_dir = runs_base / args.run_id
        answer = run_qa(run_dir=run_dir, question=args.question, cfg=cfg, client=client)
        print("\n" + answer + "\n")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
