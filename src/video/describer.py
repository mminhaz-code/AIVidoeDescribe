from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.openrouter_client import OpenRouterClient
from src.utils.markdown_export import export_actions_markdown
from src.utils.prompts import load_prompt
from src.utils.time_utils import (
    format_short_time,
    format_wall_clock,
    parse_relative_timestamp_sec,
    resolve_wall_clock_origin,
)
from src.video.chunker import VideoChunk, chunk_video


def _encode_file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _load_existing_actions(actions_path: Path) -> Dict[int, Dict[str, Any]]:
    if not actions_path.exists():
        return {}
    try:
        data = json.loads(actions_path.read_text(encoding="utf-8"))
        return {
            int(c["chunk_index"]): c
            for c in data.get("chunks", [])
            if c.get("status") == "ok"
        }
    except Exception:
        return {}


def _media_hint_for_mode(mode: str, chunk: VideoChunk) -> str:
    if mode == "grid":
        return (
            f"The attached single image is a chronological contact sheet ({chunk.kept_frame_count} tile(s), "
            "ordered left-to-right, top-to-bottom) with relative +MM:SS timestamps labeled at the top of each tile."
        )
    if mode == "frames":
        return (
            f"The attached {chunk.kept_frame_count} image(s) are chronological keyframes sampled from this clip."
        )
    return "The attached clip is a compressed video segment."


def _build_chunk_content(chunk: VideoChunk, user_prompt: str, mode: str) -> tuple[List[Dict[str, Any]], str]:
    content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    if mode == "grid" and chunk.grid_path is not None:
        size_kb = chunk.grid_path.stat().st_size / 1024
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{_encode_file_b64(chunk.grid_path)}"
                },
            }
        )
        return (
            content,
            f"1 grid image ({chunk.kept_frame_count}/{chunk.raw_frame_count} tiles), {size_kb:.1f} KB",
        )

    if mode == "frames" and chunk.frames:
        total_bytes = 0
        for offset_sec, wall_clock, frame_path in chunk.frames:
            total_bytes += frame_path.stat().st_size
            rel_sec = max(0.0, offset_sec - chunk.start_offset_sec)
            mins, secs = divmod(int(round(rel_sec)), 60)
            content.append(
                {
                    "type": "text",
                    "text": f"Frame at +{mins:02d}:{secs:02d} ({format_short_time(wall_clock)}):",
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{_encode_file_b64(frame_path)}"
                    },
                }
            )
        return (
            content,
            f"{len(chunk.frames)}/{chunk.raw_frame_count} frames, {total_bytes / 1024:.1f} KB",
        )

    assert chunk.path is not None
    size_kb = chunk.path.stat().st_size / 1024
    content.append(
        {
            "type": "video_url",
            "video_url": {"url": f"data:video/mp4;base64,{_encode_file_b64(chunk.path)}"},
        }
    )
    return content, f"mp4, {size_kb:.1f} KB"


def run_video_describe(
    *,
    video_path: Path,
    run_dir: Path,
    run_id: str,
    cfg: AppConfig,
    client: Optional[OpenRouterClient] = None,
    start_time: Optional[str] = None,
    chunk_duration_override: Optional[int] = None,
) -> Path:
    """Chunk video and describe each chunk via OpenRouter VLM with local filtering & checkpointing."""
    vcfg = cfg.video_describe.model_copy(deep=True)
    if chunk_duration_override is not None:
        vcfg.chunk_duration_sec = chunk_duration_override
    mode = (vcfg.input_mode or "grid").strip().lower()

    run_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = run_dir / "chunks"
    actions_json_path = run_dir / "actions.json"
    actions_md_path = run_dir / "actions.md"

    origin: Optional[datetime] = resolve_wall_clock_origin(video_path, start_time)
    step_desc = f"1 frame every {1.0 / vcfg.fps:.1f}s" if vcfg.fps < 1 else f"{vcfg.fps} fps"
    size_desc = f"tile {vcfg.tile_width}px ({vcfg.grid_cols}x{vcfg.grid_rows})" if mode == "grid" else f"max width {vcfg.max_width}px"
    print(
        f"[describe] Preparing '{video_path}' ({mode} mode, {vcfg.chunk_duration_sec}s chunks, "
        f"{step_desc}, {size_desc})..."
    )
    duration_sec, chunks = chunk_video(video_path, chunks_dir, vcfg, origin)
    static_count = sum(1 for c in chunks if c.is_static)
    print(
        f"[describe] Prepared {len(chunks)} chunk(s) covering {duration_sec:.1f}s "
        f"({static_count} static chunk(s) eligible to skip VLM)."
    )

    completed_map = _load_existing_actions(actions_json_path)
    if completed_map:
        print(f"[describe] Resuming run '{run_id}': {len(completed_map)} chunk(s) already completed.")

    system_prompt = load_prompt(cfg.prompts.video_describe_system)
    user_prompt_template = load_prompt(cfg.prompts.video_describe_user)
    client = client or OpenRouterClient(cfg.openrouter)
    results_by_idx: Dict[int, Dict[str, Any]] = dict(completed_map)
    prev_entry: Optional[Dict[str, Any]] = None

    def _save_checkpoint() -> Dict[str, Any]:
        ordered = [results_by_idx[i] for i in sorted(results_by_idx.keys())]
        payload = {
            "run_id": run_id,
            "video_path": str(video_path),
            "video_duration_sec": round(duration_sec, 2),
            "wall_clock_origin": origin.isoformat(timespec="seconds") if origin else None,
            "input_mode": mode,
            "chunk_duration_sec": vcfg.chunk_duration_sec,
            "fps": vcfg.fps,
            "model": vcfg.model,
            "chunks": ordered,
        }
        actions_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    for chunk in chunks:
        if chunk.chunk_index in results_by_idx and results_by_idx[chunk.chunk_index].get("status") == "ok":
            prev_entry = results_by_idx[chunk.chunk_index]
            continue

        # Local static-scene skip (0 tokens, 0 API calls)
        if chunk.is_static and prev_entry is not None:
            print(
                f"[describe] Chunk {chunk.chunk_index + 1}/{len(chunks)} "
                f"({chunk.wall_clock_start} - {chunk.wall_clock_end}) -> "
                f"SKIPPED VLM (static scene, diff={chunk.static_diff_score}, 0 tokens)"
            )
            entry = {
                "chunk_index": chunk.chunk_index,
                "start_offset_sec": chunk.start_offset_sec,
                "end_offset_sec": chunk.end_offset_sec,
                "wall_clock_start": chunk.wall_clock_start,
                "wall_clock_end": chunk.wall_clock_end,
                "scene_location": prev_entry.get("scene_location", "unknown"),
                "summary": "Scene remained visually unchanged from the previous segment.",
                "events": [],
                "key_objects": list(prev_entry.get("key_objects") or []),
                "activity_tags": ["static_scene"],
                "people_visible_count": int(prev_entry.get("people_visible_count") or 0),
                "skipped_vlm_static": True,
                "static_diff_score": chunk.static_diff_score,
                "status": "ok",
            }
            results_by_idx[chunk.chunk_index] = entry
            _save_checkpoint()
            continue

        prev_summary = prev_entry.get("summary", "") if prev_entry else ""
        context_line = ""
        if vcfg.pass_prev_summary_context and prev_summary:
            context_line = f"Brief context from immediately preceding clip: {prev_summary}\n"

        user_prompt = user_prompt_template.format(
            context_line=context_line,
            wall_clock_start=chunk.wall_clock_start,
            wall_clock_end=chunk.wall_clock_end,
            duration_sec=chunk.end_offset_sec - chunk.start_offset_sec,
            media_hint=_media_hint_for_mode(mode, chunk),
        )
        user_content, payload_info = _build_chunk_content(chunk, user_prompt, mode)
        print(
            f"[describe] Analyzing chunk {chunk.chunk_index + 1}/{len(chunks)} "
            f"({chunk.wall_clock_start} - {chunk.wall_clock_end}, {payload_info})..."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            parsed = client.chat_json(
                model=vcfg.model,
                messages=messages,
                temperature=vcfg.temperature,
            )
            seg_len = max(0.0, chunk.end_offset_sec - chunk.start_offset_sec)
            normalized_events = []
            for ev in parsed.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                rel_sec = parse_relative_timestamp_sec(ev.get("time_in_chunk", "00:00"), seg_len)
                abs_offset = round(chunk.start_offset_sec + rel_sec, 2)
                normalized_events.append(
                    {
                        "offset_sec": abs_offset,
                        "wall_clock": format_wall_clock(origin, abs_offset),
                        "description": str(ev.get("description", "")).strip(),
                    }
                )

            summary = str(parsed.get("summary", "")).strip()
            entry = {
                "chunk_index": chunk.chunk_index,
                "start_offset_sec": chunk.start_offset_sec,
                "end_offset_sec": chunk.end_offset_sec,
                "wall_clock_start": chunk.wall_clock_start,
                "wall_clock_end": chunk.wall_clock_end,
                "scene_location": str(parsed.get("scene_location", "unknown")).strip(),
                "summary": summary,
                "events": normalized_events,
                "key_objects": [str(x).strip() for x in (parsed.get("key_objects") or []) if str(x).strip()],
                "activity_tags": [
                    str(x).strip().lower() for x in (parsed.get("activity_tags") or []) if str(x).strip()
                ],
                "people_visible_count": int(parsed.get("people_visible_count") or 0),
                "skipped_vlm_static": False,
                "status": "ok",
            }
            prev_entry = entry
        except Exception as exc:
            print(f"[describe] Error on chunk {chunk.chunk_index}: {exc}")
            entry = {
                "chunk_index": chunk.chunk_index,
                "start_offset_sec": chunk.start_offset_sec,
                "end_offset_sec": chunk.end_offset_sec,
                "wall_clock_start": chunk.wall_clock_start,
                "wall_clock_end": chunk.wall_clock_end,
                "status": "error",
                "error": str(exc),
            }

        results_by_idx[chunk.chunk_index] = entry
        _save_checkpoint()

    final_payload = _save_checkpoint()
    export_actions_markdown(final_payload, actions_md_path)
    print(f"[describe] Saved {actions_json_path} and {actions_md_path}")
    return actions_json_path
