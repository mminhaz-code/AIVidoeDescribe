from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.config import AppConfig
from src.openrouter_client import OpenRouterClient
from src.utils.markdown_export import export_stories_markdown
from src.utils.prompts import load_prompt
from src.utils.time_utils import format_wall_clock


def _format_actor(name: str, relationship: str) -> str:
    if relationship:
        return f"{name} ({relationship})"
    return name


def _collect_window_bundle(
    *,
    window_start: float,
    window_end: float,
    origin: Optional[datetime],
    chunks: List[Dict[str, Any]],
    face_samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    window_chunks = [
        c
        for c in chunks
        if c.get("status") == "ok"
        and float(c.get("end_offset_sec", 0)) > window_start
        and float(c.get("start_offset_sec", 0)) < window_end
    ]

    window_faces = [
        s
        for s in face_samples
        if window_start <= float(s.get("offset_sec", -1)) < window_end
    ]

    actors_seen: Dict[str, Dict[str, Any]] = {}
    unknown_sightings = 0
    for sample in window_faces:
        wc = sample.get("wall_clock", "")
        for det in sample.get("detections") or []:
            name = str(det.get("name", "Unknown")).strip()
            if name == "Unknown":
                unknown_sightings += 1
                continue
            rel = str(det.get("relationship", "")).strip()
            label = _format_actor(name, rel)
            if label not in actors_seen:
                actors_seen[label] = {
                    "actor": label,
                    "first_seen": wc,
                    "last_seen": wc,
                    "sightings": 1,
                }
            else:
                actors_seen[label]["last_seen"] = wc
                actors_seen[label]["sightings"] += 1

    tags: Set[str] = set()
    chunk_indices: List[int] = []
    compact_chunks: List[Dict[str, Any]] = []
    for c in window_chunks:
        chunk_indices.append(int(c["chunk_index"]))
        for t in c.get("activity_tags") or []:
            tags.add(str(t).strip().lower())
        compact_chunks.append(
            {
                "chunk_index": c["chunk_index"],
                "wall_clock_start": c.get("wall_clock_start"),
                "wall_clock_end": c.get("wall_clock_end"),
                "scene_location": c.get("scene_location"),
                "summary": c.get("summary"),
                "events": c.get("events", []),
                "key_objects": c.get("key_objects", []),
                "activity_tags": c.get("activity_tags", []),
            }
        )

    return {
        "window_start_sec": round(window_start, 2),
        "window_end_sec": round(window_end, 2),
        "wall_clock_start": format_wall_clock(origin, window_start),
        "wall_clock_end": format_wall_clock(origin, window_end),
        "chunk_indices": chunk_indices,
        "activity_tags": sorted(tags),
        "known_actors": sorted(actors_seen.keys()),
        "actor_details": list(actors_seen.values()),
        "unknown_face_sightings": unknown_sightings,
        "action_chunks": compact_chunks,
    }


def _can_compact_guardrail(
    *,
    prev_story: Dict[str, Any],
    bundle: Dict[str, Any],
    max_compacted_minutes: int,
    never_compact_tags: Set[str],
) -> tuple[bool, str]:
    merged_duration_min = (bundle["window_end_sec"] - prev_story["start_offset_sec"]) / 60.0
    if merged_duration_min > max_compacted_minutes + 1e-6:
        return False, f"Exceeds max_compacted_minutes ({max_compacted_minutes}m)"

    prev_tags = {str(t).lower() for t in (prev_story.get("activity_tags") or [])}
    curr_tags = {str(t).lower() for t in (bundle.get("activity_tags") or [])}
    blocked = (prev_tags | curr_tags) & never_compact_tags
    if blocked:
        return False, f"Contains protected tag(s): {sorted(blocked)}"

    prev_actors = set(prev_story.get("actors") or [])
    curr_actors = set(bundle.get("known_actors") or [])
    if prev_actors != curr_actors:
        return False, "Confirmed actor set changed between windows"

    return True, "Eligible for compaction"


def run_consolidator(
    *,
    run_dir: Path,
    run_id: str,
    cfg: AppConfig,
    client: Optional[OpenRouterClient] = None,
) -> Path:
    """Merge actions.json and faces.json into 5-minute compacted stories.json and stories.md."""
    ccfg = cfg.consolidation
    actions_path = run_dir / "actions.json"
    faces_path = run_dir / "faces.json"
    stories_json_path = run_dir / "stories.json"
    stories_md_path = run_dir / "stories.md"

    if not actions_path.exists():
        raise FileNotFoundError(
            f"Missing {actions_path}. Run 'describe' before 'consolidate'."
        )

    actions_data = json.loads(actions_path.read_text(encoding="utf-8"))
    chunks = actions_data.get("chunks") or []
    duration_sec = float(actions_data.get("video_duration_sec") or 0.0)
    if duration_sec <= 0 and chunks:
        duration_sec = max(float(c.get("end_offset_sec", 0)) for c in chunks)

    origin_str = actions_data.get("wall_clock_origin")
    origin = datetime.fromisoformat(origin_str) if origin_str else None

    face_samples: List[Dict[str, Any]] = []
    if faces_path.exists():
        faces_data = json.loads(faces_path.read_text(encoding="utf-8"))
        face_samples = faces_data.get("samples") or []
    else:
        print(f"[consolidate] Note: {faces_path} not found; consolidating actions without face logs.")

    window_sec = float(ccfg.window_minutes * 60)
    num_windows = max(1, math.ceil(duration_sec / window_sec))
    never_compact_tags = {t.strip().lower() for t in ccfg.never_compact_tags}

    system_prompt = load_prompt(cfg.prompts.consolidate_system)
    client = client or OpenRouterClient(cfg.openrouter)
    stories: List[Dict[str, Any]] = []

    print(
        f"[consolidate] Processing {num_windows} window(s) of {ccfg.window_minutes} min "
        f"using {ccfg.model}..."
    )

    for w_idx in range(num_windows):
        w_start = w_idx * window_sec
        w_end = min(duration_sec, (w_idx + 1) * window_sec)
        bundle = _collect_window_bundle(
            window_start=w_start,
            window_end=w_end,
            origin=origin,
            chunks=chunks,
            face_samples=face_samples,
        )
        if not bundle["action_chunks"] and not bundle["known_actors"]:
            continue

        prev_story = stories[-1] if stories else None
        guardrail_ok = False
        guardrail_reason = "No previous story"
        if prev_story is not None:
            guardrail_ok, guardrail_reason = _can_compact_guardrail(
                prev_story=prev_story,
                bundle=bundle,
                max_compacted_minutes=ccfg.max_compacted_minutes,
                never_compact_tags=never_compact_tags,
            )

        user_payload: Dict[str, Any] = {
            "current_window": bundle,
            "previous_story": prev_story if guardrail_ok else None,
            "compaction_allowed_by_policy": guardrail_ok,
        }
        if not guardrail_ok and prev_story is not None:
            user_payload["compaction_policy_note"] = (
                f"Do NOT compact with previous story ({guardrail_reason}). "
                "Set should_compact_with_previous to false."
            )

        print(
            f"[consolidate] Window {w_idx + 1}/{num_windows} "
            f"({bundle['wall_clock_start']} - {bundle['wall_clock_end']})..."
        )
        parsed = client.chat_json(
            model=ccfg.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, indent=2)},
            ],
            temperature=ccfg.temperature,
        )

        llm_wants_compact = bool(parsed.get("should_compact_with_previous", False))
        do_compact = bool(prev_story is not None and guardrail_ok and llm_wants_compact)

        merged_actors = sorted(
            set(bundle["known_actors"])
            | {str(a).strip() for a in (parsed.get("actors") or []) if str(a).strip()}
        )
        merged_tags = sorted(
            set(bundle["activity_tags"])
            | {str(t).strip().lower() for t in (parsed.get("activity_tags") or []) if str(t).strip()}
        )
        key_events = [str(e).strip() for e in (parsed.get("key_events") or []) if str(e).strip()]
        narrative = str(parsed.get("narrative", "")).strip()
        location = str(parsed.get("location") or "unknown").strip()

        if do_compact and prev_story is not None:
            prev_story["end_offset_sec"] = bundle["window_end_sec"]
            prev_story["wall_clock_end"] = bundle["wall_clock_end"]
            prev_story["compacted_windows"] = int(prev_story.get("compacted_windows", 1)) + 1
            prev_story["location"] = location or prev_story.get("location", "unknown")
            prev_story["actors"] = sorted(set(prev_story.get("actors", [])) | set(merged_actors))
            prev_story["activity_tags"] = sorted(
                set(prev_story.get("activity_tags", [])) | set(merged_tags)
            )
            prev_story["key_events"] = key_events or prev_story.get("key_events", [])
            prev_story["narrative"] = narrative or prev_story.get("narrative", "")
            prev_story["source_chunk_indices"] = sorted(
                set(prev_story.get("source_chunk_indices", [])) | set(bundle["chunk_indices"])
            )
            print(f"[consolidate]   -> Compacted into {prev_story['story_id']}.")
        else:
            story_id = f"S{len(stories) + 1:03d}"
            stories.append(
                {
                    "story_id": story_id,
                    "start_offset_sec": bundle["window_start_sec"],
                    "end_offset_sec": bundle["window_end_sec"],
                    "wall_clock_start": bundle["wall_clock_start"],
                    "wall_clock_end": bundle["wall_clock_end"],
                    "compacted_windows": 1,
                    "location": location,
                    "actors": merged_actors,
                    "activity_tags": merged_tags,
                    "key_events": key_events,
                    "narrative": narrative,
                    "source_chunk_indices": bundle["chunk_indices"],
                }
            )
            print(f"[consolidate]   -> Created story block {story_id}.")

    output_payload = {
        "run_id": run_id,
        "video_path": actions_data.get("video_path", ""),
        "wall_clock_origin": origin_str,
        "window_minutes": ccfg.window_minutes,
        "model": ccfg.model,
        "stories": stories,
    }
    stories_json_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    export_stories_markdown(output_payload, stories_md_path)
    print(f"[consolidate] Saved {stories_json_path} and {stories_md_path}")
    return stories_json_path
