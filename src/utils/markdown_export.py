from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.utils.time_utils import format_short_time


def export_actions_markdown(actions_data: Dict[str, Any], output_path: Path) -> None:
    """Render actions.json into a human-readable actions.md log."""
    lines = [
        f"# Video Action Log — `{actions_data.get('run_id', 'unknown')}`",
        "",
        f"- **Video:** `{actions_data.get('video_path', '')}`",
        f"- **Duration:** {actions_data.get('video_duration_sec', 0):.1f}s",
        f"- **Chunk Duration:** {actions_data.get('chunk_duration_sec', 30)}s @ {actions_data.get('fps', 1)} fps",
        f"- **Model:** `{actions_data.get('model', '')}`",
        "",
    ]

    for chunk in actions_data.get("chunks", []):
        start_t = format_short_time(str(chunk.get("wall_clock_start", "")))
        end_t = format_short_time(str(chunk.get("wall_clock_end", "")))
        loc = chunk.get("scene_location") or "Unknown location"
        idx = chunk.get("chunk_index", 0)
        status = chunk.get("status", "ok")

        lines.append(f"## Chunk {idx:04d} | {start_t} – {end_t} | {loc}")
        if status != "ok":
            lines.append(f"- **Status:** `{status}` — {chunk.get('error', 'No details')}")
            lines.append("")
            continue

        lines.append(f"- **Summary:** {chunk.get('summary', '').strip()}")

        tags = chunk.get("activity_tags") or []
        if tags:
            lines.append(f"- **Tags:** {', '.join(tags)}")

        objects = chunk.get("key_objects") or []
        if objects:
            lines.append(f"- **Key Objects:** {', '.join(objects)}")

        people_cnt = chunk.get("people_visible_count", 0)
        lines.append(f"- **People Visible (est.):** {people_cnt}")

        events = chunk.get("events") or []
        if events:
            lines.append("- **Events:**")
            for ev in events:
                ev_t = format_short_time(str(ev.get("wall_clock", "")))
                lines.append(f"  - `{ev_t}` — {ev.get('description', '').strip()}")

        lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def export_stories_markdown(stories_data: Dict[str, Any], output_path: Path) -> None:
    """Render stories.json into a clean stories.md journal for Gemini or human Q&A."""
    origin = stories_data.get("wall_clock_origin") or stories_data.get("run_id", "")
    header_date = str(origin).split("T", 1)[0]

    lines = [
        f"# Activity & People Log — {header_date}",
        "",
        f"- **Run ID:** `{stories_data.get('run_id', '')}`",
        f"- **Window Size:** {stories_data.get('window_minutes', 5)} minutes",
        f"- **Consolidation Model:** `{stories_data.get('model', '')}`",
        "",
    ]

    stories = stories_data.get("stories", [])
    if not stories:
        lines.append("_No story blocks generated._")
    else:
        for story in stories:
            sid = story.get("story_id", "S000")
            start_t = format_short_time(str(story.get("wall_clock_start", "")))
            end_t = format_short_time(str(story.get("wall_clock_end", "")))
            loc = story.get("location") or "Unknown location"
            compacted = story.get("compacted_windows", 1)
            compact_note = f" *(compacted {compacted} windows)*" if compacted > 1 else ""

            lines.append(f"## [{sid}] {start_t} – {end_t} | {loc}{compact_note}")

            actors = story.get("actors") or []
            actors_str = ", ".join(actors) if actors else "None identified"
            lines.append(f"- **People Present:** {actors_str}")

            tags = story.get("activity_tags") or []
            if tags:
                lines.append(f"- **Tags:** {', '.join(tags)}")

            key_events = story.get("key_events") or []
            if key_events:
                lines.append("- **Key Events:**")
                for ev in key_events:
                    lines.append(f"  - {ev}")

            narrative = (story.get("narrative") or "").strip()
            lines.append(f"- **Summary:** {narrative}")
            lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
