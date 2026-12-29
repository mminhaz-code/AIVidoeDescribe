from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def probe_video_creation_time(video_path: Path) -> Optional[datetime]:
    """Attempt to read creation_time metadata from the video container."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format_tags=creation_time",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        raw_ts = data.get("format", {}).get("tags", {}).get("creation_time")
        if not raw_ts:
            return None
        return datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def resolve_wall_clock_origin(
    video_path: Path, explicit_start_time: Optional[str] = None
) -> Optional[datetime]:
    """Resolve the real-world start timestamp for a video, or None for relative time."""
    if explicit_start_time:
        return datetime.fromisoformat(explicit_start_time.replace("Z", "+00:00")).replace(
            tzinfo=None
        )
    return probe_video_creation_time(video_path)


def format_offset(offset_sec: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = max(0, int(round(offset_sec)))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_wall_clock(origin: Optional[datetime], offset_sec: float) -> str:
    """Return ISO wall-clock timestamp if origin is known, otherwise HH:MM:SS offset."""
    if origin is None:
        return format_offset(offset_sec)
    ts = origin + timedelta(seconds=float(offset_sec))
    return ts.isoformat(timespec="seconds")


def format_short_time(wall_clock_str: str) -> str:
    """Format an ISO timestamp or HH:MM:SS string cleanly as HH:MM or HH:MM:SS."""
    if "T" in wall_clock_str:
        return wall_clock_str.split("T", 1)[1][:8]
    return wall_clock_str


def parse_relative_timestamp_sec(ts_str: str, max_sec: float) -> float:
    """Parse 'MM:SS' or 'HH:MM:SS' or plain seconds into a bounded float offset."""
    if isinstance(ts_str, (int, float)):
        return max(0.0, min(float(ts_str), max_sec))
    cleaned = str(ts_str).strip()
    if re.fullmatch(r"\d+(\.\d+)?", cleaned):
        return max(0.0, min(float(cleaned), max_sec))

    parts = cleaned.split(":")
    try:
        nums = [float(p) for p in parts]
        if len(nums) == 2:
            sec = nums[0] * 60 + nums[1]
        elif len(nums) == 3:
            sec = nums[0] * 3600 + nums[1] * 60 + nums[2]
        else:
            sec = 0.0
    except ValueError:
        sec = 0.0
    return max(0.0, min(sec, max_sec))
