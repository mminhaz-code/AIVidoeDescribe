from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.config import VideoDescribeConfig
from src.utils.time_utils import format_short_time, format_wall_clock, probe_video_duration


@dataclass
class VideoChunk:
    chunk_index: int
    start_offset_sec: float
    end_offset_sec: float
    wall_clock_start: str
    wall_clock_end: str
    path: Optional[Path] = None
    # List of (offset_sec, wall_clock_str, frame_path)
    frames: List[Tuple[float, str, Path]] = field(default_factory=list)
    grid_path: Optional[Path] = None
    is_static: bool = False
    static_diff_score: Optional[float] = None
    raw_frame_count: int = 0
    kept_frame_count: int = 0


def _to_thumb_gray(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def _frame_diff_score(thumb_a: np.ndarray, thumb_b: np.ndarray) -> float:
    return float(np.mean(np.abs(thumb_a.astype(np.float32) - thumb_b.astype(np.float32))))


def _frame_blur_variance(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _build_contact_sheet(
    *,
    frames: List[Tuple[float, str, Path]],
    chunk_start_sec: float,
    out_path: Path,
    cols: int,
    rows: int,
    tile_width: int,
    jpeg_quality: int,
) -> Path:
    """Stitch up to cols*rows frames into a single ViT-friendly RGB JPEG with timestamp labels."""
    max_tiles = max(1, cols * rows)
    selected = frames[:max_tiles]
    if not selected:
        raise ValueError("Cannot build contact sheet with zero frames.")

    # Compute aspect-matched tile height rounded to a multiple of 16 for ViT friendliness
    with Image.open(selected[0][2]) as first_im:
        w0, h0 = first_im.size
    raw_h = max(64, int(round(tile_width * (h0 / max(1, w0)))))
    tile_height = max(64, int(round(raw_h / 16.0) * 16))

    actual_cols = min(cols, len(selected))
    actual_rows = math.ceil(len(selected) / actual_cols)
    sheet_w = actual_cols * tile_width
    sheet_h = actual_rows * tile_height

    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    for idx, (offset_sec, wall_clock, frame_path) in enumerate(selected):
        r = idx // actual_cols
        c = idx % actual_cols
        x0 = c * tile_width
        y0 = r * tile_height

        with Image.open(frame_path) as im:
            rgb = im.convert("RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x0, y0))

        rel_sec = max(0.0, offset_sec - chunk_start_sec)
        mins, secs = divmod(int(round(rel_sec)), 60)
        label = f"+{mins:02d}:{secs:02d} ({format_short_time(wall_clock)})"
        # Draw compact dark label bar at top-left of tile
        bar_h = 18
        draw.rectangle([x0, y0, x0 + tile_width, y0 + bar_h], fill=(0, 0, 0))
        draw.text((x0 + 4, y0 + 3), label, fill=(255, 255, 255))

    canvas.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return out_path


def _filter_chunk_frames(
    *,
    raw_frames: List[Tuple[float, str, Path]],
    cfg: VideoDescribeConfig,
    prev_chunk_last_thumb: Optional[np.ndarray],
) -> tuple[List[Tuple[float, str, Path]], bool, Optional[float], Optional[np.ndarray]]:
    """Apply blur filtering, intra-chunk deduplication, and cross-chunk static-scene detection."""
    if not raw_frames:
        return [], False, None, prev_chunk_last_thumb

    loaded: List[Tuple[float, str, Path, np.ndarray, float]] = []
    for offset_sec, wc, fpath in raw_frames:
        img = cv2.imread(str(fpath))
        if img is None:
            continue
        loaded.append((offset_sec, wc, fpath, _to_thumb_gray(img), _frame_blur_variance(img)))

    if not loaded:
        return [], False, None, prev_chunk_last_thumb

    # 1. Cross-chunk static scene check (compare all frames in this chunk to prev chunk's last frame)
    max_diff_from_prev: Optional[float] = None
    if cfg.skip_static_chunks and cfg.static_scene_threshold > 0 and prev_chunk_last_thumb is not None:
        diffs = [_frame_diff_score(prev_chunk_last_thumb, item[3]) for item in loaded]
        max_diff_from_prev = round(max(diffs), 2)
        if max_diff_from_prev < cfg.static_scene_threshold:
            return (
                [(loaded[-1][0], loaded[-1][1], loaded[-1][2])],
                True,
                max_diff_from_prev,
                loaded[-1][3],
            )

    # 2. Blur filtering (always fall back to sharpest frame if all are blurry)
    if cfg.min_blur_variance > 0:
        sharp = [item for item in loaded if item[4] >= cfg.min_blur_variance]
        if not sharp:
            sharp = [max(loaded, key=lambda x: x[4])]
    else:
        sharp = loaded

    # 3. Intra-chunk duplicate frame deduplication
    kept: List[Tuple[float, str, Path, np.ndarray, float]] = [sharp[0]]
    if cfg.frame_diff_threshold > 0:
        for item in sharp[1:]:
            if _frame_diff_score(kept[-1][3], item[3]) >= cfg.frame_diff_threshold:
                kept.append(item)
    else:
        kept = sharp

    kept_refs = [(item[0], item[1], item[2]) for item in kept]
    last_thumb = kept[-1][3]
    return kept_refs, False, max_diff_from_prev, last_thumb


def chunk_video(
    video_path: Path,
    chunks_dir: Path,
    cfg: VideoDescribeConfig,
    wall_clock_origin: Optional[datetime] = None,
) -> tuple[float, List[VideoChunk]]:
    """Split input video into contact-sheet grids, sampled frames, or compressed MP4 chunks."""
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    chunks_dir.mkdir(parents=True, exist_ok=True)
    duration_sec = probe_video_duration(video_path)
    chunk_len = float(cfg.chunk_duration_sec)
    total_chunks = max(1, math.ceil(duration_sec / chunk_len))

    chunks: List[VideoChunk] = []
    mode = (cfg.input_mode or "grid").strip().lower()

    if mode in ("grid", "frames"):
        frame_step_sec = max(0.5, 1.0 / float(cfg.fps))
        extract_width = cfg.tile_width if mode == "grid" else cfg.max_width
        scale_vf = f"scale='min({extract_width},iw)':-2"
        prev_last_thumb: Optional[np.ndarray] = None

        for idx in range(total_chunks):
            start_sec = idx * chunk_len
            end_sec = min(duration_sec, (idx + 1) * chunk_len)
            raw_frames: List[Tuple[float, str, Path]] = []

            t = start_sec
            f_idx = 0
            while t < end_sec - 0.05 or f_idx == 0:
                sample_t = min(t, max(0.0, duration_sec - 0.1))
                frame_path = chunks_dir / f"chunk_{idx:04d}_f{f_idx:03d}.jpg"
                if not frame_path.exists() or frame_path.stat().st_size == 0:
                    cmd = [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{sample_t:.3f}",
                        "-i",
                        str(video_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        scale_vf,
                        "-q:v",
                        str(cfg.jpeg_qscale),
                        str(frame_path),
                    ]
                    subprocess.run(cmd, check=True)
                if frame_path.exists() and frame_path.stat().st_size > 0:
                    raw_frames.append(
                        (
                            round(sample_t, 2),
                            format_wall_clock(wall_clock_origin, sample_t),
                            frame_path,
                        )
                    )
                f_idx += 1
                t += frame_step_sec
                if t >= duration_sec:
                    break

            kept_frames, is_static, diff_score, prev_last_thumb = _filter_chunk_frames(
                raw_frames=raw_frames,
                cfg=cfg,
                prev_chunk_last_thumb=prev_last_thumb,
            )

            grid_path: Optional[Path] = None
            if mode == "grid" and not is_static and kept_frames:
                grid_path = chunks_dir / f"chunk_{idx:04d}_grid.jpg"
                _build_contact_sheet(
                    frames=kept_frames,
                    chunk_start_sec=start_sec,
                    out_path=grid_path,
                    cols=cfg.grid_cols,
                    rows=cfg.grid_rows,
                    tile_width=cfg.tile_width,
                    jpeg_quality=cfg.jpeg_quality,
                )

            chunks.append(
                VideoChunk(
                    chunk_index=idx,
                    start_offset_sec=round(start_sec, 2),
                    end_offset_sec=round(end_sec, 2),
                    wall_clock_start=format_wall_clock(wall_clock_origin, start_sec),
                    wall_clock_end=format_wall_clock(wall_clock_origin, end_sec),
                    frames=kept_frames,
                    grid_path=grid_path,
                    is_static=is_static,
                    static_diff_score=diff_score,
                    raw_frame_count=len(raw_frames),
                    kept_frame_count=len(kept_frames),
                )
            )
        return duration_sec, chunks

    # mode == "video": highly compressed MP4 chunks
    vf = f"fps={cfg.fps},scale='min({cfg.max_width},iw)':-2"
    for idx in range(total_chunks):
        start_sec = idx * chunk_len
        end_sec = min(duration_sec, (idx + 1) * chunk_len)
        seg_duration = max(0.5, end_sec - start_sec)
        out_path = chunks_dir / f"chunk_{idx:04d}.mp4"

        if not out_path.exists() or out_path.stat().st_size == 0:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{seg_duration:.3f}",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                str(cfg.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
            if cfg.strip_audio:
                cmd.append("-an")
            cmd.append(str(out_path))
            subprocess.run(cmd, check=True)

        chunks.append(
            VideoChunk(
                chunk_index=idx,
                start_offset_sec=round(start_sec, 2),
                end_offset_sec=round(end_sec, 2),
                wall_clock_start=format_wall_clock(wall_clock_origin, start_sec),
                wall_clock_end=format_wall_clock(wall_clock_origin, end_sec),
                path=out_path,
            )
        )

    return duration_sec, chunks
