from __future__ import annotations

import base64
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from src.config import AppConfig
from src.faces.registry import FaceRegistry
from src.openrouter_client import OpenRouterClient
from src.utils.prompts import load_prompt
from src.utils.time_utils import (
    format_wall_clock,
    probe_video_duration,
    resolve_wall_clock_origin,
)


def _encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _extract_sparse_frames(
    video_path: Path,
    frames_dir: Path,
    interval_sec: int,
    origin: Optional[datetime],
) -> List[Dict[str, Any]]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    duration_sec = probe_video_duration(video_path)
    total_samples = max(1, math.floor(duration_sec / interval_sec) + 1)
    samples: List[Dict[str, Any]] = []

    for idx in range(total_samples):
        offset_sec = min(float(idx * interval_sec), max(0.0, duration_sec - 0.1))
        frame_path = frames_dir / f"frame_{int(round(offset_sec)):06d}.jpg"

        if not frame_path.exists() or frame_path.stat().st_size == 0:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{offset_sec:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(frame_path),
            ]
            subprocess.run(cmd, check=True)

        if frame_path.exists() and frame_path.stat().st_size > 0:
            samples.append(
                {
                    "sample_index": idx,
                    "offset_sec": round(offset_sec, 2),
                    "wall_clock": format_wall_clock(origin, offset_sec),
                    "frame_path": frame_path,
                }
            )
    return samples


def _vlm_identify_faces(
    *,
    client: OpenRouterClient,
    registry: FaceRegistry,
    frame_path: Path,
    cfg: AppConfig,
) -> List[Dict[str, Any]]:
    vcfg = cfg.face_recognition.vlm_fallback
    refs = registry.get_reference_photos_for_vlm(max_people=vcfg.max_reference_people)
    if not refs:
        return []

    prompt_text = load_prompt(cfg.prompts.face_vlm_fallback)
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for person, photo_path in refs:
        content.append({"type": "text", "text": f"Reference person: {person.name}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_b64(photo_path)}"},
            }
        )

    content.append({"type": "text", "text": "Target video frame to analyze:"})
    content.append(
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_b64(frame_path)}"},
        }
    )

    parsed = client.chat_json(
        model=vcfg.model,
        messages=[{"role": "user", "content": content}],
        temperature=vcfg.temperature,
    )
    valid_names = set(registry.people.keys())
    detections: List[Dict[str, Any]] = []
    for match in parsed.get("matches") or []:
        if not isinstance(match, dict):
            continue
        name = str(match.get("name", "")).strip()
        if name not in valid_names:
            continue
        person = registry.people[name]
        detections.append(
            {
                "name": person.name,
                "relationship": person.relationship,
                "confidence": round(float(match.get("confidence") or 0.5), 3),
                "match_source": "vlm_fallback",
                "reason": str(match.get("reason", "")).strip(),
                "bbox": [],
            }
        )
    return detections


def run_face_finder(
    *,
    video_path: Path,
    run_dir: Path,
    run_id: str,
    cfg: AppConfig,
    client: Optional[OpenRouterClient] = None,
    known_faces_dir: Optional[Path] = None,
    start_time: Optional[str] = None,
    disable_vlm_fallback: bool = False,
) -> Path:
    """Sample sparse frames, run local CPU InsightFace, and optionally fall back to VLM."""
    fcfg = cfg.face_recognition
    icfg = fcfg.insightface
    vcfg = fcfg.vlm_fallback
    use_vlm = vcfg.enabled and not disable_vlm_fallback
    resolved_faces_dir = known_faces_dir if known_faces_dir is not None else Path(fcfg.known_faces_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = run_dir / "frames"
    faces_json_path = run_dir / "faces.json"

    origin = resolve_wall_clock_origin(video_path, start_time)
    print(f"[faces] Extracting frames every {fcfg.sample_interval_sec}s from '{video_path}'...")
    samples = _extract_sparse_frames(video_path, frames_dir, fcfg.sample_interval_sec, origin)
    print(f"[faces] Extracted {len(samples)} frame(s).")

    print(f"[faces] Initializing InsightFace ({icfg.model_pack}, providers={icfg.providers})...")
    analyzer = FaceRegistry.build_analyzer(icfg)
    registry = FaceRegistry(resolved_faces_dir, analyzer)

    or_client: Optional[OpenRouterClient] = client
    vlm_calls_used = 0
    output_samples: List[Dict[str, Any]] = []

    def _save_faces() -> None:
        payload = {
            "run_id": run_id,
            "video_path": str(video_path),
            "sample_interval_sec": fcfg.sample_interval_sec,
            "insightface_model_pack": icfg.model_pack,
            "vlm_fallback_enabled": use_vlm,
            "vlm_fallback_calls_used": vlm_calls_used,
            "samples": output_samples,
        }
        faces_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for sample in samples:
        frame_path: Path = sample["frame_path"]
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        detected_faces = analyzer.get(img)
        detections: List[Dict[str, Any]] = []
        ambiguous_indices: List[int] = []

        for face in detected_faces:
            bbox = [int(round(x)) for x in face.bbox.tolist()]
            best_person, sim = registry.match_embedding(face.normed_embedding)

            if best_person is not None and sim >= icfg.high_confidence_threshold:
                detections.append(
                    {
                        "name": best_person.name,
                        "relationship": best_person.relationship,
                        "confidence": round(sim, 3),
                        "match_source": "insightface",
                        "bbox": bbox,
                    }
                )
            elif best_person is not None and sim >= icfg.low_confidence_threshold:
                ambiguous_indices.append(len(detections))
                detections.append(
                    {
                        "name": "Unknown",
                        "relationship": "",
                        "confidence": round(sim, 3),
                        "match_source": "insightface_ambiguous",
                        "candidate_name": best_person.name,
                        "bbox": bbox,
                    }
                )
            else:
                detections.append(
                    {
                        "name": "Unknown",
                        "relationship": "",
                        "confidence": round(max(0.0, sim), 3),
                        "match_source": "insightface",
                        "bbox": bbox,
                    }
                )

        if ambiguous_indices and use_vlm and vlm_calls_used < vcfg.max_fallback_calls_per_run:
            print(
                f"[faces] Ambiguous face at {sample['wall_clock']}; "
                f"calling VLM fallback ({vlm_calls_used + 1}/{vcfg.max_fallback_calls_per_run})..."
            )
            try:
                if or_client is None:
                    or_client = OpenRouterClient(cfg.openrouter)
                vlm_matches = _vlm_identify_faces(
                    client=or_client,
                    registry=registry,
                    frame_path=frame_path,
                    cfg=cfg,
                )
                vlm_calls_used += 1
                if vlm_matches:
                    confirmed_names = {d["name"] for d in detections if d["name"] != "Unknown"}
                    # Keep confirmed InsightFace detections, replace ambiguous ones with VLM matches
                    kept = [d for i, d in enumerate(detections) if i not in ambiguous_indices]
                    for m in vlm_matches:
                        if m["name"] not in confirmed_names:
                            kept.append(m)
                            confirmed_names.add(m["name"])
                    detections = kept
            except Exception as exc:
                print(f"[faces] VLM fallback error at {sample['wall_clock']}: {exc}")

        output_samples.append(
            {
                "sample_index": sample["sample_index"],
                "offset_sec": sample["offset_sec"],
                "wall_clock": sample["wall_clock"],
                "frame_path": str(frame_path),
                "detections": detections,
            }
        )
        _save_faces()

    _save_faces()
    print(f"[faces] Saved {faces_json_path} (VLM fallback calls used: {vlm_calls_used}).")
    return faces_json_path
