from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from src.config import InsightFaceConfig

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class KnownPerson:
    name: str
    relationship: str
    notes: str
    photo_paths: List[Path]
    embeddings: np.ndarray  # shape: (N, 512), L2-normalized


class FaceRegistry:
    """Loads known face photos, computes/caches InsightFace ArcFace embeddings, and matches queries."""

    def __init__(self, known_faces_dir: Path, analyzer: FaceAnalysis) -> None:
        self.known_faces_dir = known_faces_dir
        self.analyzer = analyzer
        self.people: Dict[str, KnownPerson] = {}
        self._load_or_build()

    @staticmethod
    def build_analyzer(cfg: InsightFaceConfig) -> FaceAnalysis:
        app = FaceAnalysis(name=cfg.model_pack, providers=cfg.providers)
        det_w, det_h = (cfg.det_size[0], cfg.det_size[1]) if len(cfg.det_size) >= 2 else (640, 640)
        # ctx_id=-1 forces CPU execution cleanly on CPU-only environments
        app.prepare(ctx_id=-1, det_size=(det_w, det_h))
        return app

    def _load_people_metadata(self) -> Dict[str, Dict[str, str]]:
        meta_path = self.known_faces_dir / "people.json"
        if not meta_path.exists():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception as exc:
            print(f"[faces] Warning: failed to parse {meta_path}: {exc}")
            return {}

    def _discover_person_photos(self) -> Dict[str, List[Path]]:
        found: Dict[str, List[Path]] = {}
        if not self.known_faces_dir.exists():
            return found

        for child in sorted(self.known_faces_dir.iterdir()):
            if not child.is_dir():
                continue
            photos = sorted(
                p for p in child.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if photos:
                found[child.name] = photos
        return found

    def _compute_signature(self, person_photos: Dict[str, List[Path]]) -> str:
        hasher = hashlib.sha256()
        for name in sorted(person_photos.keys()):
            hasher.update(name.encode("utf-8"))
            for p in person_photos[name]:
                stat = p.stat()
                hasher.update(f"{p.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8"))
        return hasher.hexdigest()

    def _load_or_build(self) -> None:
        person_photos = self._discover_person_photos()
        metadata = self._load_people_metadata()
        if not person_photos:
            print(
                f"[faces] Warning: no known face subfolders found under {self.known_faces_dir}. "
                "Detected faces will be recorded as 'Unknown'."
            )
            return

        cache_path = self.known_faces_dir / "embeddings_cache.npz"
        sig = self._compute_signature(person_photos)

        if cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                cached_sig = str(cached["signature"].item())
                if cached_sig == sig:
                    for name, photos in person_photos.items():
                        key = f"emb_{name}"
                        if key in cached:
                            embs = cached[key]
                            if embs.ndim == 2 and embs.shape[0] > 0:
                                info = metadata.get(name, {})
                                self.people[name] = KnownPerson(
                                    name=name,
                                    relationship=str(info.get("relationship", "")),
                                    notes=str(info.get("notes", "")),
                                    photo_paths=photos,
                                    embeddings=embs.astype(np.float32),
                                )
                    print(f"[faces] Loaded cached embeddings for {len(self.people)} known person(s).")
                    return
            except Exception as exc:
                print(f"[faces] Cache invalid ({exc}); rebuilding embeddings...")

        save_dict: Dict[str, Any] = {"signature": np.array(sig)}
        for name, photos in person_photos.items():
            embs_list: List[np.ndarray] = []
            valid_photos: List[Path] = []
            for photo in photos:
                img = cv2.imread(str(photo))
                if img is None:
                    print(f"[faces] Warning: could not read image {photo}")
                    continue
                faces = self.analyzer.get(img)
                if not faces:
                    print(f"[faces] Warning: no face detected in reference photo {photo}")
                    continue
                # Pick largest face in the reference photo
                best_face = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                emb = best_face.normed_embedding.astype(np.float32)
                embs_list.append(emb)
                valid_photos.append(photo)

            if embs_list:
                arr = np.vstack(embs_list)
                info = metadata.get(name, {})
                self.people[name] = KnownPerson(
                    name=name,
                    relationship=str(info.get("relationship", "")),
                    notes=str(info.get("notes", "")),
                    photo_paths=valid_photos,
                    embeddings=arr,
                )
                save_dict[f"emb_{name}"] = arr

        if self.people:
            np.savez(cache_path, **save_dict)
            print(f"[faces] Built and cached embeddings for {len(self.people)} known person(s).")

    def match_embedding(self, normed_embedding: np.ndarray) -> Tuple[Optional[KnownPerson], float]:
        """Return the best matching KnownPerson and highest cosine similarity."""
        if not self.people:
            return None, 0.0

        best_person: Optional[KnownPerson] = None
        best_sim: float = -1.0
        for person in self.people.values():
            sims = person.embeddings @ normed_embedding
            max_sim = float(np.max(sims))
            if max_sim > best_sim:
                best_sim = max_sim
                best_person = person
        return best_person, best_sim

    def get_reference_photos_for_vlm(self, max_people: int = 10) -> List[Tuple[KnownPerson, Path]]:
        """Return one representative photo per known person (up to max_people) for VLM fallback."""
        items: List[Tuple[KnownPerson, Path]] = []
        for name in sorted(self.people.keys())[:max_people]:
            person = self.people[name]
            if person.photo_paths:
                items.append((person, person.photo_paths[0]))
        return items
