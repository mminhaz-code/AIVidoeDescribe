from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import APIStatusError, BadRequestError, OpenAI

from src.config import OpenRouterConfig


def clear_llm_cache(cache_dir: Path) -> int:
    """Force-clear all cached LLM/VLM response files in cache_dir. Returns count removed."""
    if not cache_dir.exists():
        return 0
    removed = 0
    for item in cache_dir.iterdir():
        try:
            if item.is_file():
                item.unlink()
                removed += 1
            elif item.is_dir():
                shutil.rmtree(item)
                removed += 1
        except Exception as exc:
            print(f"[OpenRouter] Warning: failed to remove cache entry {item}: {exc}")
    return removed


def _format_api_error(exc: Exception) -> str:
    """Extract status code and OpenRouter error.metadata details when available."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body
        msg = err.get("message", str(exc))
        meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
        parts = [f"HTTP {status}" if status else "API Error", str(msg)]
        if meta.get("provider_name"):
            parts.append(f"provider={meta['provider_name']}")
        if meta.get("raw"):
            parts.append(f"raw={str(meta['raw'])[:300]}")
        return " | ".join(parts)
    return str(exc)


class OpenRouterClient:
    """Shared OpenAI-compatible OpenRouter client with disk caching, pacing, and JSON parsing."""

    def __init__(
        self,
        cfg: OpenRouterConfig,
        *,
        cache_dir: Optional[Path] = None,
        cache_enabled: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.cache_enabled = cfg.cache_enabled if cache_enabled is None else cache_enabled
        self.cache_dir: Optional[Path] = (
            cache_dir if cache_dir is not None else Path(cfg.cache_dir)
        )
        if self.cache_enabled and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client: Optional[OpenAI] = None
        self._last_request_ts: float = 0.0

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get(self.cfg.api_key_env, "").strip()
            if not api_key:
                raise EnvironmentError(
                    f"Environment variable '{self.cfg.api_key_env}' is not set. "
                    "Add it to your .env file or pass it via docker compose."
                )
            self._client = OpenAI(
                base_url=self.cfg.base_url,
                api_key=api_key,
            )
        return self._client

    def _cache_key(
        self,
        *,
        mode: str,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
    ) -> str:
        canonical = json.dumps(
            {
                "mode": mode,
                "model": model,
                "temperature": round(float(temperature), 4),
                "messages": messages,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> tuple[bool, Any]:
        if not self.cache_enabled or self.cache_dir is None:
            return False, None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return False, None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "response" in payload:
                return True, payload["response"]
        except Exception:
            return False, None
        return False, None

    def _write_cache(
        self,
        *,
        key: str,
        mode: str,
        model: str,
        temperature: float,
        response: Any,
    ) -> None:
        if not self.cache_enabled or self.cache_dir is None:
            return
        path = self.cache_dir / f"{key}.json"
        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "mode": mode,
            "model": model,
            "temperature": temperature,
            "response": response,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _pace(self) -> None:
        if self._last_request_ts > 0 and self.cfg.request_delay_sec > 0:
            elapsed = time.monotonic() - self._last_request_ts
            remaining = self.cfg.request_delay_sec - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _call_api(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
    ) -> str:
        """Call OpenRouter with NO retries except at most 1 retry on HTTP 400 Bad Request."""
        client = self._get_client()
        max_bad_request_retries = max(0, int(self.cfg.bad_request_retries))

        for attempt in range(max_bad_request_retries + 1):
            self._pace()
            try:
                self._last_request_ts = time.monotonic()
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                return (content or "").strip()
            except BadRequestError as exc:
                detail = _format_api_error(exc)
                if attempt < max_bad_request_retries:
                    print(f"[OpenRouter] Bad request ({detail}); retrying once...")
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"OpenRouter bad request failed: {detail}") from exc
            except APIStatusError as exc:
                detail = _format_api_error(exc)
                if exc.status_code == 400 and attempt < max_bad_request_retries:
                    print(f"[OpenRouter] Bad request ({detail}); retrying once...")
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"OpenRouter request failed (no retry): {detail}") from exc
            except Exception as exc:
                raise RuntimeError(f"OpenRouter request failed (no retry): {exc}") from exc

        raise RuntimeError("OpenRouter request failed.")

    def chat_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
    ) -> str:
        key = self._cache_key(mode="text", model=model, messages=messages, temperature=temperature)
        hit, cached = self._read_cache(key)
        if hit and isinstance(cached, str):
            print(f"[OpenRouter] Cache HIT ({key[:10]}) -> {model} (0 tokens used)")
            return cached

        text = self._call_api(model=model, messages=messages, temperature=temperature)
        self._write_cache(key=key, mode="text", model=model, temperature=temperature, response=text)
        return text

    def chat_json(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Call API and parse strict JSON, caching the parsed JSON object by exact request hash."""
        key = self._cache_key(mode="json", model=model, messages=messages, temperature=temperature)
        hit, cached = self._read_cache(key)
        if hit and isinstance(cached, dict):
            print(f"[OpenRouter] Cache HIT ({key[:10]}) -> {model} (0 tokens used)")
            return cached

        raw = self._call_api(model=model, messages=messages, temperature=temperature)
        parsed = extract_json_object(raw)
        self._write_cache(
            key=key, mode="json", model=model, temperature=temperature, response=parsed
        )
        return parsed


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract and parse the first JSON object from an LLM response."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse JSON object: {exc}\nRaw: {text[:400]}") from exc

    raise ValueError(f"No JSON object found in model output.\nRaw: {text[:400]}")
