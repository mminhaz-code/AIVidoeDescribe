from __future__ import annotations

from pathlib import Path


def load_prompt(prompt_path: str | Path) -> str:
    """Load a prompt template from disk so prompts can be edited without changing code."""
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()
