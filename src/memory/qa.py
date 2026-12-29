from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import AppConfig
from src.openrouter_client import OpenRouterClient
from src.utils.prompts import load_prompt


def run_qa(
    *,
    run_dir: Path,
    question: str,
    cfg: AppConfig,
    client: Optional[OpenRouterClient] = None,
) -> str:
    """Answer a natural-language question grounded strictly in runs/<run_id>/stories.md."""
    stories_md_path = run_dir / "stories.md"
    if not stories_md_path.exists():
        raise FileNotFoundError(
            f"Missing {stories_md_path}. Run 'consolidate' (or 'run') before 'qa'."
        )

    system_prompt = load_prompt(cfg.prompts.qa_system)
    stories_text = stories_md_path.read_text(encoding="utf-8")
    client = client or OpenRouterClient(cfg.openrouter)
    answer = client.chat_completion(
        model=cfg.qa.model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Activity Log:\n\n{stories_text}\n\nQuestion: {question}",
            },
        ],
        temperature=cfg.qa.temperature,
    )
    return answer
