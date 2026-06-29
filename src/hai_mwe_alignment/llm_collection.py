from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

PROMPT_BY_DIMENSION = {
    "frequency": "frequency_prompt.txt",
    "dispersion": "dispersion_prompt.txt",
    "forward": "forward_association_prompt.txt",
    "backward": "backward_association_prompt.txt",
}


def load_prompt(prompt_dir: str | Path, dimension: str) -> str:
    if dimension not in PROMPT_BY_DIMENSION:
        raise ValueError(f"Unknown dimension: {dimension}")
    return (Path(prompt_dir) / PROMPT_BY_DIMENSION[dimension]).read_text(encoding="utf-8")


def build_prompt(base_prompt: str, phrases: Iterable[str]) -> str:
    phrase_block = "\n".join(f"- {phrase}" for phrase in phrases)
    return f"{base_prompt}\n\nPhrases:\n{phrase_block}\n"


def parse_json_ratings(text: str) -> dict[str, float]:
    """Parse a JSON-object rating response with a forgiving fallback."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        obj = json.loads(match.group(0))
    return {str(k): float(v) for k, v in obj.items()}


def collect_openai_chat(prompt: str, model: str, temperature: float = 1.0, top_p: float = 1.0, max_tokens: int = 500) -> str:
    """Collect one OpenAI chat-completion response.

    Requires OPENAI_API_KEY in the environment and the openai package installed.
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        frequency_penalty=0.0,
    )
    return response.choices[0].message.content


def collect_huggingface_text(prompt: str, model: str, temperature: float = 1.0, top_p: float = 1.0, max_new_tokens: int = 500) -> str:
    """Collect one Hugging Face InferenceClient text-generation response."""
    from huggingface_hub import InferenceClient

    client = InferenceClient(model=model, token=os.environ.get("HUGGINGFACE_TOKEN"))
    return client.text_generation(
        prompt,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        repetition_penalty=1.0,
    )
