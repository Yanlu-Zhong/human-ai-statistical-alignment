#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hai_mwe_alignment.llm_collection import build_prompt, load_prompt, parse_json_ratings


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect or dry-run LLM ratings from prompt templates.")
    parser.add_argument("--phrases", default="data/processed/stimuli.csv")
    parser.add_argument("--dimension", required=True, choices=["frequency", "dispersion", "forward", "backward"])
    parser.add_argument("--prompt-dir", default="prompts")
    parser.add_argument("--model-provider", choices=["openai", "huggingface"], default="openai")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--n-phrases", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default="results/llm_collection")
    args = parser.parse_args()

    phrases = pd.read_csv(args.phrases)["phrase"].dropna().astype(str).head(args.n_phrases).tolist()
    base_prompt = load_prompt(args.prompt_dir, args.dimension)
    prompt = build_prompt(base_prompt, phrases)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.dimension}_prompt_preview.txt").write_text(prompt, encoding="utf-8")

    if args.dry_run:
        print(prompt)
        print("Dry run complete; no API call was made.")
        return

    if args.model_provider == "openai":
        from hai_mwe_alignment.llm_collection import collect_openai_chat
        raw = collect_openai_chat(prompt, model=args.model)
    else:
        from hai_mwe_alignment.llm_collection import collect_huggingface_text
        raw = collect_huggingface_text(prompt, model=args.model)

    (out / f"{args.dimension}_raw_response.txt").write_text(raw, encoding="utf-8")
    ratings = parse_json_ratings(raw)
    pd.DataFrame([{"phrase": k, args.dimension: v} for k, v in ratings.items()]).to_csv(out / f"{args.dimension}_parsed_ratings.csv", index=False)
    print(f"Wrote response and parsed ratings to {out}")


if __name__ == "__main__":
    main()
