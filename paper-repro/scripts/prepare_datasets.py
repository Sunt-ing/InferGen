#!/usr/bin/env python3
"""Download and prepare ShareGPT, HumanEval, and GovReport prompt files for InferGen paper reproduction.

Produces three JSON files under --out-dir (default: paper-repro/datasets):
  - sharegpt.json  : {"prompts": [512 first-turn user prompts], "sessions_3turn": [64 3-turn sessions (6 strings each)]}
  - humaneval.json : [164 HumanEval coding prompts]
  - govreport.json : [128 long-document GovReport prompts]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def prepare_humaneval(out_dir: Path) -> None:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    prompts = [row["prompt"] for row in ds]
    (out_dir / "humaneval.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote humaneval.json ({len(prompts)} prompts)")


def prepare_govreport(out_dir: Path, limit: int = 128) -> None:
    from datasets import load_dataset

    ds = load_dataset("ccdv/govreport-summarization", split="test")
    prompts = []
    for row in ds:
        text = row.get("report") or row.get("document") or ""
        if len(text) >= 1000:
            prompts.append(text)
            if len(prompts) >= limit:
                break
    (out_dir / "govreport.json").write_text(json.dumps(prompts, ensure_ascii=False) + "\n")
    print(f"Wrote govreport.json ({len(prompts)} documents)")


def prepare_sharegpt(out_dir: Path, num_prompts: int = 512, num_sessions: int = 64) -> None:
    from datasets import load_dataset

    ds = load_dataset(
        "anon8231489123/ShareGPT_Vicuna_unfiltered",
        data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
        split="train",
    )
    prompts: list[str] = []
    sessions_3turn: list[list[str]] = []
    for row in ds:
        conv = row.get("conversations") or []
        if not conv:
            continue
        first_val = (conv[0].get("value") or "").strip()
        if len(prompts) < num_prompts and len(first_val) >= 16:
            prompts.append(first_val)
        if len(sessions_3turn) < num_sessions and len(conv) >= 6:
            turns = [(c.get("value") or "").strip() for c in conv[:6]]
            if all(len(t) >= 8 for t in turns):
                sessions_3turn.append(turns)
        if len(prompts) >= num_prompts and len(sessions_3turn) >= num_sessions:
            break
    payload = {"prompts": prompts, "sessions_3turn": sessions_3turn}
    (out_dir / "sharegpt.json").write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"Wrote sharegpt.json ({len(prompts)} prompts, {len(sessions_3turn)} 3-turn sessions)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets",
        help="Directory where sharegpt.json, humaneval.json, and govreport.json will be written.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prepare_humaneval(args.out_dir)
    prepare_govreport(args.out_dir)
    prepare_sharegpt(args.out_dir)


if __name__ == "__main__":
    main()
