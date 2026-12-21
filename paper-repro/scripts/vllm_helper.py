"""Shared helpers for InferGen paper reproduction benchmarks (arXiv:2612.18018)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

REPRO_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = Path(os.environ.get("INFERGEN_DATASETS_DIR", str(REPRO_ROOT / "datasets")))
LOCAL_RESULTS_DIR = REPRO_ROOT / "local-results"
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_HF_CACHE_MODELS_RE = re.compile(r"(?:^|[/\\])models--([^/\\]+)--([^/\\]+)(?:[/\\]|$)")


def public_ckpt_id(raw_ckpt: str | None) -> str | None:
    """Return a public HuggingFace repo ID for result metadata, never a local path."""
    if not raw_ckpt:
        return None
    text = raw_ckpt.strip()
    if not text:
        return None
    match = _HF_CACHE_MODELS_RE.search(text)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    if (
        text.startswith(("/", "./", "../", "~"))
        or "\\" in text
        or (len(text) >= 2 and text[1] == ":")
        or Path(text).exists()
    ):
        return None
    return text if _HF_REPO_ID_RE.match(text) else None


def summarize_error(err: BaseException | str, *, max_len: int = 200) -> str:
    """Keep a concise single-line failure reason without stack traces or raw logs."""
    if isinstance(err, BaseException):
        text = f"{type(err).__name__}: {err}"
    else:
        lines = [line.strip() for line in str(err).splitlines() if line.strip()]
        text = lines[-1] if lines else "UnknownError"
    text = " ".join(text.split())
    if "CUDA out of memory" in text:
        head = text.split("CUDA out of memory", 1)[0]
        return f"{head}CUDA out of memory"
    if "emitted forward semantic check failed:" in text:
        head = text.split("emitted forward semantic check failed:", 1)[0]
        return f"{head}emitted forward semantic check failed"
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def load_workload_prompts(
    workload: str,
    tokenizer,
    *,
    max_model_len: int = 16384,
) -> tuple[list[list[int]], int]:
    """Load pretokenized prompts matching paper Section 8.1:
    - sharegpt: 256 prompts, max_tokens=512
    - humaneval: 164 prompts, max_tokens=256
    - govreport: 64 prompts, max_tokens=256
    """
    if workload == "sharegpt":
        raw = json.loads((DATASETS_DIR / "sharegpt.json").read_text())["prompts"][:256]
        max_out = 512
    elif workload == "humaneval":
        raw = json.loads((DATASETS_DIR / "humaneval.json").read_text())[:164]
        max_out = 256
    elif workload == "govreport":
        raw = json.loads((DATASETS_DIR / "govreport.json").read_text())[:64]
        max_out = 256
    else:
        raise ValueError(f"Unknown workload: {workload}")

    max_prompt_len = max_model_len - max_out - 1
    token_ids_list: list[list[int]] = []
    for text in raw:
        ids = tokenizer.encode(text, add_special_tokens=True)
        if not ids:
            ids = [tokenizer.bos_token_id or tokenizer.eos_token_id or 1]
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        token_ids_list.append(ids)
    return token_ids_list, max_out


def load_govreport_fixed_len(
    tokenizer,
    *,
    prompt_len: int,
    num_prompts: int = 8,
) -> list[list[int]]:
    """Load GovReport prompts truncated/padded to exact `prompt_len` tokens."""
    raw = json.loads((DATASETS_DIR / "govreport.json").read_text())
    out: list[list[int]] = []
    for text in raw:
        ids = tokenizer.encode(text, add_special_tokens=True)
        if len(ids) >= prompt_len:
            out.append(ids[:prompt_len])
            if len(out) == num_prompts:
                break
    if len(out) < num_prompts:
        # Repeat/concatenate documents if needed to reach exact prompt_len
        concat = []
        for text in raw:
            concat.extend(tokenizer.encode(text, add_special_tokens=False))
        while len(out) < num_prompts:
            start = (len(out) * 997) % max(1, len(concat) - prompt_len)
            out.append(concat[start : start + prompt_len])
    return out


def write_vllm_sitecustomize(emit_dir: str | Path, architecture: str, module_name: str = "infergen_vllm_model") -> Path:
    """Write a sitecustomize.py in emit_dir so vLLM V1 spawned EngineCore/TP
    subprocesses automatically register the emitted InferGen architecture."""
    emit_dir = Path(emit_dir)
    sc = emit_dir / "sitecustomize.py"
    sc.write_text(
        "try:\n"
        "    from vllm import ModelRegistry\n"
        f"    ModelRegistry.register_model({architecture!r}, {f'{module_name}:{architecture}'!r})\n"
        "except Exception:\n"
        "    pass\n"
    )
    return sc


def resolve_hf_checkpoint(repo_or_path: str) -> str:
    """Resolve local path or already-cached HF snapshot path (tolerates filtered snapshots)."""
    p = Path(repo_or_path)
    if p.exists():
        return str(p)
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    repo_dir = hf_home / "hub" / ("models--" + repo_or_path.replace("/", "--"))
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        snap = repo_dir / "snapshots" / ref_main.read_text().strip()
        if (snap / "config.json").exists():
            return str(snap)
    snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").is_dir() else []
    for snap in reversed(snaps):
        if (snap / "config.json").exists():
            return str(snap)
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_or_path, local_files_only=True)
