"""Reproduce Paper Figure 11(c-d): Cross-engine portability on RTX 5090.

Compares InferGen vs native engine on:
1. SGLang (sglang 0.5.23, INFERGEN_SGLANG_ENABLE=1 vs native SGLang)
2. HuggingFace Transformers (transformers 5.22.2,
   hf_backend.install(..., dtype=torch.bfloat16) vs native HF generate())
(vLLM parity on RTX 5090 is already measured in bench_fig6_vllm.py.)

Workloads: ShareGPT (256 prompts, <=512 out) and GovReport (64 prompts, <=256 out),
greedy decoding, EOS stopping.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import load_workload_prompts, public_ckpt_id, resolve_hf_checkpoint


def _run_sglang_worker(args):
    import torch
    from transformers import AutoTokenizer
    if args.mode == "infergen_sglang":
        os.environ["INFERGEN_SGLANG_ENABLE"] = "1"
    else:
        os.environ.pop("INFERGEN_SGLANG_ENABLE", None)
    import sglang as sgl

    ckpt = resolve_hf_checkpoint(args.ckpt)
    tok = AutoTokenizer.from_pretrained(ckpt)
    workloads = {
        wl.strip(): load_workload_prompts(wl.strip(), tok, max_model_len=args.max_model_len)
        for wl in args.workloads.split(",") if wl.strip()
    }

    t0_load = time.perf_counter()
    eng = sgl.Engine(
        model_path=ckpt,
        dtype="bfloat16",
        context_length=args.max_model_len,
        mem_fraction_static=0.85,
        max_running_requests=128,
    )
    load_s = time.perf_counter() - t0_load

    res = {"mode": args.mode, "ckpt": public_ckpt_id(args.ckpt), "load_s": round(load_s, 3), "workloads": {}}
    try:
        for wl, (prompt_ids, max_out) in workloads.items():
            sp = {"temperature": 0.0, "max_new_tokens": max_out}
            # Warmup
            try:
                eng.flush_cache()
            except Exception:
                pass
            _ = eng.generate(input_ids=prompt_ids[: min(8, len(prompt_ids))], sampling_params=sp)
            torch.cuda.synchronize()

            round_tps, round_wall = [], []
            for r in range(args.rounds):
                try:
                    eng.flush_cache()
                except Exception:
                    pass
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                outs = eng.generate(input_ids=prompt_ids, sampling_params=sp)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                tot = sum(o["meta_info"]["completion_tokens"] for o in outs)
                tps = tot / wall if wall > 0 else 0.0
                round_wall.append(round(wall, 3))
                round_tps.append(round(tps, 2))
                print(f"[{args.mode}][{args.model_label}][{wl}] round {r+1}: {tot} tok / {wall:.3f}s = {tps:.2f} tok/s", flush=True)
            res["workloads"][wl] = {
                "median_tok_s": round(statistics.median(round_tps), 2),
                "round_tok_s": round_tps,
                "round_wall_s": round_wall,
            }
    finally:
        eng.shutdown()

    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


def _run_hf_worker(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = resolve_hf_checkpoint(args.ckpt)
    tok = AutoTokenizer.from_pretrained(ckpt)
    workloads = {
        wl.strip(): load_workload_prompts(wl.strip(), tok, max_model_len=args.max_model_len)
        for wl in args.workloads.split(",") if wl.strip()
    }
    # HF Transformers runs batch=1 serial; cap to first 32 ShareGPT / 16 GovReport if very long, or full set if fast
    # Note: let's measure exact counts and report clearly!
    t0_load = time.perf_counter()
    if args.mode == "infergen_hf":
        from infergen.backends import transformers as hf_backend
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="eager").eval()
        hf_backend.install(model, max_length=args.max_model_len, dtype=torch.bfloat16)
        if args.post_install_sdpa:
            model.config._attn_implementation = "sdpa"
        model = model.cuda().eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    load_s = time.perf_counter() - t0_load

    res = {"mode": args.mode, "ckpt": public_ckpt_id(args.ckpt), "load_s": round(load_s, 3), "workloads": {}}
    with torch.inference_mode():
        for wl, (prompt_ids, max_out) in workloads.items():
            # Use first 32 ShareGPT / 16 GovReport for serial HF benchmark so both fit cleanly in budget
            sub = prompt_ids[: (32 if wl == "sharegpt" else 16)]
            # Warmup 2 prompts
            for ids in sub[:2]:
                inp = torch.tensor([ids[:64]], dtype=torch.long, device="cuda")
                _ = model.generate(inp, max_new_tokens=4, do_sample=False, use_cache=True)
            torch.cuda.synchronize()

            round_tps, round_wall = [], []
            for r in range(args.rounds):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                tot = 0
                for ids in sub:
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                    out = model.generate(inp, max_new_tokens=max_out, do_sample=False, use_cache=True)
                    tot += int(out.shape[1] - inp.shape[1])
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                tps = tot / wall if wall > 0 else 0.0
                round_wall.append(round(wall, 3))
                round_tps.append(round(tps, 2))
                print(f"[{args.mode}][{args.model_label}][{wl}](n={len(sub)}) round {r+1}: {tot} tok / {wall:.3f}s = {tps:.2f} tok/s", flush=True)
            res["workloads"][wl] = {
                "num_prompts": len(sub),
                "median_tok_s": round(statistics.median(round_tps), 2),
                "round_tok_s": round_tps,
                "round_wall_s": round_wall,
            }

    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=("sglang", "hf"), required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--workloads", default="sharegpt,govreport")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--post-install-sdpa", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    if args.engine == "sglang":
        _run_sglang_worker(args)
    else:
        _run_hf_worker(args)


if __name__ == "__main__":
    main()
