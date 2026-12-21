"""Reproduce Paper Figure 6 (6 mature models on RTX 5090) and Figure 11(a-b) (GPU portability).

Runs native vLLM and InferGen-vLLM in isolated clean subprocesses with identical
pretokenized prompts, greedy decoding, EOS stopping, 16384 context cap, CUDA graphs,
chunked prefill, prefix caching, max_num_batched_tokens=8192, max_num_seqs=128.
Also checks greedy output token agreement between InferGen-vLLM and native vLLM.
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
from vllm_helper import load_workload_prompts, public_ckpt_id, resolve_hf_checkpoint, write_vllm_sitecustomize


def _run_vllm_worker(args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    ckpt = resolve_hf_checkpoint(args.ckpt)
    report_ckpt = public_ckpt_id(args.public_ckpt or args.ckpt)
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=args.trust_remote_code)
    workloads = {}
    for wl in args.workloads.split(","):
        wl = wl.strip()
        if wl:
            workloads[wl] = load_workload_prompts(wl, tok, max_model_len=args.max_model_len)

    llm_kwargs = dict(
        model=ckpt,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.no_prefix_caching,
        enable_chunked_prefill=True,
        enforce_eager=args.enforce_eager,
        trust_remote_code=args.trust_remote_code,
    )
    if args.kv_cache_memory_bytes is not None:
        llm_kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_bytes
    if args.mamba_block_size is not None:
        llm_kwargs["mamba_block_size"] = args.mamba_block_size
    if args.arch_override:
        ho = {"architectures": [args.arch_override]}
        if args.strip_mrope:
            ho["text_config"] = {"rope_parameters": {"mrope_section": None, "mrope_interleaved": False}}
        llm_kwargs["hf_overrides"] = ho

    t_load0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0

    results = {"mode": args.mode, "ckpt": report_ckpt, "tp": args.tp, "load_s": round(load_s, 3), "workloads": {}}
    saved_outputs = {}

    for wl, (prompt_ids_list, max_out) in workloads.items():
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids_list]
        sp = SamplingParams(temperature=0.0, max_tokens=max_out, ignore_eos=args.ignore_eos)

        # Warmup pass (first min(16, N) prompts to warm CUDA graphs / kernels)
        try:
            llm.reset_prefix_cache()
        except Exception:
            pass
        _ = llm.generate(prompts[: min(16, len(prompts))], sp, use_tqdm=False)
        torch.cuda.synchronize()

        round_throughputs = []
        round_wall_s = []
        round_out_tokens = []
        last_token_ids = None
        for r in range(args.rounds):
            try:
                llm.reset_prefix_cache()
            except Exception:
                pass
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            tot_out = sum(len(o.outputs[0].token_ids) for o in outs)
            tps = tot_out / wall if wall > 0 else 0.0
            round_wall_s.append(round(wall, 4))
            round_out_tokens.append(tot_out)
            round_throughputs.append(round(tps, 2))
            if r == 0:
                last_token_ids = [list(o.outputs[0].token_ids) for o in outs]
            print(
                f"[{args.mode}][{args.model_label}][{wl}] round {r+1}/{args.rounds}: "
                f"{tot_out} tok / {wall:.3f}s = {tps:.2f} tok/s",
                flush=True,
            )

        results["workloads"][wl] = {
            "num_prompts": len(prompts),
            "max_out": max_out,
            "median_tok_s": round(statistics.median(round_throughputs), 2),
            "round_tok_s": round_throughputs,
            "round_wall_s": round_wall_s,
            "round_out_tokens": round_out_tokens,
        }
        saved_outputs[wl] = last_token_ids

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    if args.save_tokens_json:
        Path(args.save_tokens_json).write_text(json.dumps(saved_outputs))


def _emit_infergen_model(ckpt: str, emit_dir: Path, arch_name: str, max_length: int,
                         compile_model: bool, trust_remote_code: bool,
                         allow_unverified_numerics: bool = False,
                         ignore_extra_ckpt_keys: bool = False) -> tuple[float, bool, int]:
    import torch
    from transformers import AutoModelForCausalLM
    from infergen.backends import vllm as vllm_backend

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.float32, attn_implementation="eager", trust_remote_code=trust_remote_code
    ).eval()
    extra_keys_count = 0
    if ignore_extra_ckpt_keys:
        idx_path = Path(ckpt) / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text()).get("weight_map", {})
            model_keys = set(model.state_dict().keys())
            extra = sorted(
                k for k in wm
                if k not in model_keys
                and k.replace("model.language_model.", "model.", 1) not in model_keys
                and ("model.language_model." + k[len("model."):] if k.startswith("model.") else k) not in model_keys
            )
            if extra:
                model._infergen_unused_checkpoint_keys = extra
                extra_keys_count = len(extra)
                print(f"[NOTE] Set undocumented model._infergen_unused_checkpoint_keys ({extra_keys_count} extra safetensors keys, e.g. {extra[:3]})", flush=True)
    vsz = getattr(model.config, "vocab_size", None) or getattr(getattr(model.config, "text_config", None), "vocab_size", None)
    example = torch.arange(8, dtype=torch.long) % int(vsz)
    used_declared_fp32 = False
    try:
        path = vllm_backend.emit(
            emit_dir,
            model,
            example,
            architecture=arch_name,
            max_length=max_length,
            compile_model=compile_model,
            allow_unverified_numerics=allow_unverified_numerics,
        )
    except ValueError as e:
        if "emitted forward semantic check failed" in str(e):
            print(f"[NOTE] default vllm_backend.emit failed semantic check ({str(e)[:200]}); retrying with declared_fp32_agreement=True", flush=True)
            used_declared_fp32 = True
            path = vllm_backend.emit(
                emit_dir,
                model,
                example,
                architecture=arch_name,
                max_length=max_length,
                compile_model=compile_model,
                allow_unverified_numerics=allow_unverified_numerics,
                declared_fp32_agreement=True,
            )
        else:
            raise
    emit_s = time.perf_counter() - t0
    if path is None or not Path(path).is_file():
        raise RuntimeError(f"vllm_backend.emit returned {path}")
    write_vllm_sitecustomize(emit_dir, arch_name)
    del model
    gc.collect()
    return emit_s, used_declared_fp32, extra_keys_count


def _compare_tokens(native_toks: dict, infergen_toks: dict) -> dict:
    agreement = {}
    for wl in native_toks:
        if wl not in infergen_toks:
            continue
        a, b = native_toks[wl], infergen_toks[wl]
        exact = sum(1 for x, y in zip(a, b) if x == y)
        first_tok = sum(1 for x, y in zip(a, b) if (x[:1] == y[:1]))
        prefix_match_fracs = []
        for x, y in zip(a, b):
            m = 0
            for xi, yi in zip(x, y):
                if xi == yi:
                    m += 1
                else:
                    break
            denom = max(len(x), len(y), 1)
            prefix_match_fracs.append(m / denom)
        agreement[wl] = {
            "exact_seq_match": f"{exact}/{len(a)}",
            "first_token_match": f"{first_tok}/{len(a)}",
            "mean_prefix_match_ratio": round(sum(prefix_match_fracs) / max(len(prefix_match_fracs), 1), 4),
        }
    return agreement


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=("both", "native_vllm", "infergen_vllm"), default="both")
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--public-ckpt", default=None, help="Public HF repo ID recorded in JSON output (defaults to sanitized --ckpt).")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--workloads", default="sharegpt,humaneval,govreport")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--mamba-block-size", type=int, default=None)
    p.add_argument("--ignore-extra-ckpt-keys", action="store_true")
    p.add_argument("--strip-mrope", action="store_true")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--no-compile-model", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--allow-unverified-numerics", action="store_true")
    p.add_argument("--arch-override", default=None)
    p.add_argument("--out-json", required=True)
    p.add_argument("--save-tokens-json", default=None)
    p.add_argument("--emit-dir", default=None)
    args = p.parse_args()

    if args.worker:
        _run_vllm_worker(args)
        return

    ckpt = resolve_hf_checkpoint(args.ckpt)
    report_ckpt = public_ckpt_id(args.public_ckpt or args.ckpt)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_label": args.model_label,
        "ckpt": report_ckpt,
        "tp": args.tp,
        "compile_model": not args.no_compile_model,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
    }

    with tempfile.TemporaryDirectory(prefix=f"ig_fig6_{args.model_label}_") as tmp:
        tmp_dir = Path(tmp)
        native_json = tmp_dir / "native.json"
        native_toks = tmp_dir / "native_toks.json"
        ig_json = tmp_dir / "infergen.json"
        ig_toks = tmp_dir / "infergen_toks.json"

        common_flags = [
            "--worker",
            "--model-label", args.model_label,
            "--ckpt", ckpt,
            "--tp", str(args.tp),
            "--workloads", args.workloads,
            "--max-model-len", str(args.max_model_len),
            "--max-num-batched-tokens", str(args.max_num_batched_tokens),
            "--max-num-seqs", str(args.max_num_seqs),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--rounds", str(args.rounds),
        ]
        if report_ckpt:
            common_flags += ["--public-ckpt", report_ckpt]
        if args.kv_cache_memory_bytes is not None:
            common_flags += ["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)]
        if args.no_prefix_caching:
            common_flags.append("--no-prefix-caching")
        if args.mamba_block_size is not None:
            common_flags += ["--mamba-block-size", str(args.mamba_block_size)]
        if args.strip_mrope:
            common_flags.append("--strip-mrope")
        if args.enforce_eager:
            common_flags.append("--enforce-eager")
        if args.ignore_eos:
            common_flags.append("--ignore-eos")
        if args.trust_remote_code:
            common_flags.append("--trust-remote-code")

        if args.mode in ("both", "native_vllm"):
            print(f"=== Running native vLLM for {args.model_label} (TP={args.tp}) ===", flush=True)
            subprocess.run(
                [sys.executable, __file__, *common_flags, "--mode", "native_vllm",
                 "--out-json", str(native_json), "--save-tokens-json", str(native_toks)],
                check=True,
            )
            summary["native_vllm"] = json.loads(native_json.read_text())

        if args.mode in ("both", "infergen_vllm"):
            emit_dir = Path(args.emit_dir) if args.emit_dir else (tmp_dir / "emitted")
            emit_dir.mkdir(parents=True, exist_ok=True)
            arch_name = "InferGen" + "".join(ch for ch in args.model_label if ch.isalnum())
            print(f"=== Emitting InferGen-vLLM ({arch_name}, compile_model={not args.no_compile_model}) for {args.model_label} ===", flush=True)
            emit_s, used_declared_fp32, extra_keys_count = _emit_infergen_model(
                ckpt, emit_dir, arch_name, args.max_model_len,
                compile_model=not args.no_compile_model,
                trust_remote_code=args.trust_remote_code,
                allow_unverified_numerics=args.allow_unverified_numerics,
                ignore_extra_ckpt_keys=args.ignore_extra_ckpt_keys,
            )
            print(f"Emitted {arch_name} in {emit_s:.2f}s (declared_fp32={used_declared_fp32}, extra_ckpt_keys={extra_keys_count}) -> {emit_dir}", flush=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(emit_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            print(f"=== Running InferGen-vLLM for {args.model_label} (TP={args.tp}) ===", flush=True)
            subprocess.run(
                [sys.executable, __file__, *common_flags, "--mode", "infergen_vllm",
                 "--arch-override", arch_name,
                 "--out-json", str(ig_json), "--save-tokens-json", str(ig_toks)],
                check=True,
                env=env,
            )
            ig_res = json.loads(ig_json.read_text())
            ig_res["emit_s"] = round(emit_s, 3)
            ig_res["required_declared_fp32_agreement"] = used_declared_fp32
            ig_res["required_unused_checkpoint_keys_count"] = extra_keys_count
            summary["infergen_vllm"] = ig_res

        if "native_vllm" in summary and "infergen_vllm" in summary:
            ratios = {}
            for wl, nd in summary["native_vllm"]["workloads"].items():
                igd = summary["infergen_vllm"]["workloads"][wl]
                ratios[wl] = round(igd["median_tok_s"] / nd["median_tok_s"], 4) if nd["median_tok_s"] > 0 else None
            summary["ratio_infergen_vs_native"] = ratios
            summary["greedy_agreement"] = _compare_tokens(
                json.loads(native_toks.read_text()),
                json.loads(ig_toks.read_text()),
            )

    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== SUMMARY {args.model_label} ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
