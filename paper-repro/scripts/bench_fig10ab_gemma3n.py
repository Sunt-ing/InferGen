"""Reproduce Paper Figure 10(a-b): Gemma3n-E2B concurrency & throughput with
Independent KV vs Shared KV pages at 256 MiB and 1 GiB KV memory budgets.

Workload (Paper Fig 10 caption): 32 prompts x 2,048 tokens, 128 output tokens, BF16.
Compares:
- Shared KV: InferGen-vLLM emitted Gemma3n-E2B (uses cross-layer shared_kv_from
  physical KV page sharing!)
- Independent KV: Emitted Gemma3n-E2B with shared_kv_from disabled in kernel-plan
  (or separate KV bank per layer) to isolate the exact physical KV sharing effect.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import load_govreport_fixed_len, public_ckpt_id, resolve_hf_checkpoint, write_vllm_sitecustomize


def _worker(args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    prompts_ids = load_govreport_fixed_len(tok, prompt_len=2048, num_prompts=32)
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids]
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    llm_kwargs = dict(
        model=args.ckpt,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_batched_tokens=8192,
        max_num_seqs=128,
        kv_cache_memory_bytes=args.kv_bytes,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    if args.arch_override:
        llm_kwargs["hf_overrides"] = {"architectures": [args.arch_override]}

    llm = LLM(**llm_kwargs)
    # Inspect KV cache blocks / max concurrency from engine stats if available
    kv_blocks = None
    try:
        cache_cfg = llm.llm_engine.vllm_config.cache_config
        kv_blocks = getattr(cache_cfg, "num_gpu_blocks", None)
    except Exception:
        pass

    # Warmup
    _ = llm.generate(prompts[:2], sp, use_tqdm=False)
    torch.cuda.synchronize()

    round_tps = []
    round_wall = []
    saved_tokens = None
    for r in range(args.rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        tot = sum(len(o.outputs[0].token_ids) for o in outs)
        tps = tot / wall if wall > 0 else 0.0
        round_wall.append(round(wall, 3))
        round_tps.append(round(tps, 2))
        if r == 0:
            saved_tokens = [list(o.outputs[0].token_ids) for o in outs]
        print(f"[fig10ab][{args.label}][{args.kv_bytes // (1024**2)}MiB] round {r+1}: {tot} tok / {wall:.3f}s = {tps:.2f} tok/s", flush=True)

    Path(args.out_json).write_text(json.dumps({
        "label": args.label,
        "kv_mib": args.kv_bytes // (1024 ** 2),
        "num_gpu_blocks": kv_blocks,
        "median_tok_s": round(statistics.median(round_tps), 2),
        "round_tok_s": round_tps,
        "round_wall_s": round_wall,
        "first_tokens": [t[0] if t else None for t in (saved_tokens or [])],
    }, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--kv-bytes", type=int, default=256 * 1024 * 1024)
    p.add_argument("--label", default="shared")
    p.add_argument("--arch-override", default=None)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    if args.worker:
        _worker(args)
        return

    import torch
    from transformers import AutoModelForCausalLM
    from infergen.backends import vllm as vllm_backend

    ckpt = resolve_hf_checkpoint(args.ckpt)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"ckpt": public_ckpt_id(args.ckpt), "budgets": {}}

    with tempfile.TemporaryDirectory(prefix="ig_fig10ab_") as tmp:
        tmp_dir = Path(tmp)
        shared_dir = tmp_dir / "shared"
        indep_dir = tmp_dir / "indep"
        shared_dir.mkdir()
        indep_dir.mkdir()

        print("=== Emitting Gemma3n-E2B for vLLM (Shared KV) ===", flush=True)
        cpu_m = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager").eval()
        idx_path = Path(ckpt) / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text()).get("weight_map", {})
            model_keys = set(cpu_m.state_dict().keys())
            extra = sorted(
                k for k in wm
                if k not in model_keys
                and k.replace("model.language_model.", "model.", 1) not in model_keys
                and ("model.language_model." + k[len("model."):] if k.startswith("model.") else k) not in model_keys
            )
            if extra:
                cpu_m._infergen_unused_checkpoint_keys = extra
                print(f"[NOTE] Set _infergen_unused_checkpoint_keys ({len(extra)} extra safetensors keys)", flush=True)
        vsz = getattr(cpu_m.config, "vocab_size", None) or getattr(getattr(cpu_m.config, "text_config", None), "vocab_size", None)
        ex = torch.arange(8, dtype=torch.long) % int(vsz)
        try:
            emitted_path = vllm_backend.emit(
                shared_dir, cpu_m, ex, architecture="InferGenGemma3nShared", max_length=2560, compile_model=True
            )
            summary["required_declared_fp32_agreement"] = False
        except ValueError as e:
            if "emitted forward semantic check failed" in str(e):
                print(f"[NOTE] Gemma3n default emit failed semantic check ({str(e)[:180]}); retrying with declared_fp32_agreement=True", flush=True)
                emitted_path = vllm_backend.emit(
                    shared_dir, cpu_m, ex, architecture="InferGenGemma3nShared", max_length=2560,
                    compile_model=True, declared_fp32_agreement=True,
                )
                summary["required_declared_fp32_agreement"] = True
            else:
                raise
        del cpu_m
        gc.collect()
        write_vllm_sitecustomize(shared_dir, "InferGenGemma3nShared")

        plan = json.loads((shared_dir / "kernel-plan.json").read_text())
        attns = [k for k in plan["kernels"] if k["kind"] == "attention"]
        shared_count = sum(1 for k in attns if k.get("shared_kv_from") is not None)
        summary["total_attn_layers"] = len(attns)
        summary["shared_kv_layers"] = shared_count
        summary["physical_kv_banks_shared"] = len(attns) - shared_count
        print(f"Gemma3n-E2B plan: {len(attns)} attn layers, {len(attns)-shared_count} physical KV banks ({shared_count} shared)", flush=True)

        # Create independent-KV ablation variant: keep shared_kv_from in SPEC so NamedAttention
        # still consumes the exact same producer K/V tensors (identical math & weights),
        # while forcing kv_sharing_target_layer_name=None in checked_attention via sitecustomize
        # so vLLM allocates an independent physical KV cache bank per attention layer.
        src_code = emitted_path.read_text()
        src_indep = src_code.replace("class InferGenGemma3nShared", "class InferGenGemma3nIndep")
        (indep_dir / "infergen_vllm_model.py").write_text(src_indep)
        for extra in shared_dir.iterdir():
            if extra.name not in ("infergen_vllm_model.py", "sitecustomize.py"):
                (indep_dir / extra.name).write_bytes(extra.read_bytes())
        write_vllm_sitecustomize(indep_dir, "InferGenGemma3nIndep")
        sc_path = indep_dir / "sitecustomize.py"
        sc_path.write_text(sc_path.read_text() + """
def _disable_kv_sharing_hook():
    try:
        from infergen.backends.vllm.regions import core_regions, attention_sparse
        _orig = core_regions.checked_attention
        if getattr(_orig, "_infergen_indep_kv_wrapped", False):
            return
        def _indep_checked_attention(*a, **kw):
            if kw.get("kv_sharing_target_layer_name") is not None:
                kw = dict(kw)
                kw["kv_sharing_target_layer_name"] = None
            return _orig(*a, **kw)
        _indep_checked_attention._infergen_indep_kv_wrapped = True
        core_regions.checked_attention = _indep_checked_attention
        attention_sparse.checked_attention = _indep_checked_attention
    except Exception:
        pass
_disable_kv_sharing_hook()
""")

        for budget_mib in (256, 1024):
            kv_bytes = budget_mib * 1024 * 1024
            b_res = {}
            for label, d, arch in [
                ("shared_kv", shared_dir, "InferGenGemma3nShared"),
                ("independent_kv", indep_dir, "InferGenGemma3nIndep"),
                ("native_vllm", None, None),
            ]:
                out_j = tmp_dir / f"{label}_{budget_mib}.json"
                env = dict(os.environ)
                if d is not None:
                    env["PYTHONPATH"] = str(d) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                cmd = [
                    sys.executable, __file__, "--worker",
                    "--ckpt", ckpt, "--rounds", str(args.rounds),
                    "--kv-bytes", str(kv_bytes), "--label", label,
                    "--out-json", str(out_j),
                ]
                if arch:
                    cmd += ["--arch-override", arch]
                proc = subprocess.Popen(
                    cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
                )
                captured_lines = []
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    captured_lines.append(line)
                proc.wait()
                full_log = "".join(captured_lines)
                if proc.returncode == 0 and out_j.is_file():
                    rec = json.loads(out_j.read_text())
                    m_tok = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", full_log)
                    m_conc = re.search(r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x", full_log)
                    if m_tok:
                        rec["gpu_kv_cache_tokens"] = int(m_tok.group(1).replace(",", ""))
                    if m_conc:
                        rec["max_concurrency_for_tokens"] = int(m_conc.group(1).replace(",", ""))
                        rec["max_concurrency_x"] = float(m_conc.group(2))
                    b_res[label] = rec
                else:
                    b_res[label] = {"error": f"worker exited with returncode={proc.returncode}"}
            # Check greedy first-token agreement across variants
            if "shared_kv" in b_res and "independent_kv" in b_res:
                ft_s = b_res["shared_kv"].get("first_tokens")
                ft_i = b_res["independent_kv"].get("first_tokens")
                if ft_s and ft_i and len(ft_s) == len(ft_i):
                    b_res["shared_vs_indep_first_tok_match"] = f"{sum(a == b for a, b in zip(ft_s, ft_i))}/{len(ft_s)}"
            if "shared_kv" in b_res and "native_vllm" in b_res:
                ft_s = b_res["shared_kv"].get("first_tokens")
                ft_n = b_res["native_vllm"].get("first_tokens")
                if ft_s and ft_n and len(ft_s) == len(ft_n):
                    b_res["shared_vs_native_first_tok_match"] = f"{sum(a == b for a, b in zip(ft_s, ft_n))}/{len(ft_s)}"
            for k in ("shared_kv", "independent_kv", "native_vllm"):
                if isinstance(b_res.get(k), dict):
                    b_res[k].pop("first_tokens", None)
            summary["budgets"][f"{budget_mib}MiB"] = b_res

    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== FIG 10(a-b) SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
