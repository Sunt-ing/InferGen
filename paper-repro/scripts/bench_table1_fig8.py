"""Reproduce Paper Table 1, Figure 8(a-d), and Figure 10(c) on RTX 5090 (BF16).

- Table 1 & Fig 8(a-b): batch=1 latency on 8 GovReport prompts x 128 output tokens
  at prompt lengths 512, 2048, 8192: torch.compile full-prefix recomputation
  (final-position logits only) vs InferGen incremental execution.
- Fig 8(c-d): Eager latency on 16 prompts of length 2048 x 128 output tokens
  (no prefix cache) at batch=1 and batch=16: engine kernel mapping Off vs On.
- Fig 10(c): LFM2-2.6B retained cache bytes under derived O(w) vs full history
  at committed prefix lengths T=512, 2048, 8192.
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
from vllm_helper import load_govreport_fixed_len, public_ckpt_id, resolve_hf_checkpoint, write_vllm_sitecustomize


def bench_table1_and_fig8ab(ckpt: str, model_label: str, lengths: list[int], rounds: int,
                            num_prompts: int = 8, out_tokens: int = 128,
                            skip_recompute: bool = False) -> dict:
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infergen.planning import synthesize_forward

    tok = AutoTokenizer.from_pretrained(ckpt)
    prompts_by_len = {
        L: load_govreport_fixed_len(tok, prompt_len=L, num_prompts=num_prompts)
        for L in lengths
    }

    recompute_res = {}
    if not skip_recompute:
        # 1. torch.compile full-prefix recomputation (final-position logits only)
        print(f"=== [{model_label}] Table 1 / Fig 8(a-b): torch.compile recomputation ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()

        def _recompute_step(ids: torch.Tensor) -> torch.Tensor:
            out = model(input_ids=ids, use_cache=False, logits_to_keep=1)
            return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        compiled_step = torch.compile(_recompute_step, dynamic=True)

        with torch.inference_mode():
            # Warmup compile on small length
            w_ids = torch.tensor([prompts_by_len[lengths[0]][0][:64]], dtype=torch.long, device="cuda")
            for _ in range(3):
                nxt = compiled_step(w_ids)
                w_ids = torch.cat([w_ids, nxt], dim=1)
            torch.cuda.synchronize()

            for L in lengths:
                # Extra warmup at target length L (2 steps)
                w_ids = torch.tensor([prompts_by_len[L][0]], dtype=torch.long, device="cuda")
                for _ in range(2):
                    nxt = compiled_step(w_ids)
                    w_ids = torch.cat([w_ids, nxt], dim=1)
                torch.cuda.synchronize()

                n_rounds = rounds
                round_lat = []
                for r in range(n_rounds):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for p_ids in prompts_by_len[L]:
                        cur = torch.tensor([p_ids], dtype=torch.long, device="cuda")
                        for _ in range(out_tokens):
                            nxt = compiled_step(cur)
                            cur = torch.cat([cur, nxt], dim=1)
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    round_lat.append(round(wall, 3))
                    print(
                        f"[recompute][{model_label}][L={L}] round {r+1}/{n_rounds}: "
                        f"{wall:.3f}s ({(num_prompts * out_tokens)/wall:.2f} tok/s)",
                        flush=True,
                    )
                    # Cap extremely long 8192 recompute rounds (>200s per round) to 1 timed round to fit job timeout
                    if wall > 200.0 and r == 0:
                        break
                med = statistics.median(round_lat)
                recompute_res[str(L)] = {
                    "median_latency_s": round(med, 3),
                    "throughput_tok_s": round((num_prompts * out_tokens) / med, 2),
                    "round_latency_s": round_lat,
                }
        del model, compiled_step
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    # 2. InferGen incremental (native single-sequence program on CUDA BF16)
    print(f"=== [{model_label}] Fig 8(a-b): InferGen native incremental (batch=1) ===", flush=True)
    gpu_model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()

    class _HFTrunk(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            return self.inner.model(tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)

    example = torch.arange(16, dtype=torch.long, device="cuda") % gpu_model.config.vocab_size
    t_syn0 = time.perf_counter()
    prog = synthesize_forward(
        _HFTrunk(gpu_model).eval(), example, max_length=max(lengths) + out_tokens + 64,
        external_libraries=("transformers",),
    )
    syn_s = time.perf_counter() - t_syn0
    print(f"Synthesized native program for {model_label} in {syn_s:.2f}s (mode={prog.describe().get('mode')})", flush=True)

    # Also capture Fig 10(c) retention breakdown if requested (especially LFM2-2.6B)
    retention_table = {}
    for L in lengths:
        ret = prog.retention(committed=L)
        items = ret.get("items", [])
        bounded_b = sum(it.get("retained_bytes", 0) for it in items if it.get("bounded"))
        unbounded_b = sum(it.get("retained_bytes", 0) for it in items if not it.get("bounded"))
        # Estimate full-history bytes if bounded items kept all L rows instead of window w
        full_bounded_b = 0
        for it in items:
            if it.get("bounded"):
                row_b = it.get("row_bytes") or (it.get("retained_bytes", 0) / max(it.get("window", 1), 1))
                full_bounded_b += int(row_b * L)
        retention_table[str(L)] = {
            "recoverability": ret.get("recoverability"),
            "length_bound_count": len(ret.get("length_bound_items", [])),
            "bounded_mib": round(bounded_b / (1024 ** 2), 4),
            "unbounded_mib": round(unbounded_b / (1024 ** 2), 4),
            "total_auto_mib": round((bounded_b + unbounded_b) / (1024 ** 2), 4),
            "full_history_bounded_mib": round(full_bounded_b / (1024 ** 2), 4),
            "total_full_mib": round((full_bounded_b + unbounded_b) / (1024 ** 2), 4),
        }

    head = gpu_model.get_output_embeddings().cuda().eval()
    del gpu_model
    gc.collect()
    torch.cuda.empty_cache()

    inc_res = {}
    with torch.no_grad():
        # Warmup
        w_tok = torch.tensor(prompts_by_len[lengths[0]][0][:64], dtype=torch.long, device="cuda")
        prog.reset()
        h = prog.append(w_tok, allow_unverified_numerics=True)
        nxt = head(h[-1:]).argmax(dim=-1)
        for _ in range(4):
            h = prog.append(nxt, allow_unverified_numerics=True)
            nxt = head(h[-1:]).argmax(dim=-1)
        torch.cuda.synchronize()

        for L in lengths:
            round_lat = []
            for r in range(rounds):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for p_ids in prompts_by_len[L]:
                    prog.reset()
                    t_in = torch.tensor(p_ids, dtype=torch.long, device="cuda")
                    h = prog.append(t_in, allow_unverified_numerics=True)
                    nxt = head(h[-1:]).argmax(dim=-1)
                    for _ in range(out_tokens - 1):
                        h = prog.append(nxt, allow_unverified_numerics=True)
                        nxt = head(h[-1:]).argmax(dim=-1)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                round_lat.append(round(wall, 3))
                print(
                    f"[infergen-inc][{model_label}][L={L}] round {r+1}/{rounds}: "
                    f"{wall:.3f}s ({(num_prompts * out_tokens)/wall:.2f} tok/s)",
                    flush=True,
                )
            med = statistics.median(round_lat)
            inc_res[str(L)] = {
                "median_latency_s": round(med, 3),
                "throughput_tok_s": round((num_prompts * out_tokens) / med, 2),
                "round_latency_s": round_lat,
                "speedup_over_recompute": (
                    round(recompute_res[str(L)]["median_latency_s"] / med, 2)
                    if str(L) in recompute_res else None
                ),
            }

    del prog, head
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "recompute_torch_compile": recompute_res,
        "infergen_incremental_native": inc_res,
        "retention_by_length": retention_table,
    }


def _vllm_eager_worker(args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    prompts_ids = load_govreport_fixed_len(tok, prompt_len=2048, num_prompts=16)
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids]
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    llm_kwargs = dict(
        model=args.ckpt,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=max(args.batch_size, 16),
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=True,
    )
    if args.arch_override:
        llm_kwargs["hf_overrides"] = {"architectures": [args.arch_override]}

    llm = LLM(**llm_kwargs)
    # Warmup
    _ = llm.generate(prompts[: min(2, args.batch_size)], sp, use_tqdm=False)
    torch.cuda.synchronize()

    round_lat = []
    for r in range(args.rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tot = 0
        for i in range(0, len(prompts), args.batch_size):
            outs = llm.generate(prompts[i : i + args.batch_size], sp, use_tqdm=False)
            tot += sum(len(o.outputs[0].token_ids) for o in outs)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        round_lat.append(round(wall, 3))
        print(f"[fig8cd][{args.model_label}][{args.kernel_mode}][bs={args.batch_size}] round {r+1}: {wall:.3f}s ({tot} tok)", flush=True)

    Path(args.out_json).write_text(json.dumps({
        "median_latency_s": round(statistics.median(round_lat), 3),
        "round_latency_s": round_lat,
    }, indent=2))


def bench_fig8cd_eager_kernel_ablation(ckpt: str, model_label: str, rounds: int) -> dict:
    """Compare eager execution on 16 x 2048 prompts x 128 output tokens at batch=1 & batch=16:
    - Off: HF Transformers eager DynamicCache (no engine kernel mapping / aligned cohort batching)
    - On: InferGen-vLLM emitted engine kernels in eager mode (enforce_eager=True, no prefix cache)
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infergen.backends import vllm as vllm_backend

    tok = AutoTokenizer.from_pretrained(ckpt)
    prompts_ids = load_govreport_fixed_len(tok, prompt_len=2048, num_prompts=16)

    # Off: source DynamicCache eager mode (batch 1 and batch 16)
    print(f"=== [{model_label}] Fig 8(c-d): kernel mapping OFF (HF DynamicCache eager, bs=1 & bs=16) ===", flush=True)
    off_res = {}
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    with torch.inference_mode():
        for bs in (1, 16):
            # Warmup 2 steps
            w_in = torch.tensor(prompts_ids[:bs], dtype=torch.long, device="cuda")
            _ = model.generate(w_in, max_new_tokens=2, do_sample=False, use_cache=True)
            torch.cuda.synchronize()
            round_lat = []
            for r in range(rounds):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(0, len(prompts_ids), bs):
                    batch = torch.tensor(prompts_ids[i : i + bs], dtype=torch.long, device="cuda")
                    _ = model.generate(
                        batch, max_new_tokens=128, min_new_tokens=128,
                        do_sample=False, use_cache=True, logits_to_keep=1,
                    )
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                round_lat.append(round(wall, 3))
                print(f"[fig8cd][{model_label}][off_hf_dynamic_cache][bs={bs}] round {r+1}: {wall:.3f}s", flush=True)
            off_res[f"bs{bs}"] = {
                "median_latency_s": round(statistics.median(round_lat), 3),
                "round_latency_s": round_lat,
            }
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # On: InferGen-vLLM emitted engine kernels in eager mode (bs=1 and bs=16)
    print(f"=== [{model_label}] Fig 8(c-d): kernel mapping ON (InferGen-vLLM eager, bs=1 & bs=16) ===", flush=True)
    on_res = {}
    with tempfile.TemporaryDirectory(prefix=f"ig_fig8cd_{model_label}_") as tmp:
        tmp_dir = Path(tmp)
        emit_dir = tmp_dir / "emitted"
        emit_dir.mkdir()
        arch_name = "InferGenFig8" + "".join(ch for ch in model_label if ch.isalnum())
        cpu_m = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager").eval()
        ex = torch.arange(8, dtype=torch.long) % cpu_m.config.vocab_size
        vllm_backend.emit(emit_dir, cpu_m, ex, architecture=arch_name, max_length=4096, compile_model=False)
        write_vllm_sitecustomize(emit_dir, arch_name)
        del cpu_m
        gc.collect()

        env = dict(os.environ)
        env["PYTHONPATH"] = str(emit_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for bs in (1, 16):
            out_j = tmp_dir / f"on_bs{bs}.json"
            subprocess.run(
                [sys.executable, __file__, "--vllm-eager-worker",
                 "--model-label", model_label, "--ckpt", ckpt,
                 "--batch-size", str(bs), "--rounds", str(rounds),
                 "--kernel-mode", "on_infergen_vllm_eager",
                 "--arch-override", arch_name,
                 "--out-json", str(out_j)],
                check=True,
                env=env,
            )
            on_res[f"bs{bs}"] = json.loads(out_j.read_text())

    return {
        "off_hf_dynamic_cache_eager": off_res,
        "on_infergen_vllm_eager": on_res,
        "speedup_bs1": round(off_res["bs1"]["median_latency_s"] / on_res["bs1"]["median_latency_s"], 2),
        "speedup_bs16": round(off_res["bs16"]["median_latency_s"] / on_res["bs16"]["median_latency_s"], 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm-eager-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--lengths", default="512,2048,8192")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--kernel-mode", default="on")
    p.add_argument("--arch-override", default=None)
    p.add_argument("--skip-recompute", action="store_true")
    p.add_argument("--only-fig8cd", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    if args.vllm_eager_worker:
        _vllm_eager_worker(args)
        return

    ckpt = resolve_hf_checkpoint(args.ckpt)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    res = {"model_label": args.model_label, "ckpt": public_ckpt_id(args.ckpt)}
    if not args.only_fig8cd:
        res["table1_and_fig8ab"] = bench_table1_and_fig8ab(
            ckpt, args.model_label, lengths, args.rounds, skip_recompute=args.skip_recompute
        )
        out_path.write_text(json.dumps(res, indent=2) + "\n")

    res["fig8cd_kernel_ablation"] = bench_fig8cd_eager_kernel_ablation(ckpt, args.model_label, args.rounds)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== COMPLETE {args.model_label} ===\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
