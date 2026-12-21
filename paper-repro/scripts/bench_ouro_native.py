"""Run InferGen native backend (NativeBatchEngine) for Ouro-1.4B / Ouro-2.6B on RTX 5090.

Evaluates NativeBatchEngine with default automatic VRAM reserve scaling as well as
optional gpu_memory_utilization overrides for Paper Figure 7.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_fig7_ouro import _load_ouro_shimmed
from vllm_helper import load_workload_prompts, resolve_hf_checkpoint, summarize_error


def run_workloads(engine, workloads, eos_set, max_seq_len: int, rounds: int, label: str, tag: str) -> dict:
    import torch

    res = {}
    for wl, (pids, max_out) in workloads.items():
        max_prompt = max_seq_len - max_out - 4
        clipped = [pr[:max_prompt] for pr in pids]
        _ = engine.generate(clipped[: min(4, len(clipped))], max_new_tokens=8, eos_ids=eos_set, allow_unverified_numerics=True)
        torch.cuda.synchronize()
        r_tps, r_wall = [], []
        n_rounds = 1 if wl == "govreport" else rounds
        for r in range(n_rounds):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = engine.generate(clipped, max_new_tokens=max_out, eos_ids=eos_set, allow_unverified_numerics=True)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            tot = sum(len(o) for o in outs)
            tps = tot / wall if wall > 0 else 0.0
            r_wall.append(round(wall, 3))
            r_tps.append(round(tps, 2))
            print(f"[{tag}][{label}][{wl}] r{r+1}/{n_rounds}: {tot} tok / {wall:.3f}s = {tps:.2f} tok/s", flush=True)
        res[wl] = {
            "median_tok_s": round(statistics.median(r_tps), 2),
            "round_tok_s": r_tps,
            "round_wall_s": r_wall,
        }
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--max-seq-len", type=int, default=12288)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--reserve-gib", type=float, default=4.0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    import torch
    from torch import nn
    from transformers import AutoTokenizer
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine

    ckpt = resolve_hf_checkpoint(args.ckpt)
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    eos_id = tok.eos_token_id
    eos_set = {eos_id} if eos_id is not None else ()
    workloads = {
        wl: load_workload_prompts(wl, tok, max_model_len=args.max_seq_len)
        for wl in ("sharegpt", "humaneval", "govreport")
    }

    print(f"=== Loading {args.model_label} BF16 on CUDA ===", flush=True)
    bf16_m, cfg = _load_ouro_shimmed(ckpt, dtype=torch.bfloat16, attn_implementation="eager")
    bf16_m = bf16_m.cuda().eval()

    class _OuroTrunk(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            out = self.inner.model(tokens.unsqueeze(0), use_cache=False)
            h = out[0].last_hidden_state if isinstance(out, (tuple, list)) else out.last_hidden_state
            return h.squeeze(0)

    ex_gpu = torch.arange(16, dtype=torch.long, device="cuda") % cfg.vocab_size
    t0 = time.perf_counter()
    prog = synthesize_forward(
        _OuroTrunk(bf16_m).eval(),
        ex_gpu,
        max_length=args.max_seq_len,
        external_libraries=("transformers",),
    )
    synth_s = time.perf_counter() - t0
    mode = prog.describe().get("mode")
    print(f"Synthesized {args.model_label} in {synth_s:.2f}s (mode={mode})", flush=True)
    head = bf16_m.get_output_embeddings().cuda().eval()
    del bf16_m
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "model_label": args.model_label,
        "max_seq_len": args.max_seq_len,
        "synthesize_s": round(synth_s, 3),
        "mode": mode,
        "attempts": {},
    }

    # Attempt 1: Public API only (use_cudagraph=False, prefill_chunk_size=512)
    eng1 = None
    try:
        print("=== Attempt 1: Public API (use_cudagraph=False, prefill_chunk_size=512) ===", flush=True)
        eng1 = NativeBatchEngine(
            prog, head,
            max_batch_size=min(16, args.max_batch_size),
            max_seq_len=args.max_seq_len,
            use_cudagraph=False,
            prefill_chunk_size=512,
            buckets=(1, 4, 8, 16),
        )
        _ = eng1.generate(workloads["sharegpt"][0][:16], max_new_tokens=16, eos_ids=eos_set, allow_unverified_numerics=True)
        torch.cuda.synchronize()
        out["attempts"]["public_api_nocg_chunk512_probe"] = {
            "ok": True, "max_slots": eng1.max_slots, "use_paged": eng1._use_paged,
        }
        print(f"[Attempt 1] OK: max_slots={eng1.max_slots}, use_paged={eng1._use_paged}", flush=True)
    except Exception as e:
        out["attempts"]["public_api_nocg_chunk512_probe"] = {"ok": False, "error": summarize_error(e)}
        print(f"[Attempt 1] ERROR: {type(e).__name__}: {e}", flush=True)
    finally:
        del eng1
        gc.collect()
        torch.cuda.empty_cache()

    # Default automatic reserve + optional explicit gpu_memory_utilization
    for tag, use_cg, extra_kw in [
        ("default_auto_reserve_cg1", True, {}),
        ("gpu_memory_utilization_0.72_cg1", True, {"gpu_memory_utilization": 0.72}),
    ]:
        eng = None
        try:
            print(f"=== Attempt {tag}: use_cudagraph={use_cg}, extra={extra_kw} ===", flush=True)
            eng = NativeBatchEngine(
                prog, head,
                max_batch_size=args.max_batch_size,
                max_seq_len=args.max_seq_len,
                use_cudagraph=use_cg,
                prefill_chunk_size=1024,
                buckets=(1, 2, 4, 8, 16, 32) if args.max_batch_size >= 32 else (1, 2, 4, 8, 16),
                **extra_kw,
            )
            print(f"[{tag}] initialized: max_slots={eng.max_slots}, use_paged={eng._use_paged}", flush=True)
            wl_res = run_workloads(eng, workloads, eos_set, args.max_seq_len, args.rounds, args.model_label, tag)
            wl_res["_config"] = {
                "use_cudagraph": use_cg,
                "max_slots": eng.max_slots,
                "use_paged": eng._use_paged,
                "max_seq_len": args.max_seq_len,
                **extra_kw,
            }
            out["attempts"][tag] = wl_res
            out["best_native"] = wl_res
            break
        except Exception as e:
            out["attempts"][tag] = {"ok": False, "error": summarize_error(e)}
            print(f"[{tag}] ERROR: {type(e).__name__}: {e}", flush=True)
        finally:
            del eng
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== OURO NATIVE DONE ({args.model_label}) ===\n{json.dumps(out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
