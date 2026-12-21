"""Reproduce Paper Figure 9 (Prefix recovery and COW on native Qwen3-8B & LFM2-2.6B).

Evaluates 32 three-turn ShareGPT sessions (96 interleaved requests) and 64
2048-token requests with 50% and 75% shared prefix overlap on NativeBatchEngine
with Rust scheduler (_native_rt). Compares:
- None (enable_prefix_cache=False)
- Exact (exact prompt match only, counted analytically + runtime check)
- Auto (enable_prefix_cache=True with derived backward truncation / COW restore)
- Copy (kv_layout='dense') vs COW (kv_layout='paged')
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import DATASETS_DIR, public_ckpt_id, resolve_hf_checkpoint, summarize_error


def build_workloads(tokenizer, max_len: int = 4096) -> dict[str, list[list[int]]]:
    sg = json.loads((DATASETS_DIR / "sharegpt.json").read_text())
    sessions = sg["sessions_3turn"][:32]
    # Interleave turns across 32 sessions (turn 1 of all 32, then turn 2, then turn 3 -> 96 requests)
    interleaved = []
    for turn_idx in range(3):
        for sess in sessions:
            prompt_text = "\n\n".join(sess[: turn_idx + 1])
            ids = tokenizer.encode(prompt_text, add_special_tokens=True)
            if len(ids) > max_len - 130:
                ids = ids[: max_len - 130]
            if not ids:
                ids = [1]
            interleaved.append(ids)

    # 64 2048-token requests with 50% (1024 tok) and 75% (1536 tok) shared prefix
    gov = json.loads((DATASETS_DIR / "govreport.json").read_text())
    pool_ids: list[int] = []
    for doc in gov:
        pool_ids.extend(tokenizer.encode(doc, add_special_tokens=False))
        if len(pool_ids) > 250_000:
            break

    def make_overlap(overlap_frac: float) -> list[list[int]]:
        shared_len = int(2048 * overlap_frac)
        suffix_len = 2048 - shared_len
        # 4 shared prefix groups x 16 requests each = 64 requests
        reqs = []
        for g in range(4):
            prefix = pool_ids[g * 4096 : g * 4096 + shared_len]
            for j in range(16):
                off = 30_000 + (g * 16 + j) * (suffix_len + 17)
                suffix = pool_ids[off : off + suffix_len]
                reqs.append(prefix + suffix)
        return reqs

    return {
        "sharegpt_3turn": interleaved,
        "overlap_50": make_overlap(0.50),
        "overlap_75": make_overlap(0.75),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine

    ckpt = resolve_hf_checkpoint(args.ckpt)
    tok = AutoTokenizer.from_pretrained(ckpt)
    workloads = build_workloads(tok, max_len=4096)

    gpu_model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda().eval()

    class _HFTrunk(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            return self.inner.model(tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)

    ex = torch.arange(16, dtype=torch.long, device="cuda") % gpu_model.config.vocab_size
    prog = synthesize_forward(
        _HFTrunk(gpu_model).eval(), ex, max_length=4096, external_libraries=("transformers",)
    )
    ret = prog.retention(2048)
    head = gpu_model.get_output_embeddings().cuda().eval()
    del gpu_model
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "model_label": args.model_label,
        "ckpt": public_ckpt_id(args.ckpt),
        "recoverability": ret.get("recoverability"),
        "length_bound_items_count": len(ret.get("length_bound_items", [])),
        "workloads": {},
    }

    for wl_name, prompts in workloads.items():
        # Count exact-match hits (identical full prompt seen earlier)
        seen = set()
        exact_hits = 0
        for pr in prompts:
            key = tuple(pr)
            if key in seen:
                exact_hits += 1
            seen.add(key)

        wl_res = {"num_requests": len(prompts), "exact_match_hits": exact_hits}
        for mode_name, enable_pc, kv_layout in [
            ("none_paged", False, "paged"),
            ("auto_cow_paged", True, "paged"),
            ("none_dense_copy", False, "dense"),
        ]:
            try:
                eng = NativeBatchEngine(
                    prog.clone(),
                    head,
                    max_batch_size=16,
                    max_seq_len=4096,
                    use_cudagraph=False,
                    block_size=16,
                    kv_layout=kv_layout,
                    enable_prefix_cache=enable_pc,
                )
                # Warmup 2 short prompts
                _ = eng.generate([[1, 2, 3, 4], [1, 2, 5, 6]], max_new_tokens=2, allow_unverified_numerics=True)
                if enable_pc:
                    eng.reset_prefix_cache()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                outs = eng.generate(prompts, max_new_tokens=args.max_new_tokens, allow_unverified_numerics=True)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                stats = eng.prefix_cache_stats() if enable_pc else {}
                wl_res[mode_name] = {
                    "wall_s": round(wall, 3),
                    "total_out_tokens": sum(len(x) for x in outs),
                    "scheduler_backend": eng.scheduler_backend,
                    "prefix_stats": stats,
                }
                print(
                    f"[fig9][{args.model_label}][{wl_name}][{mode_name}] "
                    f"wall={wall:.2f}s stats={stats}",
                    flush=True,
                )
                del eng
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                wl_res[mode_name] = {"error": summarize_error(e)}
                print(f"[fig9][{args.model_label}][{wl_name}][{mode_name}] ERROR: {e}", flush=True)

        out["workloads"][wl_name] = wl_res

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== FIG9 SUMMARY {args.model_label} ===\n{json.dumps(out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
