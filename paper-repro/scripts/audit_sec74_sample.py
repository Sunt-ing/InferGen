"""Empirical spot-check of Section 7.4 (186-family HF Transformers 5.22.2 sweep)
against archived tests/hf-matrix.json using current released InferGen.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import LOCAL_RESULTS_DIR, summarize_error


CASES = [
    ("qwen3", "Qwen3Config", "Qwen3ForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)),
    ("qwen3_moe", "Qwen3MoeConfig", "Qwen3MoeForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, max_position_embeddings=64)),
    ("qwen3_5", "Qwen3_5TextConfig", "Qwen3_5ForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, layer_types=["linear_attention", "full_attention"], max_position_embeddings=64)),
    ("zamba2", "Zamba2Config", "Zamba2ForCausalLM", dict(vocab_size=64, hidden_size=32, mamba_d_state=8, mamba_d_conv=4, mamba_expand=2, mamba_ngroups=1, n_mamba_heads=4, mamba_headdim=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, layers_block_type=["mamba", "hybrid"], ffn_hidden_size=64, max_position_embeddings=64)),
    ("lfm2", "Lfm2Config", "Lfm2ForCausalLM", dict(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, layer_types=["conv", "full_attention"], conv_L_cache=4, max_position_embeddings=64)),
    ("gemma3n_text", "Gemma3nTextConfig", "Gemma3nForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_kv_shared_layers=2, layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"], sliding_window=8, max_position_embeddings=64, hidden_size_per_layer_input=0, altup_num_inputs=1, laurel_rank=8)),
    ("mamba2", "Mamba2Config", "Mamba2ForCausalLM", dict(vocab_size=64, hidden_size=32, state_size=8, conv_kernel=4, expand=2, num_heads=4, head_dim=16, n_groups=1, num_hidden_layers=2, chunk_size=4)),
    ("doge", "DogeConfig", "DogeForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)),
    ("xlnet", "XLNetConfig", "XLNetLMHeadModel", dict(vocab_size=64, d_model=32, n_layer=2, n_head=4, d_inner=64)),
    ("xlm", "XLMConfig", "XLMWithLMHeadModel", dict(vocab_size=64, emb_dim=32, n_layers=2, n_heads=4, max_position_embeddings=64, causal=False)),
    ("llama", "LlamaConfig", "LlamaForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)),
    ("mixtral", "MixtralConfig", "MixtralForCausalLM", dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=64)),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-json",
        default=str(LOCAL_RESULTS_DIR / "sec74_sample_audit.json"),
        help="Local output path (defaults under ignored paper-repro/local-results/).",
    )
    args = p.parse_args()

    import torch
    from torch import nn
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    from infergen.planning import synthesize_forward

    class _HFTrunk(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            out = self.inner(tokens.unsqueeze(0), use_cache=False)
            return out.logits.squeeze(0)

    torch.set_num_threads(1)
    torch.manual_seed(0)
    archived = {
        r["arch"]: r for r in json.loads((Path(__file__).resolve().parents[2] / "tests/hf-matrix.json").read_text())["rows"]
    }
    print(f"transformers={transformers.__version__}, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES={len(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)}")
    ex = torch.arange(8, dtype=torch.long) % 64
    full_toks = torch.arange(12, dtype=torch.long) % 64
    results = []
    for arch, cfg_name, cls_name, kw in CASES:
        t0 = time.perf_counter()
        arch_row = archived.get(arch, {})
        row = {"arch": arch, "archived_status": arch_row.get("status"), "archived_mode": arch_row.get("mode")}
        try:
            cfg = getattr(transformers, cfg_name)(**kw)
            cfg._attn_implementation = "eager"
            m = getattr(transformers, cls_name)(cfg).eval()
            trunk = _HFTrunk(m).eval()
            prog = synthesize_forward(trunk, ex, max_length=32, external_libraries=("transformers",))
            desc = prog.describe()
            prog.reset()
            with torch.no_grad():
                ref = trunk(full_toks)
                got = torch.cat([prog.append(full_toks[i : i + 1], allow_unverified_numerics=True) for i in range(len(full_toks))], dim=0)
            scale = float(ref.abs().max().clamp(min=1.0))
            rel_err = float((got - ref).abs().max()) / scale
            row.update(ok=True, current_mode=desc.get("mode"), rel_err=rel_err, s=round(time.perf_counter() - t0, 2))
        except Exception as e:
            row.update(ok=False, error=summarize_error(e), s=round(time.perf_counter() - t0, 2))
        results.append(row)
        print(json.dumps(row), flush=True)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
