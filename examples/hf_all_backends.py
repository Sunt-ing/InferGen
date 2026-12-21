#!/usr/bin/env python3
"""Exercise all four InferGen backends on config-instantiated HuggingFace models (CPU, no downloads).

Covers:
  - Native backend: synthesize_forward() + NativeBatchEngine
  - vLLM backend: infergen.backends.vllm.emit()
  - SGLang backend: infergen.backends.sglang.emit_graph()
  - Transformers backend: infergen.backends.transformers.install() + model.generate()
"""
from __future__ import annotations

import copy
import tempfile
import time

import torch
from torch import nn
from transformers import (
    Gemma3nForCausalLM,
    Gemma3nTextConfig,
    Lfm2Config,
    Lfm2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)

from infergen.backends import sglang as sglang_backend
from infergen.backends import transformers as hf_backend
from infergen.backends import vllm as vllm_backend
from infergen.planning import synthesize_forward
from infergen.runtime.batch import NativeBatchEngine


class _HFTrunk(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base = getattr(self.inner, 'model', None) or getattr(self.inner, 'backbone', None)
        out = base(tokens.unsqueeze(0), use_cache=False)
        return out.last_hidden_state.squeeze(0)


def _tiny_models() -> list[tuple[str, nn.Module, bool, bool]]:
    """Return (label, model, test_sglang, test_transformers_install)."""
    q3 = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )
    q3._attn_implementation = 'eager'

    llama = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    llama._attn_implementation = 'eager'

    lfm2 = Lfm2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, layer_types=['conv', 'full_attention'],
        conv_L_cache=4, max_position_embeddings=64,
    )
    lfm2._attn_implementation = 'eager'

    g3n = Gemma3nTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_kv_shared_layers=2,
        layer_types=['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'],
        sliding_window=8, max_position_embeddings=64,
        hidden_size_per_layer_input=0, altup_num_inputs=1, laurel_rank=8,
    )
    g3n._attn_implementation = 'eager'

    q35 = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=['linear_attention', 'full_attention'],
        max_position_embeddings=64,
    )
    q35._attn_implementation = 'eager'

    m2 = Mamba2Config(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        state_size=8, conv_kernel=4, expand=2, num_heads=4, head_dim=16, n_groups=1, chunk_size=4,
    )

    return [
        ('Qwen3', Qwen3ForCausalLM(q3).eval(), True, True),
        ('Llama', LlamaForCausalLM(llama).eval(), True, True),
        ('LFM2', Lfm2ForCausalLM(lfm2).eval(), True, True),
        ('Gemma3n', Gemma3nForCausalLM(g3n).eval(), False, True),
        ('Qwen3_5', Qwen3_5ForCausalLM(q35).eval(), False, False),
        ('Mamba2', Mamba2ForCausalLM(m2).eval(), False, False),
    ]


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    example = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    prompt = example[:5]

    for label, model, run_sglang, run_hf in _tiny_models():
        trunk = _HFTrunk(model).eval()
        t0 = time.perf_counter()
        prog = synthesize_forward(trunk, example, max_length=64, external_libraries=('transformers',))
        t_native = time.perf_counter() - t0
        assert prog.describe()['mode'] == 'derived', f'{label}: expected derived mode'
        prog.reset()
        out = prog.append(example, allow_unverified_numerics=True)
        with torch.no_grad():
            ref = trunk(example)
        err = float((out - ref).abs().max())
        assert err < 1e-5, f'{label}: native error {err}'

        eng = NativeBatchEngine(prog, model.get_output_embeddings(), max_batch_size=2, max_seq_len=32, use_cudagraph=False)
        gen_batch = eng.generate([prompt.tolist()], max_new_tokens=4, allow_unverified_numerics=True)[0]
        with torch.no_grad():
            ref_gen = model.generate(prompt.unsqueeze(0), max_new_tokens=4, do_sample=False, use_cache=False)[0, 5:].tolist()
        assert gen_batch == ref_gen, f'{label}: batch decode mismatch {gen_batch} vs {ref_gen}'

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            vllm_path = vllm_backend.emit(td, model, example, architecture=f'InferGen{label}', max_length=64)
            assert vllm_path is not None and vllm_path.is_file()
        t_vllm = time.perf_counter() - t0

        sg_str = 'skip'
        if run_sglang:
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory() as td:
                pkg_dir, mod_path = sglang_backend.emit_graph(td, model, example, name=f'InferGen{label}', max_length=64)
                assert pkg_dir.is_dir() and mod_path.is_file()
            sg_str = f'OK ({time.perf_counter() - t0:.2f}s)'

        hf_str = 'skip'
        if run_hf:
            clone = copy.deepcopy(model).eval()
            t0 = time.perf_counter()
            hf_backend.install(clone, max_length=64)
            with torch.no_grad():
                ig_gen = clone.generate(prompt.unsqueeze(0), max_new_tokens=4, do_sample=False, use_cache=True)[0, 5:].tolist()
            assert ig_gen == ref_gen, f'{label}: transformers.install() mismatch {ig_gen} vs {ref_gen}'
            hf_str = f'OK ({time.perf_counter() - t0:.2f}s)'

        print(
            f'[{label:7s}] native=OK({t_native:.2f}s, err={err:.1e}) '
            f'batch=OK vllm=OK({t_vllm:.2f}s) sglang={sg_str} transformers={hf_str}'
        )


if __name__ == '__main__':
    main()
