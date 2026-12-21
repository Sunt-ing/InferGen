#!/usr/bin/env python3
"""Small-scale CPU reproduction of Paper Section 8 mechanisms (arXiv:2612.18018).

Demonstrates:
  1. Sequences.fork() zero-copy COW prefix sharing + truncation vs refusal
  2. NativeBatchEngine prefix cache COW (dense attention vs hybrid conv, when _native_rt is built)
  3. Cross-layer KV page sharing (Gemma3n: 4 -> 2 KV banks) and O(w) window retention (LFM2)
  4. Looped-layer transformer (Ouro-style: 2 layers x 4 loops -> 8 distinct KV banks)
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch
from torch import nn
from transformers import (
    Gemma3nForCausalLM,
    Gemma3nTextConfig,
    Lfm2Config,
    Lfm2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from infergen.backends import sglang as sglang_backend
from infergen.backends import vllm as vllm_backend
from infergen.planning import synthesize_forward
from infergen.runtime.sequences import Sequences
from infergen.runtime.batch import NativeBatchEngine
from infergen.runtime.batch.packed_control import load_rust_runtime
from infergen.runtime.paged import BlockAllocator, block_table


class _HFTrunk(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.inner.model(tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)


class _LoopedLlama(nn.Module):
    """Weight-tied looped decoder (2 distinct layers executed across 4 recurrence steps)."""

    def __init__(self, inner: LlamaForCausalLM, loops: int = 4) -> None:
        super().__init__()
        self.model = inner.model
        self.lm_head = inner.lm_head
        self.loops = loops

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base = self.model
        x = base.embed_tokens(tokens.unsqueeze(0))
        pos = torch.arange(tokens.shape[0], device=tokens.device).unsqueeze(0)
        rotary = base.rotary_emb(x, pos)
        t = tokens.shape[0]
        mask = torch.full((1, 1, t, t), torch.finfo(x.dtype).min, dtype=x.dtype, device=x.device).triu(1)
        for _ in range(self.loops):
            for layer in base.layers:
                x = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=rotary)
        return self.lm_head(base.norm(x)).squeeze(0)


def _demo_sequences_cow_and_prefix_cache(q3: Qwen3ForCausalLM, lfm2: Lfm2ForCausalLM, example: torch.Tensor) -> None:
    q3_prog = synthesize_forward(_HFTrunk(q3).eval(), example, max_length=64, external_libraries=('transformers',))
    lfm_prog = synthesize_forward(_HFTrunk(lfm2).eval(), example, max_length=64, external_libraries=('transformers',))

    prefix = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    parent = q3_prog.clone()
    parent.reset()
    parent.append(prefix, allow_unverified_numerics=True)
    table = block_table(parent, 4)
    pool = BlockAllocator(table, blocks={e['operand']: e['blocks_at_capacity'] + 8 for e in table['operands']})
    parent.attach_pool(pool, 4, 'parent')

    seqs = Sequences(q3_prog)
    seqs.open['parent'] = parent
    seqs.fork('parent', 'child')
    shared_before = seqs.shared_bytes()
    seqs.step('parent', torch.tensor([9, 10], dtype=torch.long), allow_unverified_numerics=True)
    seqs.step('child', torch.tensor([11, 12], dtype=torch.long), allow_unverified_numerics=True)
    shared_after = seqs.shared_bytes()
    assert shared_before > 0 and shared_after == shared_before

    parent.truncate(6)
    resumed = seqs.step('parent', torch.tensor([13], dtype=torch.long), allow_unverified_numerics=True)
    with torch.no_grad():
        ref = _HFTrunk(q3).eval()(torch.tensor([1, 2, 3, 4, 5, 6, 13], dtype=torch.long))[-1:]
    assert float((resumed - ref).abs().max()) < 1e-5
    print(f'[1. Sequences COW] shared_bytes={shared_before}B (preserved after divergence), truncate(6)+step OK')

    assert lfm_prog.retention(16)['recoverability'] == 'length_bound'
    if load_rust_runtime() is not None:
        shared_prefix = [1, 2, 3, 4, 5, 6, 7, 8]
        prompts = [shared_prefix + [9, 10], shared_prefix + [11, 12], shared_prefix + [13, 14]]
        for label, prog, head in [('Qwen3', q3_prog, q3.get_output_embeddings()), ('LFM2', lfm_prog, lfm2.get_output_embeddings())]:
            eng_off = NativeBatchEngine(prog, head, max_batch_size=4, max_seq_len=32, use_cudagraph=False, block_size=4, enable_prefix_cache=False)
            eng_on = NativeBatchEngine(prog, head, max_batch_size=4, max_seq_len=32, use_cudagraph=False, block_size=4, enable_prefix_cache=True)
            out_off = eng_off.generate(prompts, max_new_tokens=4, allow_unverified_numerics=True)
            out_on = eng_on.generate(prompts, max_new_tokens=4, allow_unverified_numerics=True)
            assert out_off == out_on, f'{label}: prefix cache mismatch'
            stats = eng_on.prefix_cache_stats()
            assert stats.get('hits', 0) >= 2, f'{label}: expected prefix hits, got {stats}'
            print(f'[2. Prefix Cache {label}] exact match, hits={stats.get("hits")}/{stats.get("requests")}, cow_restores={stats.get("cow_restores")}')
    else:
        print('[2. Prefix Cache] skipped (optional Rust extension _native_rt not installed)')


def _demo_shared_kv_and_window_retention(lfm2: Lfm2ForCausalLM, example: torch.Tensor) -> None:
    lfm_prog = synthesize_forward(_HFTrunk(lfm2).eval(), example, max_length=64, external_libraries=('transformers',))
    conv_at_16 = [it['retained_bytes'] for it in lfm_prog.retention(16)['items'] if it['bounded']]
    conv_at_64 = [it['retained_bytes'] for it in lfm_prog.retention(64)['items'] if it['bounded']]
    assert conv_at_16 == conv_at_64 and sum(conv_at_16) > 0

    gcfg = Gemma3nTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_kv_shared_layers=2,
        layer_types=['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'],
        sliding_window=8, max_position_embeddings=64,
        hidden_size_per_layer_input=0, altup_num_inputs=1, laurel_rank=8,
    )
    gcfg._attn_implementation = 'eager'
    gm = Gemma3nForCausalLM(gcfg).eval()
    with tempfile.TemporaryDirectory() as td:
        vllm_backend.emit(td, gm, example, architecture='Gemma3nShared', max_length=64)
        plan = json.loads((Path(td) / 'kernel-plan.json').read_text())
    attns = [k for k in plan['kernels'] if k['kind'] == 'attention']
    shared_from = [k.get('shared_kv_from') for k in attns]
    physical_banks = sum(1 for s in shared_from if s is None)
    assert len(attns) == 4 and physical_banks == 2
    print(f'[3. Shared KV & O(w)] Gemma3n KV banks={physical_banks}/{len(attns)} (shared_kv_from={shared_from}); LFM2 bounded state={sum(conv_at_16)}B constant at T=16 & T=64')


def _demo_looped_layers(example: torch.Tensor) -> None:
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    cfg._attn_implementation = 'eager'
    looped = _LoopedLlama(LlamaForCausalLM(cfg).eval(), loops=4).eval()
    prog = synthesize_forward(looped, example, max_length=64, external_libraries=('transformers',))
    kv_items = [it for it in prog.retention(16)['items'] if it.get('frontier_rows')]
    assert len(kv_items) == 8
    with tempfile.TemporaryDirectory() as td:
        vllm_backend.emit(td, looped, example, architecture='LoopedLlama', max_length=64, rope_theta=10000.0, max_position=64)
        plan = json.loads((Path(td) / 'kernel-plan.json').read_text())
        vllm_attns = sum(1 for k in plan['kernels'] if k['kind'] == 'attention')
        assert vllm_attns == 8
    with tempfile.TemporaryDirectory() as td:
        pkg_dir, mod_p = sglang_backend.emit_graph(td, looped, example, name='LoopedLlama', max_length=64, rope_theta=10000.0, max_position=64)
        assert pkg_dir.is_dir() and mod_p.is_file()
    print(f'[4. Looped Layers] 2 layers x 4 loops -> {len(kv_items)} native KV items, {vllm_attns} vLLM attention kernels, SGLang emit OK')


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    example = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)

    q3_cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )
    q3_cfg._attn_implementation = 'eager'
    lfm_cfg = Lfm2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, layer_types=['conv', 'full_attention'],
        conv_L_cache=4, max_position_embeddings=64,
    )
    lfm_cfg._attn_implementation = 'eager'

    q3 = Qwen3ForCausalLM(q3_cfg).eval()
    lfm2 = Lfm2ForCausalLM(lfm_cfg).eval()

    _demo_sequences_cow_and_prefix_cache(q3, lfm2, example)
    _demo_shared_kv_and_window_retention(lfm2, example)
    _demo_looped_layers(example)


if __name__ == '__main__':
    main()
