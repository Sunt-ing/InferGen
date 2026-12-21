#!/usr/bin/env python3
"""CPU unit tests covering compatibility, causal checks, vLLM emission, and runtime controls."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import typing
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from infergen.acceleration.recurrence.scan_lowering import _resolve_runtime_dtype
from infergen.acceleration.structured_region import _sig_digest
from infergen.backends import transformers as hf_backend
from infergen.backends import vllm as vllm_backend
from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.region.capture import _trusted_namespace, binding
from infergen.planning import synthesize_forward
from infergen.runtime.batch import NativeBatchEngine
from infergen.runtime.batch.paged_pool import _compute_vram_budget


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 48, dim: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.heads, self.hdim = heads, dim // heads
        self.emb = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t_len = tokens.shape[0]
        x = self.emb(tokens)
        q, k, v = self.qkv(x).view(t_len, 3, self.heads, self.hdim).unbind(1)
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True,
        )
        return self.head(x + self.proj(y.transpose(0, 1).reshape(t_len, self.heads * self.hdim)))


class _NonCausalModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        return self.head(x + x.mean(dim=0, keepdim=True))


class _NestedTupleBase(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kwargs):
        out = self.base(input_ids, use_cache=use_cache, **kwargs)
        return (out, out.last_hidden_state.mean(), torch.zeros(1))


class _NestedTupleHFModel(nn.Module):
    _keys_to_ignore_on_load_unexpected = ['^mtp.*', '^model.visual.*']
    _supports_sdpa = True

    def __init__(self, vocab: int = 48, dim: int = 32, heads: int = 2) -> None:
        super().__init__()
        cfg = LlamaConfig(
            vocab_size=vocab, hidden_size=dim, intermediate_size=dim * 2,
            num_hidden_layers=1, num_attention_heads=heads, num_key_value_heads=heads,
        )
        cfg._attn_implementation = 'eager'
        inner = LlamaForCausalLM(cfg).eval()
        self.config = inner.config
        self.model = _NestedTupleBase(inner.model)
        self.lm_head = inner.lm_head

    def get_input_embeddings(self):
        return self.model.base.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kwargs):
        out = self.model(input_ids, use_cache=use_cache, **kwargs)
        hidden = out[0].last_hidden_state
        return CausalLMOutputWithPast(logits=self.lm_head(hidden))


class _StaticOrOuterRotary(nn.Module):
    def __init__(self, use_outer: bool, inv_freq: torch.Tensor, max_len: int = 32) -> None:
        super().__init__()
        self.use_outer = use_outer
        self.register_buffer('inv_freq', inv_freq.detach().clone(), persistent=False)
        pos = torch.arange(max_len, dtype=torch.float32)
        emb = torch.cat((torch.outer(pos, self.inv_freq), torch.outer(pos, self.inv_freq)), dim=-1)
        self.register_buffer('cos_buf', emb.cos(), persistent=False)
        self.register_buffer('sin_buf', emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        t_len = x.shape[1]
        if self.use_outer:
            pos = position_ids[0].to(self.inv_freq.dtype)
            angles = torch.outer(pos, self.inv_freq)
            emb = torch.cat((angles, angles), dim=-1)
            return emb.cos().unsqueeze(0).to(x.dtype), emb.sin().unsqueeze(0).to(x.dtype)
        return self.cos_buf[:t_len].unsqueeze(0).to(x.dtype), self.sin_buf[:t_len].unsqueeze(0).to(x.dtype)


def _make_static_or_outer_rope_lm(use_outer: bool) -> nn.Module:
    cfg = LlamaConfig(
        vocab_size=48, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    cfg._attn_implementation = 'eager'
    lm = LlamaForCausalLM(cfg).eval()
    lm.model.rotary_emb = _StaticOrOuterRotary(use_outer=use_outer, inv_freq=lm.model.rotary_emb.inv_freq, max_len=32).eval()
    return lm


def test_sig_digest_binding_and_regression_status() -> None:
    node = ('leaf', 1)
    for _ in range(40):
        node = (node, node)
    digest_a = _sig_digest(node, {})
    digest_b = _sig_digest(node, {})
    assert digest_a == digest_b and len(digest_a) == 64

    for item in (typing.Unpack, typing.Optional[int], int | str, list[int]):
        bound = binding(item)
        assert bound[0] == 'typing', bound
    sub = nn.Linear(4, 4)
    bound_mod = binding(sub, external_libraries=('torch',))
    assert bound_mod[0] == 'module'
    assert _trusted_namespace('transformers_modules.foo.bar', ('transformers',))

    spec = importlib.util.spec_from_file_location('_reg_mod', REPO_ROOT / 'tests' / 'regression.py')
    assert spec is not None and spec.loader is not None
    reg_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg_mod)
    assert reg_mod.row_status({'exit_code': 1, 'passed': None, 'total': None}, False) == 'regressed'
    assert reg_mod.row_status({'exit_code': 0, 'passed': None, 'total': None}, False) == 'not-measured'
    assert reg_mod.row_status(
        {'exit_code': 1, 'ungraded_reason': 'refused_before_running', 'passed': None, 'total': None}, False
    ) == 'not-measured'


def test_non_causal_rejected_by_default() -> None:
    torch.manual_seed(0)
    m = _NonCausalModel().eval()
    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    rejected = False
    try:
        synthesize_forward(m, ex, max_length=16)
    except Unsupported:
        rejected = True
    assert rejected, 'non-causal model must be rejected by default synthesize_forward'
    replay = synthesize_forward(m, ex, max_length=16, allow_non_causal=True)
    assert replay.describe()['mode'] == 'replay'
    out = replay.append(ex)
    torch.testing.assert_close(out[-1], m(ex)[-1], atol=1e-5, rtol=1e-4)


def test_vllm_emission_keys_mrope_tuple_and_compile() -> None:
    torch.manual_seed(1)
    m = _NestedTupleHFModel().eval()
    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    with tempfile.TemporaryDirectory(prefix='ig_vllm_emit_') as td:
        out_default = vllm_backend.emit(
            Path(td) / 'default', m, ex, architecture='InferGenCompatDefault', max_length=32,
            unused_checkpoint_keys=('extra.unused',),
        )
        code = out_default.read_text(encoding='utf-8')
        assert '@support_torch_compile' in code
        assert 'if positions.ndim == 2:' in code
        assert '^mtp.*' in code and '^model.visual.*' in code and 'extra.unused' in code

        out_eager = vllm_backend.emit(
            Path(td) / 'eager', m, ex, architecture='InferGenCompatEager', max_length=32,
            compile_model=False,
        )
        assert '@support_torch_compile' not in out_eager.read_text(encoding='utf-8')

        class _RecurrentDenseMLP(nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 16) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, dim)
                self.fc1 = nn.Linear(dim, dim * 2, bias=False)
                self.fc2 = nn.Linear(dim * 2, dim, bias=False)
                self.head = nn.Linear(dim, vocab, bias=False)

            def get_input_embeddings(self):
                return self.emb

            def get_output_embeddings(self):
                return self.head

            def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                x = self.emb(tokens)
                prev = F.pad(x[:-1], (0, 0, 1, 0))
                h = x + 0.5 * prev
                h = h + self.fc2(F.relu(self.fc1(h)) ** 2)
                return self.head(h)

        rec_out = vllm_backend.emit(
            Path(td) / 'rec_dense', _RecurrentDenseMLP().eval(), ex,
            architecture='InferGenRecurrentDenseMLP', max_length=32,
        )
        rec_code = rec_out.read_text(encoding='utf-8')
        assert 'has_inner_state = True' in rec_code
        assert 'is_hybrid = False' in rec_code
        assert 'is_attention_free = True' in rec_code


def test_static_rope_slice_and_torch_outer() -> None:
    torch.manual_seed(2)
    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    for use_outer, arch in ((False, 'InferGenStaticRope'), (True, 'InferGenOuterRope')):
        lm = _make_static_or_outer_rope_lm(use_outer=use_outer)

        class _Trunk(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, tokens):
                return self.inner.model(tokens.unsqueeze(0), use_cache=False).last_hidden_state.squeeze(0)

        trunk = _Trunk(lm).eval()
        prog = synthesize_forward(trunk, ex, max_length=32, derived_only=True, external_libraries=('transformers',))
        assert prog.describe()['mode'] == 'derived'
        torch.testing.assert_close(prog.append(ex, allow_unverified_numerics=True), trunk(ex), atol=1e-5, rtol=1e-4)
        with tempfile.TemporaryDirectory(prefix='ig_rope_emit_') as td:
            emitted = vllm_backend.emit(Path(td), lm, ex, architecture=arch, max_length=32)
            assert emitted.exists()


def test_runtime_dtype_resolution() -> None:
    bf16_cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))
    fp16_cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16))
    fp32_cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float32))
    assert _resolve_runtime_dtype('float32', bf16_cfg) == torch.bfloat16
    assert _resolve_runtime_dtype('float32', fp16_cfg) == torch.float16
    assert _resolve_runtime_dtype('float32', fp32_cfg) == torch.float32
    assert _resolve_runtime_dtype('int64', bf16_cfg) == torch.int64
    assert _resolve_runtime_dtype('float32', None) == torch.float32


def test_transformers_install_restores_sdpa() -> None:
    torch.manual_seed(3)
    m = _NestedTupleHFModel().eval()
    hf_backend.install(m, max_length=32)
    assert m.config._attn_implementation == 'sdpa'

    m2 = _NestedTupleHFModel().eval()
    hf_backend.install(m2, max_length=32, restore_attn_implementation=None)
    assert m2.config._attn_implementation == 'eager'


def test_runtime_inference_mode_to_and_head_none() -> None:
    torch.manual_seed(4)
    m = _TinyCausalLM().eval()
    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    prog = synthesize_forward(m, ex, max_length=32, derived_only=True)
    with torch.inference_mode():
        p = prog.append(ex[:4], allow_unverified_numerics=True)
        d = prog.append(ex[4:], allow_unverified_numerics=True)
        ref = m(ex)
    torch.testing.assert_close(torch.cat((p, d), dim=0), ref, atol=1e-5, rtol=1e-4)

    rejected_active = False
    try:
        prog.to(dtype=torch.bfloat16)
    except ValueError:
        rejected_active = True
    assert rejected_active, 'Program.to() must reject calls while position > 0'

    prog.reset()
    prog.to(dtype=torch.bfloat16)
    with torch.inference_mode():
        bf_out = prog.append(ex, allow_unverified_numerics=True)
        bf_ref = m(ex)
    assert bf_out.dtype == torch.bfloat16
    assert float((bf_out - bf_ref).abs().max()) < 5e-2

    prog.reset()
    engine = NativeBatchEngine(prog, None, max_batch_size=2, max_seq_len=32, use_cudagraph=False)
    outs = engine.generate([[1, 2, 3], [4, 5]], max_new_tokens=3, allow_unverified_numerics=True)
    assert [len(s) for s in outs] == [3, 3]
    for prompt, gen in zip(([1, 2, 3], [4, 5]), outs):
        seq = list(prompt)
        expected = []
        with torch.no_grad():
            for _ in range(3):
                nxt = int(m(torch.tensor(seq, dtype=torch.long))[-1].argmax().item())
                expected.append(nxt)
                seq.append(nxt)
        assert gen == expected, (gen, expected)


def test_package_lazy_imports() -> None:
    code = (
        "import sys, infergen, infergen.backends, infergen.backends.vllm as vb\n"
        "vb.register()\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'transformers' not in sys.modules\n"
        "assert 'vllm' not in sys.modules\n"
        "assert 'sglang' not in sys.modules\n"
        "assert 'infergen.planning' not in sys.modules\n"
        "assert infergen.planning is not None\n"
        "assert infergen.backends.vllm is not None\n"
    )
    proc = subprocess.run([sys.executable, '-c', code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    with tempfile.TemporaryDirectory(prefix='ig_vllm_plugin_') as td:
        (Path(td) / 'infergen_vllm_model.py').write_text("ARCHITECTURES = ['InferGenPluginDemo']\n", encoding='utf-8')
        reg_code = (
            "import os, sys, types\n"
            "calls = []\n"
            "reg = types.SimpleNamespace(register_model=lambda a, b: calls.append((a, b)))\n"
            "m_mod = types.ModuleType('vllm.model_executor.models')\n"
            "m_mod.ModelRegistry = reg\n"
            "sys.modules.update({'vllm': types.ModuleType('vllm'), 'vllm.model_executor': types.ModuleType('vllm.model_executor'), "
            "'vllm.model_executor.models': m_mod})\n"
            f"os.environ['INFERGEN_VLLM_MODEL_DIR'] = {td!r}\n"
            "import infergen.backends.vllm as vb\n"
            "vb.register()\n"
            "assert calls == [('InferGenPluginDemo', 'infergen_vllm_model:InferGenPluginDemo')], calls\n"
        )
        proc2 = subprocess.run([sys.executable, '-c', reg_code], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert proc2.returncode == 0, proc2.stderr


def test_vram_budget_controls() -> None:
    assert _compute_vram_budget(torch.device('cpu'), True, 4096, 0) is None
    orig_empty, orig_info = torch.cuda.empty_cache, torch.cuda.mem_get_info
    try:
        torch.cuda.empty_cache = lambda: None
        torch.cuda.mem_get_info = lambda _dev=None: (20 * 1024**3, 32 * 1024**3)
        dev = torch.device('cuda:0')
        explicit = _compute_vram_budget(dev, True, 16384, 1024, kv_cache_memory_bytes=4 * 1024**3)
        assert explicit == 4 * 1024**3 - 1024
        util_budget = _compute_vram_budget(dev, True, 16384, 0, gpu_memory_utilization=0.75)
        assert util_budget == 12 * 1024**3
        shallow = _compute_vram_budget(dev, True, 16384, 0, num_kv_tensors=32, use_cudagraph=True)
        deep = _compute_vram_budget(dev, True, 16384, 0, num_kv_tensors=192, use_cudagraph=True)
        assert deep < shallow
    finally:
        torch.cuda.empty_cache, torch.cuda.mem_get_info = orig_empty, orig_info


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
