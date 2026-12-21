"""Reproduce Paper Figure 7: Unsupported models on RTX 5090 (BF16).

Models:
  1. Ouro-2.6B (and Ouro-1.4B to test the 48x4=192 vs 24x4=96 layer discrepancy!)
  2. Modded-NanoGPT #41 (124M plain-PyTorch transcription, random weights — no upstream checkpoint exists)
  3. Modded-NanoGPT #85 (124M plain-PyTorch transcription, random weights — no upstream checkpoint exists)

Systems compared across ShareGPT (256, <=512), HumanEval (164, <=256), GovReport (64, <=256):
  - Recompute (torch.compile, final-position logits only, batch=1)
  - Handwritten compiled SDPA decoder (authors' modeling_ouro.py for Ouro; source-derived KV-cached decoder for NanoGPT, batch=1)
  - InferGen-native (NativeBatchEngine dynamic continuous batching)
  - InferGen-vLLM (emitted vLLM model with compile_model=True)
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
from vllm_helper import load_workload_prompts, resolve_hf_checkpoint, summarize_error, write_vllm_sitecustomize


def build_handwritten_nanogpt_decoder(model, model_kind: str):
    """Source-derived serial KV-cached decoder for NanoGPT #41 or #85 (batch=1)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from nanogpt_models import _rms_norm, _apply_rotary_r41

    class HandwrittenNanoGPT41(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def generate_one(self, prompt_ids: list[int], max_new: int, eos_id: int | None) -> list[int]:
            device = self.base.embed.weight.device
            dtype = self.base.embed.weight.dtype
            kv_caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            prev_emb = None

            def step(tok_tensor: torch.Tensor, pos_offset: int) -> torch.Tensor:
                nonlocal prev_emb
                T = tok_tensor.shape[0]
                t = torch.arange(pos_offset, pos_offset + T, dtype=torch.float32, device=device)
                theta = t.unsqueeze(1) * self.base.angular_freq.unsqueeze(0)
                cos, sin = theta.cos().to(dtype), theta.sin().to(dtype)

                ve_raw = [emb(tok_tensor) for emb in self.base.value_embeds]
                ve = [None, ve_raw[1], ve_raw[2]] + [None] * (self.base.num_layers - 6) + [ve_raw[0], ve_raw[1], ve_raw[2]]

                x = self.base.embed(tok_tensor)
                smear_g = self.base.smear_lambda * torch.sigmoid(self.base.smear_gate(x[:, :12]))
                if prev_emb is None:
                    x_prev = F.pad(x[:-1], (0, 0, 1, 0))
                else:
                    x_prev = torch.cat([prev_emb, x[:-1]], dim=0) if T > 1 else prev_emb
                prev_emb = x[-1:].detach()
                x = x + smear_g * x_prev
                x = x0 = _rms_norm(x)

                skips = []
                n = self.base.num_layers // 2
                x_backout = None
                for i in range(1, self.base.num_layers):
                    if i >= n and i < 11:
                        x = x + torch.sigmoid(self.base.skip_weights[i - n]) * skips.pop()
                    blk = self.base.blocks[i]
                    lam = self.base.block_lambdas[i]
                    x = lam[0] * x + lam[1] * x0
                    if blk.attn is not None:
                        att = blk.attn
                        nx = _rms_norm(x)
                        q, k, v = att.qkv(nx).view(T, 3 * att.num_heads, att.head_dim).chunk(3, dim=1)
                        q, k = _rms_norm(q), _rms_norm(k)
                        q, k = _apply_rotary_r41(q, cos, sin), _apply_rotary_r41(k, cos, sin)
                        sal = self.base.sa_lambdas[i]
                        if ve[i] is not None:
                            v = sal[0] * v + sal[1] * ve[i].view(T, att.num_heads, att.head_dim)
                        else:
                            v = sal[0] * v
                        if i in kv_caches:
                            pk, pv = kv_caches[i]
                            k_all = torch.cat([pk, k], dim=0)[-att.window_size:]
                            v_all = torch.cat([pv, v], dim=0)[-att.window_size:]
                        else:
                            k_all = k[-att.window_size:]
                            v_all = v[-att.window_size:]
                        kv_caches[i] = (k_all.detach(), v_all.detach())
                        qh = q.transpose(0, 1).unsqueeze(0)
                        kh = k_all.transpose(0, 1).unsqueeze(0)
                        vh = v_all.transpose(0, 1).unsqueeze(0)
                        if T > 1:
                            L_k = k_all.shape[0]
                            q_pos = torch.arange(L_k - T, L_k, device=device)
                            k_pos = torch.arange(L_k, device=device)
                            mask = (q_pos[:, None] >= k_pos[None, :]) & ((q_pos[:, None] - k_pos[None, :]) < att.window_size)
                            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=self.base.attn_scale)
                        else:
                            y = F.scaled_dot_product_attention(qh, kh, vh, scale=self.base.attn_scale)
                        y = y.squeeze(0).transpose(0, 1)
                        gate = torch.sigmoid(att.attn_gate(nx[:, :12])).unsqueeze(-1)
                        x = x + att.out_proj((y * gate).reshape(T, att.dim))
                    if blk.mlp is not None:
                        x = x + blk.mlp(_rms_norm(x))
                    if i < n:
                        skips.append(x)
                    if i == 8:
                        x_backout = x
                x = _rms_norm(x - self.base.backout_lambda * x_backout)
                logits = 30.0 * torch.sigmoid(self.base.lm_head(x[-1:]) / 7.5)
                return logits.argmax(dim=-1)

            out_ids = []
            cur = torch.tensor(prompt_ids, dtype=torch.long, device=device)
            nxt = step(cur, 0)
            pos = len(prompt_ids)
            for _ in range(max_new):
                tid = int(nxt.item())
                out_ids.append(tid)
                if eos_id is not None and tid == eos_id:
                    break
                nxt = step(nxt, pos)
                pos += 1
            return out_ids

    class HandwrittenNanoGPT85(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def generate_one(self, prompt_ids: list[int], max_new: int, eos_id: int | None) -> list[int]:
            device = self.base.embed.weight.device
            dtype = self.base.embed.weight.dtype
            kv_caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            prev_emb = None
            prev_k_stat: dict[int, torch.Tensor] = {}
            prev_dc_y = None

            def step(tok_tensor: torch.Tensor, pos_offset: int) -> torch.Tensor:
                nonlocal prev_emb, prev_dc_y
                T = tok_tensor.shape[0]
                t = torch.arange(pos_offset, pos_offset + T, dtype=torch.float32, device=device)
                theta = t.unsqueeze(1) * self.base.angular_freq.unsqueeze(0)
                cos, sin = theta.cos().to(dtype), theta.sin().to(dtype)

                x = self.base.embed(tok_tensor)
                smear_g = self.base.smear_lambda * torch.sigmoid(self.base.smear_gate(x[:, :12]))
                x_prev = F.pad(x[:-1], (0, 0, 1, 0)) if prev_emb is None else (torch.cat([prev_emb, x[:-1]], dim=0) if T > 1 else prev_emb)
                prev_emb = x[-1:].detach()
                x = x + smear_g * x_prev
                x = x0 = _rms_norm(x)

                pre_gate = self.base.mudd_gate_w2[0](F.gelu(self.base.mudd_gate_w1[0](x0))) * 0.1
                post_gate = self.base.mudd_gate_w2[1](F.gelu(self.base.mudd_gate_w1[1](x0))) * 0.1
                ve_map = {1: 0, 2: 1, 8: 2, 9: 3, 10: 4}
                ve_cache = {k: self.base.value_embeds[idx](tok_tensor) for k, idx in ve_map.items()}
                cached = {0: x0}

                for i in range(self.base.num_layers):
                    if i == 10:
                        mu = (self.base.mudd_w2[0](F.gelu(self.base.mudd_w1[0](x))) * 0.1).split(1, dim=-1)
                        x = mu[3] * cached[0] + mu[4] * cached[7] + (1.0 + mu[5]) * x
                        aux_v = mu[0] * cached[0] + mu[1] * cached[7] + mu[2] * x + ve_cache[10]
                    else:
                        aux_v = None
                        if i in ve_map:
                            g = 2.0 * torch.sigmoid(self.base.ve_gates[ve_map[i]](x[:, :12]))
                            aux_v = (ve_cache[i].view(T, self.base.num_heads, self.base.head_dim) * g.unsqueeze(-1)).reshape(T, self.base.model_dim)
                    if self.base.has_attn[i]:
                        att = self.base.attns[i]
                        nx = _rms_norm(x)
                        q, k, v = att.qkv(nx).view(T, 3 * att.num_heads, att.head_dim).chunk(3, dim=1)
                        q, k = _rms_norm(q), _rms_norm(k)
                        q, k = _apply_rotary_r41(q, cos, sin), _apply_rotary_r41(k, cos, sin)
                        if att.key_offset:
                            k_rot = k[..., :att.head_dim // 2]
                            k_stat = k[..., att.head_dim // 2:]
                            if i not in prev_k_stat:
                                k_sh = torch.cat([k_stat[:1], k_stat[:-1]], dim=0)
                            else:
                                k_sh = torch.cat([prev_k_stat[i], k_stat[:-1]], dim=0) if T > 1 else prev_k_stat[i]
                            prev_k_stat[i] = k_stat[-1:].detach()
                            k = torch.cat([k_rot, k_sh], dim=-1)
                        if aux_v is not None:
                            v = v + aux_v.view(T, att.num_heads, att.head_dim)
                        if i in kv_caches:
                            pk, pv = kv_caches[i]
                            k_all = torch.cat([pk, k], dim=0)[-att.window_size:]
                            v_all = torch.cat([pv, v], dim=0)[-att.window_size:]
                        else:
                            k_all = k[-att.window_size:]
                            v_all = v[-att.window_size:]
                        kv_caches[i] = (k_all.detach(), v_all.detach())
                        qh, kh, vh = q.transpose(0, 1).unsqueeze(0), k_all.transpose(0, 1).unsqueeze(0), v_all.transpose(0, 1).unsqueeze(0)
                        if T > 1:
                            L_k = k_all.shape[0]
                            q_pos = torch.arange(L_k - T, L_k, device=device)
                            k_pos = torch.arange(L_k, device=device)
                            mask = (q_pos[:, None] >= k_pos[None, :]) & ((q_pos[:, None] - k_pos[None, :]) < att.window_size)
                            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=self.base.attn_scale)
                        else:
                            y = F.scaled_dot_product_attention(qh, kh, vh, scale=self.base.attn_scale)
                        y = y.squeeze(0).transpose(0, 1)
                        if att.has_dc:
                            w1 = F.rms_norm(post_gate[:, 29:35].float(), (att.num_heads,), eps=1e-6).to(y.dtype)
                            w2 = post_gate[:, 35:41].to(y.dtype)
                            y_prev = F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) if prev_dc_y is None else (torch.cat([prev_dc_y, y[:-1]], dim=0) if T > 1 else prev_dc_y)
                            prev_dc_y = y[-1:].detach()
                            y = y * w1.unsqueeze(-1) + y_prev * w2.unsqueeze(-1)
                        if att.has_xsa:
                            xa = pre_gate[:, 0:6] if i == 1 else pre_gate[:, 6:12] if i == 3 else post_gate[:, 0:6] if i == 4 else post_gate[:, 6:12]
                            vn = F.normalize(v, dim=-1, eps=1e-4)
                            proj = (y * vn).sum(-1, keepdim=True)
                            y = y - torch.tanh(xa).to(y.dtype).unsqueeze(-1) * proj * vn
                        if i in (3, 10):
                            ag = torch.sigmoid(pre_gate[:, 12:18] if i == 3 else post_gate[:, 12:18])
                            y = y * ag.to(y.dtype).unsqueeze(-1)
                        x = self.base.resid_lambdas[i, 0] * x + self.base.post_lambdas[i, 0] * (att.out_proj(y.reshape(T, att.dim)) * self.base.sa_lambdas[i, 1])
                    x = self.base.resid_lambdas[i, 1] * x + self.base.post_lambdas[i, 1] * self.base.mlps[i](_rms_norm(x))
                    if i in (3, 7, 9):
                        cached[i] = x

                mu_post = (self.base.mudd_w2[1](F.gelu(self.base.mudd_w1[1](x))) * 0.1).split(1, dim=-1)
                x = _rms_norm(x + mu_post[0] * cached[0] + mu_post[1] * cached[7] + mu_post[2] * cached[9] + mu_post[3] * cached[3])
                logits = 30.0 * torch.sigmoid(self.base.lm_head(x[-1:]) / 7.5)
                return logits.argmax(dim=-1)

            out_ids = []
            cur = torch.tensor(prompt_ids, dtype=torch.long, device=device)
            nxt = step(cur, 0)
            pos = len(prompt_ids)
            for _ in range(max_new):
                tid = int(nxt.item())
                out_ids.append(tid)
                if eos_id is not None and tid == eos_id:
                    break
                nxt = step(nxt, pos)
                pos += 1
            return out_ids

    return HandwrittenNanoGPT41(model) if model_kind == "NanoGPT41" else HandwrittenNanoGPT85(model)


def save_nanogpt_hf_checkpoint(model, ckpt_dir: Path, arch_name: str, tokenizer_src: str) -> None:
    """Save a transcribed NanoGPT model as a local HF-format directory for vLLM."""
    import shutil
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Save BF16 weights with exact state_dict keys matching InferGen emission
    sd = {k: v.detach().to(dtype=__import__("torch").bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(ckpt_dir / "model.safetensors"))
    cfg = {
        "architectures": [arch_name],
        "model_type": "gpt2",
        "vocab_size": model.vocab_size,
        "hidden_size": model.model_dim,
        "n_embd": model.model_dim,
        "num_hidden_layers": model.num_layers,
        "n_layer": model.num_layers,
        "num_attention_heads": model.num_heads,
        "n_head": model.num_heads,
        "max_position_embeddings": 16384,
        "n_positions": 16384,
        "torch_dtype": "bfloat16",
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # Copy tokenizer files from a local HF model (e.g. Qwen3-0.6B or GPT2) so vLLM initializes tokenizer cleanly
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        src_f = Path(tokenizer_src) / fname
        if src_f.is_file():
            shutil.copy2(src_f, ckpt_dir / fname)


def bench_nanogpt_one(model_kind: str, out_json: Path, rounds: int = 3, only_infergen: bool = False, only_vllm: bool = False):
    import torch
    from transformers import AutoTokenizer
    from nanogpt_models import NanoGPT41, NanoGPT85
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine
    from infergen.backends import vllm as vllm_backend

    torch.manual_seed(42)
    cls = NanoGPT41 if model_kind == "NanoGPT41" else NanoGPT85
    cpu_model = cls(dynamic_rope=True).eval()
    # Use local Qwen3-0.6B tokenizer modulo 50304 so no network needed; cap max_len to 4096/16384
    tok_src = os.environ.get("INFERGEN_NANOGPT_TOKENIZER", "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(tok_src)

    # Load all 3 workloads (modulo vocab_size=50304; fix max_out to 64/128 on random-weight models to avoid degenerate non-EOS loops, OR use paper max_out=512/256/256!)
    # Note: random weights rarely emit EOS, so every prompt generates full max_out tokens (exact stress test!).
    # Wait: for Recompute on 256x512 + 164x256 + 64x256, recompute takes ~seconds per prompt on 124M -> measure subset for recompute if slow and report throughput (tok/s)!
    workloads = {}
    for wl in ("sharegpt", "humaneval", "govreport"):
        ids_list, max_out = load_workload_prompts(wl, tok, max_model_len=16384)
        ids_list = [[tid % 50304 for tid in seq] for seq in ids_list]
        workloads[wl] = (ids_list, max_out)

    summary = (
        json.loads(out_json.read_text())
        if ((only_infergen or only_vllm) and out_json.is_file())
        else {
            "model": model_kind,
            "note": "Transcribed 124M plain-PyTorch model with random weights (upstream modded-nanogpt code/weights not bundled in repo).",
            "params_M": round(sum(p.numel() for p in cpu_model.parameters()) / 1e6, 2),
            "systems": {},
        }
    )

    if not only_infergen and not only_vllm:
        # 1. Recompute (torch.compile, batch=1, final-position logits only)
        print(f"=== [{model_kind}] System 1: Recompute (torch.compile) ===", flush=True)
        gpu_m = cls(dynamic_rope=True).eval()
        gpu_m.load_state_dict(cpu_model.state_dict())
        gpu_m = gpu_m.to(device="cuda", dtype=torch.bfloat16).eval()

        def _recomp(ids: torch.Tensor) -> torch.Tensor:
            return gpu_m(ids)[-1:].argmax(dim=-1)

        compiled_recomp = torch.compile(_recomp, dynamic=True)
        recomp_res = {}
        with torch.inference_mode():
            w = torch.tensor(workloads["humaneval"][0][0][:64], dtype=torch.long, device="cuda")
            for _ in range(3):
                w = torch.cat([w, compiled_recomp(w)])
            torch.cuda.synchronize()
            for wl, (prompts, max_out) in workloads.items():
                sample_n = min(len(prompts), 8 if wl == "govreport" else 16)
                sub = prompts[:sample_n]
                tps_rounds = []
                for r in range(min(rounds, 2)):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    tot = 0
                    for pr in sub:
                        cur = torch.tensor(pr, dtype=torch.long, device="cuda")
                        for _ in range(min(max_out, 128)):
                            nxt = compiled_recomp(cur)
                            cur = torch.cat([cur, nxt])
                            tot += 1
                        if time.perf_counter() - t0 > 60.0:
                            break
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    tps_rounds.append(round(tot / wall, 2))
                    print(f"[fig7][{model_kind}][recompute][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
                recomp_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
        summary["systems"]["recompute_torch_compile"] = recomp_res

        # 2. Handwritten KV-cached decoder (batch=1)
        print(f"=== [{model_kind}] System 2: Handwritten serial KV-cached decoder ===", flush=True)
        hw = build_handwritten_nanogpt_decoder(gpu_m, model_kind)
        hw_res = {}
        with torch.inference_mode():
            _ = hw.generate_one(workloads["humaneval"][0][0][:64], 8, None)
            torch.cuda.synchronize()
            for wl, (prompts, max_out) in workloads.items():
                sub = prompts[: min(len(prompts), 32)]
                tps_rounds = []
                for r in range(rounds):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    tot = 0
                    for pr in sub:
                        out = hw.generate_one(pr, max_out, None)
                        tot += len(out)
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    tps_rounds.append(round(tot / wall, 2))
                    print(f"[fig7][{model_kind}][handwritten][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
                hw_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
        summary["systems"]["handwritten_serial"] = hw_res

        del gpu_m, hw, compiled_recomp
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    # 3. InferGen-native (NativeBatchEngine dynamic continuous batching)
    if not only_vllm:
        print(f"=== [{model_kind}] System 3: InferGen-native (NativeBatchEngine) ===", flush=True)
        native_res = {}
        try:
            m_bf16 = cls(dynamic_rope=True).eval()
            m_bf16.load_state_dict(cpu_model.state_dict())
            m_bf16 = m_bf16.to(device="cuda", dtype=torch.bfloat16).eval()
            ex = torch.arange(16, dtype=torch.long, device="cuda") % 50304

            class _NoHead(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def forward(self, tokens):
                    return self.inner(tokens)

            prog = synthesize_forward(_NoHead(m_bf16).eval(), ex, max_length=16384)
            eng = NativeBatchEngine(
                prog, head=torch.nn.Identity().cuda(),
                max_batch_size=64, max_seq_len=16384, use_cudagraph=True,
            )
            # Warmup
            _ = eng.generate([workloads["humaneval"][0][0][:64]] * 4, max_new_tokens=8, allow_unverified_numerics=True)
            torch.cuda.synchronize()
            for wl, (prompts, max_out) in workloads.items():
                tps_rounds = []
                for r in range(rounds):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    outs = eng.generate(prompts, max_new_tokens=max_out, allow_unverified_numerics=True)
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    tot = sum(len(x) for x in outs)
                    tps_rounds.append(round(tot / wall, 2))
                    print(f"[fig7][{model_kind}][infergen_native][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
                native_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
            del eng, prog, m_bf16
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            native_res = {"error": summarize_error(e)}
            print(f"[fig7][{model_kind}][infergen_native] ERROR: {e}", flush=True)
        summary["systems"]["infergen_native"] = native_res

    # 4. InferGen-vLLM
    print(f"=== [{model_kind}] System 4: InferGen-vLLM ===", flush=True)
    vllm_res = {}
    try:
        with tempfile.TemporaryDirectory(prefix=f"ig_fig7_{model_kind}_") as tmp:
            tmp_dir = Path(tmp)
            ckpt_dir = tmp_dir / "ckpt"
            emit_dir = tmp_dir / "emitted"
            emit_dir.mkdir()
            arch_name = f"InferGen{model_kind}"
            save_nanogpt_hf_checkpoint(cpu_model, ckpt_dir, arch_name, tok_src)
            ex = torch.arange(16, dtype=torch.long) % 50304
            vllm_backend.emit(
                emit_dir, cpu_model, ex, architecture=arch_name, max_length=16384,
                allow_unverified_numerics=True,
            )
            write_vllm_sitecustomize(emit_dir, arch_name)
            out_vllm = tmp_dir / "vllm.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(emit_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["INFERGEN_VLLM_MODEL_DIR"] = str(emit_dir)
            vllm_cmd = [
                sys.executable, str(Path(__file__).resolve().parent / "bench_fig6_vllm.py"),
                "--worker", "--mode", "infergen_vllm",
                "--model-label", model_kind, "--ckpt", str(ckpt_dir),
                "--tp", "1", "--workloads", "sharegpt,humaneval,govreport",
                "--max-model-len", "16384", "--rounds", str(rounds),
                "--arch-override", arch_name,
                "--out-json", str(out_vllm),
                "--no-prefix-caching",
            ]
            subprocess.run(vllm_cmd, check=True, env=env)
            vllm_res = json.loads(out_vllm.read_text())["workloads"]
            vllm_res["_no_prefix_caching"] = True
    except Exception as e:
        vllm_res = {"error": summarize_error(e)}
        print(f"[fig7][{model_kind}][infergen_vllm] ERROR: {e}", flush=True)
    summary["systems"]["infergen_vllm"] = vllm_res

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== FIG7 SUMMARY ({model_kind}) ===\n{json.dumps(summary, indent=2)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("NanoGPT41", "NanoGPT85"), required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--only-infergen", action="store_true")
    p.add_argument("--only-vllm", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    bench_nanogpt_one(args.model, Path(args.out_json), rounds=args.rounds, only_infergen=args.only_infergen, only_vllm=args.only_vllm)


if __name__ == "__main__":
    main()
