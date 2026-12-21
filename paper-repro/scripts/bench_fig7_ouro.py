"""Reproduce Paper Figure 7 on ByteDance/Ouro-2.6B (and Ouro-1.4B).

Notes:
1. ByteDance/Ouro-2.6B has 48 layers x 4 loops = 192 attention sites, whereas
   ByteDance/Ouro-1.4B has 24 layers x 4 loops = 96 attention sites.
2. Applies lightweight Transformers 5.22.2 compatibility shims for upstream
   ByteDance/Ouro modeling_ouro.py (pad_token_id, ROPE_INIT_FUNCTIONS['default'],
   create_causal_mask input_embeds/cache_position).
3. Benchmarks Recompute (torch.compile), Handwritten (authors' modeling_ouro.py),
   native backend (NativeBatchEngine), and vLLM backend across ShareGPT/HumanEval/GovReport.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import load_workload_prompts, public_ckpt_id, resolve_hf_checkpoint, summarize_error, write_vllm_sitecustomize


def _install_transformers5_ouro_shims():
    import torch
    from transformers import masking_utils, modeling_rope_utils

    if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config, device=None, seq_len=None, **kw):
            base = getattr(config, "rope_theta", None) or (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
            dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim))
            return inv_freq, 1.0
        modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

    orig_ccm = masking_utils.create_causal_mask
    if not getattr(orig_ccm, "_ouro_compat", False):
        ccm_params = set(inspect.signature(orig_ccm).parameters)

        def _compat_ccm(*a, **kw):
            if "input_embeds" in kw and "inputs_embeds" not in kw:
                kw["inputs_embeds"] = kw.pop("input_embeds")
            if "cache_position" in kw and "cache_position" not in ccm_params:
                cp = kw.pop("cache_position")
                if "position_ids" in ccm_params and "position_ids" not in kw:
                    kw["position_ids"] = cp.unsqueeze(0) if cp is not None and cp.ndim == 1 else cp
            kw = {k: v for k, v in kw.items() if k in ccm_params}
            return orig_ccm(*a, **kw)

        _compat_ccm._ouro_compat = True
        masking_utils.create_causal_mask = _compat_ccm
    return masking_utils.create_causal_mask


def _load_ouro_shimmed(ckpt: str, *, dtype, attn_implementation: str):
    from transformers import AutoConfig, AutoModelForCausalLM

    compat_ccm = _install_transformers5_ouro_shims()
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    if not hasattr(cfg, "pad_token_id"):
        cfg.pad_token_id = None
    m = AutoModelForCausalLM.from_pretrained(
        ckpt, config=cfg, dtype=dtype, attn_implementation=attn_implementation, trust_remote_code=True
    ).eval()
    sys.modules[type(m).__module__].create_causal_mask = compat_ccm
    return m, cfg


def _make_clean_ouro(m):
    from torch import nn
    from transformers.modeling_outputs import CausalLMOutputWithPast

    orig_base_fwd = m.model.forward

    def _single_base_fwd(*a, _orig=orig_base_fwd, **kw):
        out = _orig(*a, **kw)
        return out[0] if isinstance(out, tuple) else out

    m.model.forward = _single_base_fwd

    class _CleanOuro(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner.model
            self.lm_head = inner.lm_head
            self.config = inner.config

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, use_cache=False):
            out = self.model(input_ids=input_ids, use_cache=use_cache)
            logits = self.lm_head(out.last_hidden_state)
            return CausalLMOutputWithPast(logits=logits)

    return _CleanOuro(m).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-label", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--skip-recompute", action="store_true")
    p.add_argument("--only-infergen", action="store_true")
    p.add_argument("--fast-serial", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    import torch
    from torch import nn
    from transformers import AutoTokenizer
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine
    from infergen.backends import vllm as vllm_backend

    ckpt = resolve_hf_checkpoint(args.ckpt)
    report_ckpt = public_ckpt_id(args.ckpt)
    cpu_m, cfg = _load_ouro_shimmed(ckpt, dtype=torch.float32, attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    workloads = {
        wl: load_workload_prompts(wl, tok, max_model_len=16384)
        for wl in ("sharegpt", "humaneval", "govreport")
    }

    out_path = Path(args.out_json)
    summary = (
        json.loads(out_path.read_text())
        if (args.only_infergen and out_path.is_file())
        else {
            "model_label": args.model_label,
            "ckpt": report_ckpt,
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
            "total_ut_steps": getattr(cfg, "total_ut_steps", None),
            "unrolled_attention_sites": (getattr(cfg, "num_hidden_layers", 0) * getattr(cfg, "total_ut_steps", 1)),
            "transformers5_shims_required": ["cfg.pad_token_id=None", "ROPE_INIT_FUNCTIONS['default']", "create_causal_mask(input_embeds->inputs_embeds, drop cache_position)"],
            "direct_vllm_emit": {},
            "systems": {},
        }
    )
    print(
        f"=== [{args.model_label}] Config: layers={summary['num_hidden_layers']} "
        f"ut_steps={summary['total_ut_steps']} sites={summary['unrolled_attention_sites']} ===",
        flush=True,
    )

    ex = torch.arange(8, dtype=torch.long) % int(cfg.vocab_size)
    if not args.only_infergen:
        # Probe 1: Does unmodified ByteDance/OuroForCausalLM emit directly via vllm_backend.emit?
        with tempfile.TemporaryDirectory(prefix="ig_ouro_direct_") as td:
            t0 = time.perf_counter()
            try:
                vllm_backend.emit(td, cpu_m, ex, architecture="InferGenOuroDirect", max_length=16384, compile_model=True)
                summary["direct_vllm_emit"] = {"ok": True, "emit_s": round(time.perf_counter() - t0, 3)}
                print(f"Direct vllm_backend.emit on {args.model_label}: OK in {time.perf_counter()-t0:.2f}s", flush=True)
            except Exception as e:
                summary["direct_vllm_emit"] = {"ok": False, "emit_s": round(time.perf_counter() - t0, 3), "error": summarize_error(e)}
                print(f"Direct vllm_backend.emit on {args.model_label}: FAILED -> {type(e).__name__}: {e}", flush=True)

    eos_id = tok.eos_token_id

    # System 1 & 2: skip if --only-infergen
    gpu_m = None
    if not args.only_infergen:
        recomp_res = {}
        if args.skip_recompute:
            print(f"=== [{args.model_label}] System 1: Recompute SKIPPED (--skip-recompute; already measured) ===", flush=True)
            recomp_res = {"skipped": True}
        else:
            print(f"=== [{args.model_label}] System 1: Recompute (torch.compile) ===", flush=True)
            try:
                gpu_m, _ = _load_ouro_shimmed(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa")
                gpu_m = gpu_m.cuda().eval()

                def _recomp(ids: torch.Tensor) -> torch.Tensor:
                    out = gpu_m(input_ids=ids, use_cache=False)
                    return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

                compiled_recomp = torch.compile(_recomp, dynamic=True)
                with torch.inference_mode():
                    w = torch.tensor([workloads["humaneval"][0][0][:64]], dtype=torch.long, device="cuda")
                    for _ in range(2):
                        w = torch.cat([w, compiled_recomp(w)], dim=1)
                    torch.cuda.synchronize()
                    for wl, (prompts, max_out) in workloads.items():
                        sub = prompts[: (1 if (args.fast_serial and wl == "govreport") else (4 if wl == "govreport" else 4 if args.fast_serial else 8))]
                        n_r = 1 if (args.fast_serial and wl == "govreport") else min(args.rounds, 2)
                        tps_rounds = []
                        for r in range(n_r):
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            tot = 0
                            for pr in sub:
                                cur = torch.tensor([pr], dtype=torch.long, device="cuda")
                                for _ in range(min(max_out, 128)):
                                    nxt = compiled_recomp(cur)
                                    tid = int(nxt.item())
                                    tot += 1
                                    if eos_id is not None and tid == eos_id:
                                        break
                                    cur = torch.cat([cur, nxt], dim=1)
                                if time.perf_counter() - t0 > 90.0:
                                    break
                            torch.cuda.synchronize()
                            wall = time.perf_counter() - t0
                            tps_rounds.append(round(tot / wall, 2))
                            print(f"[fig7][{args.model_label}][recompute][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
                        recomp_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
                del compiled_recomp
            except Exception as e:
                recomp_res = {"error": summarize_error(e)}
                print(f"[fig7][{args.model_label}][recompute] ERROR: {e}", flush=True)
        summary["systems"]["recompute_torch_compile"] = recomp_res

        # System 2: Authors' handwritten decoder (modeling_ouro.py generate with use_cache=True)
        print(f"=== [{args.model_label}] System 2: Authors' handwritten decoder (use_cache=True) ===", flush=True)
        hw_res = {}
        try:
            if gpu_m is None:
                gpu_m, _ = _load_ouro_shimmed(ckpt, dtype=torch.bfloat16, attn_implementation="sdpa")
                gpu_m = gpu_m.cuda().eval()
            with torch.inference_mode():
                _ = gpu_m.generate(
                    torch.tensor([workloads["humaneval"][0][0][:64]], dtype=torch.long, device="cuda"),
                    max_new_tokens=4, do_sample=False, use_cache=True,
                )
                torch.cuda.synchronize()
                for wl, (prompts, max_out) in workloads.items():
                    sub = prompts[: (4 if args.fast_serial else (16 if wl == "govreport" else 32))]
                    n_r = 1 if args.fast_serial else args.rounds
                    tps_rounds = []
                    for r in range(n_r):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        tot = 0
                        for pr in sub:
                            inp = torch.tensor([pr], dtype=torch.long, device="cuda")
                            out = gpu_m.generate(inp, max_new_tokens=max_out, do_sample=False, use_cache=True)
                            tot += int(out.shape[1] - inp.shape[1])
                        torch.cuda.synchronize()
                        wall = time.perf_counter() - t0
                        tps_rounds.append(round(tot / wall, 2))
                        print(f"[fig7][{args.model_label}][handwritten][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
                    hw_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
        except Exception as e:
            hw_res = {"error": summarize_error(e)}
            print(f"[fig7][{args.model_label}][handwritten] ERROR: {e}", flush=True)
        summary["systems"]["handwritten_authors"] = hw_res

        if gpu_m is not None:
            del gpu_m
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    # System 4 FIRST (before parent touches CUDA, so vLLM subprocess gets 100% clean GPU!)
    print(f"=== [{args.model_label}] System 4: InferGen-vLLM (clean GPU subprocess) ===", flush=True)
    vllm_res = {}
    try:
        with tempfile.TemporaryDirectory(prefix=f"ig_fig7_{args.model_label}_") as tmp:
            tmp_dir = Path(tmp)
            emit_dir = tmp_dir / "emitted"
            emit_dir.mkdir()
            arch_name = "InferGen" + "".join(c for c in args.model_label if c.isalnum())
            target_mod = cpu_m if summary["direct_vllm_emit"].get("ok") else _make_clean_ouro(cpu_m)
            t_e0 = time.perf_counter()
            vllm_backend.emit(
                emit_dir, target_mod, ex, architecture=arch_name, max_length=16384, compile_model=True,
                rope_theta=getattr(cfg, "rope_theta", 1000000.0), max_position=getattr(cfg, "max_position_embeddings", 16384),
            )
            emit_s = time.perf_counter() - t_e0
            spec = json.loads((emit_dir / "kernel-plan.json").read_text())
            n_attn = sum(1 for k in spec.get("kernels", []) if k.get("kind") == "attention")
            print(f"Ouro vLLM emitted OK in {emit_s:.2f}s (attention_sites={n_attn})", flush=True)
            write_vllm_sitecustomize(emit_dir, arch_name)
            del cpu_m, target_mod
            gc.collect()
            out_vllm = tmp_dir / "vllm.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(emit_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            vllm_cmd_base = [
                sys.executable, str(Path(__file__).resolve().parent / "bench_fig6_vllm.py"),
                "--worker", "--mode", "infergen_vllm",
                "--model-label", args.model_label, "--ckpt", ckpt,
                "--tp", "1", "--workloads", "sharegpt,humaneval,govreport",
                "--rounds", str(args.rounds),
                "--trust-remote-code", "--arch-override", arch_name,
                "--out-json", str(out_vllm),
            ]
            if report_ckpt:
                vllm_cmd_base += ["--public-ckpt", report_ckpt]
            used_max_len = 16384
            fallback_notes = []
            ran_ok = False
            for try_len in (16384, 12288, 8448):
                try:
                    subprocess.run([*vllm_cmd_base, "--max-model-len", str(try_len)], check=True, env=env)
                    used_max_len = try_len
                    ran_ok = True
                    break
                except subprocess.CalledProcessError as e_try:
                    note = f"max_model_len={try_len} failed (rc={e_try.returncode})"
                    fallback_notes.append(note)
                    print(f"[NOTE][{args.model_label}] {note}", flush=True)
            if not ran_ok:
                raise RuntimeError("vLLM failed at all max_model_len tries: " + "; ".join(fallback_notes))
            vllm_res = json.loads(out_vllm.read_text())["workloads"]
            vllm_res["_emit_s"] = round(emit_s, 3)
            vllm_res["_attention_sites"] = n_attn
            vllm_res["_used_clean_ouro_patch"] = not summary["direct_vllm_emit"].get("ok")
            vllm_res["_max_model_len"] = used_max_len
            if fallback_notes:
                vllm_res["_max_model_len_fallback_notes"] = fallback_notes
    except Exception as e:
        vllm_res = {"error": summarize_error(e)}
        print(f"[fig7][{args.model_label}][infergen_vllm] ERROR: {e}", flush=True)
    summary["systems"]["infergen_vllm"] = vllm_res

    # System 3: InferGen-native (NativeBatchEngine) AFTER vLLM subprocess has completely exited!
    print(f"=== [{args.model_label}] System 3: InferGen-native ===", flush=True)
    native_res = {}
    bf16_m = prog = head = eng = None
    try:
        bf16_m, _ = _load_ouro_shimmed(ckpt, dtype=torch.bfloat16, attn_implementation="eager")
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
        t_s0 = time.perf_counter()
        prog = synthesize_forward(_OuroTrunk(bf16_m).eval(), ex_gpu, max_length=16384, external_libraries=("transformers",))
        syn_s = time.perf_counter() - t_s0
        print(f"Ouro native synthesize OK in {syn_s:.2f}s (mode={prog.describe().get('mode')})", flush=True)
        head = bf16_m.get_output_embeddings().cuda().eval()
        del bf16_m
        bf16_m = None
        gc.collect()
        torch.cuda.empty_cache()
        used_native_cfg = None
        for mb, msl, cg in ((32, 16384, True), (16, 12288, False), (8, 8448, False)):
            try:
                eng = NativeBatchEngine(prog, head, max_batch_size=mb, max_seq_len=msl, use_cudagraph=cg)
                _ = eng.generate([workloads["humaneval"][0][0][:64]] * 2, max_new_tokens=4, allow_unverified_numerics=True)
                torch.cuda.synchronize()
                used_native_cfg = {"max_batch_size": mb, "max_seq_len": msl, "use_cudagraph": cg}
                print(f"[fig7][{args.model_label}][infergen_native] initialized with {used_native_cfg}", flush=True)
                break
            except Exception as e_init:
                print(f"[NOTE][{args.model_label}][infergen_native] init ({mb},{msl},cg={cg}) failed: {type(e_init).__name__}: {e_init}", flush=True)
                eng = None
                gc.collect()
                torch.cuda.empty_cache()
        if eng is None:
            raise RuntimeError("NativeBatchEngine failed all (max_batch_size, max_seq_len) configs")
        eos_set = {eos_id} if eos_id is not None else ()
        for wl, (prompts, max_out) in workloads.items():
            max_prompt = used_native_cfg["max_seq_len"] - max_out - 4
            clipped = [pr[:max_prompt] for pr in prompts]
            tps_rounds = []
            for r in range(args.rounds):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                outs = eng.generate(clipped, max_new_tokens=max_out, eos_ids=eos_set, allow_unverified_numerics=True)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                tot = sum(len(x) for x in outs)
                tps_rounds.append(round(tot / wall, 2))
                print(f"[fig7][{args.model_label}][infergen_native][{wl}] r{r+1}: {tot} tok / {wall:.2f}s = {tot/wall:.2f} tok/s", flush=True)
            native_res[wl] = {"median_tok_s": round(statistics.median(tps_rounds), 2), "round_tok_s": tps_rounds}
        native_res["_native_cfg"] = used_native_cfg
    except Exception as e:
        native_res = {"error": summarize_error(e)}
        print(f"[fig7][{args.model_label}][infergen_native] ERROR: {e}", flush=True)
    finally:
        del eng, prog, head, bf16_m
        gc.collect()
        torch.cuda.empty_cache()
    summary["systems"]["infergen_native"] = native_res

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== FIG7 OURO SUMMARY ({args.model_label}) ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
