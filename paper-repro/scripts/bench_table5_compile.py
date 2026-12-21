"""Reproduce Paper Table 5: Cold compilation time across all 9 evaluated models.

Methodology matching Paper Table 5 caption:
- Median of 3 runs, empty caches (fresh subprocess + fresh cache dir per run)
- Batch 1, length 16
- Excludes model loading
- Reports Native Total (s) + mode (derived / replay) and InferGen-vLLM Total (s)
  with breakdown into Capture / Plan / Emit.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_helper import public_ckpt_id, resolve_hf_checkpoint, summarize_error


def _load_model(model_key: str, ckpt: str | None, trust_remote_code: bool):
    import torch
    if model_key == "NanoGPT41":
        from nanogpt_models import NanoGPT41
        return NanoGPT41(dynamic_rope=True).eval(), 50304, True
    if model_key == "NanoGPT85":
        from nanogpt_models import NanoGPT85
        return NanoGPT85(dynamic_rope=True).eval(), 50304, True
    from transformers import AutoModelForCausalLM
    path = resolve_hf_checkpoint(ckpt)
    m = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", trust_remote_code=trust_remote_code
    ).eval()
    vsz = getattr(m.config, "vocab_size", None) or getattr(getattr(m.config, "text_config", None), "vocab_size", None)
    return m, int(vsz), False


def _run_one(args):
    import torch
    from torch import nn

    torch.set_num_threads(args.threads)
    model, vocab_size, is_custom = _load_model(args.model, args.ckpt, args.trust_remote_code)
    example = torch.arange(16, dtype=torch.long) % vocab_size

    result = {"model": args.model, "target": args.target, "run": args.run_idx}
    if args.target == "native":
        from infergen.planning import synthesize_forward

        if is_custom:
            target_mod = model
            ext_libs = ()
        else:
            class _HFTrunk(nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def forward(self, tokens: torch.Tensor) -> torch.Tensor:
                    out = self.inner.model(tokens.unsqueeze(0), use_cache=False)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    return out.last_hidden_state.squeeze(0)

            target_mod = _HFTrunk(model).eval()
            ext_libs = ("transformers",)

        t0 = time.perf_counter()
        try:
            prog = synthesize_forward(
                target_mod, example, max_length=args.max_length, external_libraries=ext_libs
            )
            dt = time.perf_counter() - t0
            desc = prog.describe()
            result.update(ok=True, total_s=round(dt, 3), mode=desc.get("mode"))
        except Exception as e:
            result.update(ok=False, total_s=round(time.perf_counter() - t0, 3), error=summarize_error(e))
    else:
        from infergen.backends import vllm as vllm_backend
        from infergen.backends.vllm import emission as vllm_em
        import infergen.acceleration.lowering as acc_lowering
        import infergen.compiler.capture as comp_capture

        # Lightweight timing wrappers (in-memory only, no repo edits)
        timings = {"cap_s": 0.0, "lower_s": 0.0, "emit_s": 0.0}
        orig_lower = vllm_em.lower
        orig_render = vllm_em._render_and_validate_package

        # Also wrap capture_model / export if present in lowering
        orig_capture_fn = getattr(comp_capture, "capture_graph", None)
        if orig_capture_fn is not None:
            def timed_cap(*a, **kw):
                tc0 = time.perf_counter()
                try:
                    return orig_capture_fn(*a, **kw)
                finally:
                    timings["cap_s"] += time.perf_counter() - tc0
            comp_capture.capture_graph = timed_cap

        def timed_lower(*a, **kw):
            tl0 = time.perf_counter()
            try:
                return orig_lower(*a, **kw)
            finally:
                timings["lower_s"] += time.perf_counter() - tl0

        def timed_render(*a, **kw):
            te0 = time.perf_counter()
            try:
                return orig_render(*a, **kw)
            finally:
                timings["emit_s"] += time.perf_counter() - te0

        vllm_em.lower = timed_lower
        vllm_em._render_and_validate_package = timed_render

        with tempfile.TemporaryDirectory() as td:
            t0 = time.perf_counter()
            try:
                arch = "InferGen" + "".join(c for c in args.model if c.isalnum())
                p = vllm_backend.emit(
                    td, model, example, architecture=arch, max_length=args.max_length,
                    compile_model=True, allow_unverified_numerics=is_custom,
                )
                total = time.perf_counter() - t0
                plan_s = max(0.0, timings["lower_s"] - timings["cap_s"])
                # Emit includes post-lower passes + _render_and_validate_package
                emit_total = max(0.0, total - timings["lower_s"])
                result.update(
                    ok=bool(p is not None),
                    total_s=round(total, 3),
                    cap_s=round(timings["cap_s"], 3),
                    plan_s=round(plan_s, 3),
                    lower_s=round(timings["lower_s"], 3),
                    emit_s=round(emit_total, 3),
                    render_validate_s=round(timings["emit_s"], 3),
                )
            except Exception as e:
                result.update(ok=False, total_s=round(time.perf_counter() - t0, 3), error=summarize_error(e))

    print("RESULT_JSON=" + json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--target", choices=("both", "native", "vllm"), default="both")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--run-idx", type=int, default=0)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    if args.worker:
        _run_one(args)
        return

    targets = ["native", "vllm"] if args.target == "both" else [args.target]
    summary = {"model": args.model, "ckpt": public_ckpt_id(args.ckpt), "rounds": args.rounds, "threads": args.threads}
    for tgt in targets:
        runs = []
        for r in range(args.rounds):
            with tempfile.TemporaryDirectory(prefix=f"ig_t5_{args.model}_{tgt}_r{r}_") as cache_dir:
                env = dict(os.environ)
                env["TORCHINDUCTOR_CACHE_DIR"] = str(Path(cache_dir) / "inductor")
                env["TRITON_CACHE_DIR"] = str(Path(cache_dir) / "triton")
                env["OMP_NUM_THREADS"] = str(args.threads)
                env["MKL_NUM_THREADS"] = str(args.threads)
                env["CUDA_VISIBLE_DEVICES"] = ""
                cmd = [
                    sys.executable, __file__, "--worker",
                    "--model", args.model, "--target", tgt,
                    "--run-idx", str(r), "--max-length", str(args.max_length),
                    "--threads", str(args.threads),
                ]
                if args.ckpt:
                    cmd += ["--ckpt", args.ckpt]
                if args.trust_remote_code:
                    cmd.append("--trust-remote-code")
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                parsed = None
                for line in proc.stdout.splitlines():
                    if line.startswith("RESULT_JSON="):
                        parsed = json.loads(line[len("RESULT_JSON="):])
                if parsed is None:
                    parsed = {"ok": False, "returncode": proc.returncode, "error": summarize_error(proc.stderr)}
                runs.append(parsed)
                print(f"[Table5][{args.model}][{tgt}][r{r+1}/{args.rounds}] {parsed}", flush=True)
                if not parsed.get("ok"):
                    break
        ok_runs = [x for x in runs if x.get("ok")]
        agg = {"runs": runs}
        if ok_runs:
            agg["median_total_s"] = round(statistics.median([x["total_s"] for x in ok_runs]), 3)
            if tgt == "native":
                agg["mode"] = ok_runs[0].get("mode")
            else:
                agg["median_lower_s"] = round(statistics.median([x["lower_s"] for x in ok_runs]), 3)
                agg["median_emit_s"] = round(statistics.median([x["emit_s"] for x in ok_runs]), 3)
                agg["median_cap_s"] = round(statistics.median([x["cap_s"] for x in ok_runs]), 3)
                agg["median_plan_s"] = round(statistics.median([x["plan_s"] for x in ok_runs]), 3)
        summary[tgt] = agg

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Table 5 Summary ({args.model}) ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
