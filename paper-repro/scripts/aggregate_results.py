"""Aggregate and cross-check all InferGen paper reproduction JSONs against arXiv:2612.18018v1."""
from __future__ import annotations

import json
import math
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RES = WS / "results"


def load(rel: str):
    p = RES / rel
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    print("=" * 80)
    print("1. TABLE 1 & FIGURE 8(a-b): Recompute vs Incremental (RTX 5090, BF16, 8x128)")
    print("=" * 80)
    paper_t1 = {
        "Qwen3-8B": {"512": (50.9, 20.11, 10.8, 4.7), "2048": (194.0, 5.28, 11.9, 16.3), "8192": (1136.9, 0.90, 17.4, 65.5)},
        "LFM2-2.6B": {"512": (18.3, 55.88, 4.2, 4.4), "2048": (62.5, 16.39, 4.5, 13.7), "8192": (274.8, 3.73, 6.1, 44.8)},
    }
    for m, inc_f in [("Qwen3-8B", "table1_fig8/Qwen3-8B-inc-and-fig8c.json"), ("LFM2-2.6B", "table1_fig8/LFM2-2.6B-inc-and-fig8d.json")]:
        rec = load(f"table1_fig8/{m}-recompute.json")
        inc = load(inc_f)
        for L in ("512", "2048", "8192"):
            r = rec["recompute_torch_compile"][L] if rec else None
            i = inc["table1_and_fig8ab"]["infergen_incremental_native"][L] if inc else None
            pr, pt, pi, px = paper_t1[m][L]
            if r and i:
                sp = r["median_latency_s"] / i["median_latency_s"]
                print(
                    f"  {m:10s} L={L:4s} | Recomp: {r['median_latency_s']:7.2f}s ({r['throughput_tok_s']:5.2f} tok/s) [paper {pr:6.1f}s / {pt:5.2f}] "
                    f"| Inc: {i['median_latency_s']:6.2f}s [paper {pi:4.1f}s] | Speedup: {sp:5.2f}x [paper {px:4.1f}x]"
                )

    print("\n" + "=" * 80)
    print("2. FIGURE 8(c-d): Engine Kernel Mapping Off vs On (16x2048, 128 out, eager)")
    print("=" * 80)
    for m, f, paper_str in [
        ("Qwen3-8B", "table1_fig8/Qwen3-8B-fig8c.json", "Paper bs1: 33.7s->25.2s (1.34x), bs16: 31.8s->4.2s (7.52x)"),
        ("LFM2-2.6B", "table1_fig8/LFM2-2.6B-fig8d.json", "Paper bs1: 15.3s->11.4s (1.35x), bs16: 14.1s->1.5s (9.17x)"),
    ]:
        d = load(f)
        if d:
            k = d["fig8cd_kernel_ablation"]
            o1, n1 = k["off_hf_dynamic_cache_eager"]["bs1"]["median_latency_s"], k["on_infergen_vllm_eager"]["bs1"]["median_latency_s"]
            o16, n16 = k["off_hf_dynamic_cache_eager"]["bs16"]["median_latency_s"], k["on_infergen_vllm_eager"]["bs16"]["median_latency_s"]
            print(f"  {m:10s} | bs1: {o1:.2f}s->{n1:.2f}s ({k['speedup_bs1']:.2f}x) | bs16: {o16:.2f}s->{n16:.2f}s ({k['speedup_bs16']:.2f}x) | {paper_str}")

    print("\n" + "=" * 80)
    print("3. FIGURE 6: Mature Engine-Supported Models (InferGen-vLLM vs Native vLLM)")
    print("=" * 80)
    paper_f6 = {
        "Qwen3-8B": (0.99, 1.00, 1.01),
        "Qwen3-30B-A3B": (1.05, 1.00, 1.00),
        "Qwen3.5-4B": (1.03, 0.97, 0.98),
        "Zamba2-2.7B": (1.04, 1.00, 0.97),
        "LFM2-2.6B": (0.97, 0.99, 0.98),
        "Gemma3n-E2B": (1.03, 0.98, 1.03),
    }
    all_ratios = []
    for m in paper_f6:
        d = load(f"fig6/{m}.json")
        if not d:
            print(f"  {m:15s} | PENDING")
            continue
        r = d["ratio_infergen_vs_native"]
        nv = d["native_vllm"]["workloads"]
        ig = d["infergen_vllm"]["workloads"]
        ga = d.get("greedy_agreement", {})
        parts = []
        for idx, wl in enumerate(("sharegpt", "humaneval", "govreport")):
            ratio = r[wl]
            all_ratios.append(ratio)
            parts.append(f"{wl[:2].upper()}: {nv[wl]['median_tok_s']:.1f} vs {ig[wl]['median_tok_s']:.1f} ({ratio:.4f}x, p={paper_f6[m][idx]:.2f}x, 1st={ga.get(wl,{}).get('first_token_match','?')})")
        print(f"  {m:15s} | " + " | ".join(parts))
    if all_ratios:
        gm = math.exp(sum(math.log(x) for x in all_ratios) / len(all_ratios))
        print(f"  Geomean across {len(all_ratios)} completed pairs: {gm:.4f}x (min={min(all_ratios):.4f}x, max={max(all_ratios):.4f}x)")
    nc = load("fig6/Qwen3-8B-nocompile.json")
    q8 = load("fig6/Qwen3-8B.json")
    if nc and q8:
        print("  [Ablation] Qwen3-8B compile_model=False vs native vLLM:")
        for wl in ("sharegpt", "humaneval", "govreport"):
            if wl not in nc["infergen_vllm"]["workloads"]:
                continue
            v0 = q8["native_vllm"]["workloads"][wl]["median_tok_s"]
            v1 = nc["infergen_vllm"]["workloads"][wl]["median_tok_s"]
            print(f"    {wl:10s}: {v1:.2f} vs native {v0:.2f} ({v1/v0:.4f}x, {(v1/v0 - 1)*100:+.2f}%)")

    print("\n" + "=" * 80)
    print("4. FIGURE 7: Unsupported Models (Ouro-2.6B, Ouro-1.4B, NanoGPT #41, NanoGPT #85)")
    print("=" * 80)
    for m in ("Ouro-2.6B", "Ouro-1.4B", "NanoGPT41", "NanoGPT85"):
        d = load(f"fig7/{m}.json")
        if not d:
            print(f"  {m:12s} | PENDING")
            continue
        print(f"  {m}:")
        for sys_k, sys_v in d["systems"].items():
            if "error" in sys_v:
                print(f"    {sys_k:24s}: ERROR -> {sys_v['error'][:100]}")
            else:
                vals = [
                    (f"{wl}={sys_v[wl]['median_tok_s']:.2f}" if "median_tok_s" in sys_v[wl] else f"{wl}=OOM/ERR")
                    for wl in ("sharegpt", "humaneval", "govreport") if wl in sys_v
                ]
                extra = {k: v for k, v in sys_v.items() if k.startswith("_")}
                print(f"    {sys_k:24s}: " + ", ".join(vals) + (f" {extra}" if extra else ""))
        nat_d = load(f"fig7/{m}-native.json")
        if nat_d and isinstance(nat_d.get("best_native"), dict):
            bn = nat_d["best_native"]
            vals = [
                (f"{wl}={bn[wl]['median_tok_s']:.2f}" if "median_tok_s" in bn[wl] else f"{wl}=OOM/ERR")
                for wl in ("sharegpt", "humaneval", "govreport") if wl in bn
            ]
            print(f"    {'infergen_native(detail)':24s}: " + ", ".join(vals) + f" {bn.get('_config', {})}")

    print("\n" + "=" * 80)
    print("5. FIGURE 9: Native Prefix Recovery & COW (Rust scheduler)")
    print("=" * 80)
    for m in ("Qwen3-8B", "LFM2-2.6B"):
        d = load(f"fig9/{m}.json")
        if d:
            print(f"  {m} (recoverability={d.get('recoverability')}, length_bound={d.get('length_bound_items_count')}):")
            for wl, wv in d["workloads"].items():
                no_c = wv["none_paged"]
                ca = wv["auto_cow_paged"]
                dc = wv.get("none_dense_copy", {})
                sp = no_c["wall_s"] / ca["wall_s"] if ca["wall_s"] else 0
                st = ca.get("prefix_stats", {})
                print(
                    f"    {wl:15s}: none_paged={no_c['wall_s']:.2f}s dense={dc.get('wall_s', 0):.2f}s -> cow={ca['wall_s']:.2f}s ({sp:.2f}x) "
                    f"| exact={wv.get('exact_match_hits')} hits={st.get('hits')}/{st.get('requests')} tok_hit={st.get('token_hit_rate', 0)*100:.1f}% "
                    f"cow_restores={st.get('cow_restores')} evict_snap={st.get('evictions_snapshots')}"
                )

    print("\n" + "=" * 80)
    print("6. FIGURE 10(a-b): Gemma3n-E2B Shared KV vs Independent KV (256 MiB & 1024 MiB)")
    print("=" * 80)
    f10ab = load("fig10/Gemma3n-E2B-shared-kv.json")
    if f10ab:
        print(f"  Gemma3n-E2B plan: {f10ab.get('total_attn_layers')} attn layers, {f10ab.get('physical_kv_banks_shared')} physical KV banks ({f10ab.get('shared_kv_layers')} shared)")
        for bname, bd in f10ab.get("budgets", {}).items():
            sh, ind, nv = bd.get("shared_kv", {}), bd.get("independent_kv", {}), bd.get("native_vllm", {})
            sp = (sh.get("median_tok_s", 0) / ind.get("median_tok_s", 1)) if ind.get("median_tok_s") else 0
            print(
                f"  {bname:7s}: indep={ind.get('median_tok_s')} tok/s ({ind.get('max_concurrency_x')}x) -> "
                f"shared={sh.get('median_tok_s')} tok/s ({sh.get('max_concurrency_x')}x, {sp:.3f}x vs indep) | "
                f"native={nv.get('median_tok_s')} tok/s ({nv.get('max_concurrency_x')}x) | "
                f"1st_tok={bd.get('shared_vs_indep_first_tok_match')}/{bd.get('shared_vs_native_first_tok_match')}"
            )

    print("\n" + "=" * 80)
    print("6b. FIGURE 10(c): LFM2-2.6B Retained Cache (Auto O(w) vs Full)")
    print("=" * 80)
    inc_l = load("table1_fig8/LFM2-2.6B-inc-and-fig8d.json")
    fp32_l = load("table1_fig8/LFM2-2.6B-fig10c-fp32.json")
    if inc_l:
        for L in ("512", "2048", "8192"):
            r = inc_l["table1_and_fig8ab"]["retention_by_length"][L]
            true_full_conv_bf16 = r["full_history_bounded_mib"] / 3.0
            true_full_bf16 = true_full_conv_bf16 + r["unbounded_mib"]
            ratio_bf16 = true_full_bf16 / r["total_auto_mib"]
            print(f"  BF16 L={L:4s}: auto={r['total_auto_mib']:.3f} MiB (conv={r['bounded_mib']:.3f} + attn={r['unbounded_mib']:.3f}) vs full={true_full_bf16:.3f} MiB -> {ratio_bf16:.2f}x")
    if fp32_l:
        for L in ("512", "2048", "8192"):
            r = fp32_l[L]
            full_conv_fp32 = 22 * int(L) * 2048 * 4 / 1048576
            full_tot_fp32 = full_conv_fp32 + r["unbounded_mib"]
            print(f"  FP32 L={L:4s}: auto={r['auto_total_mib']:.3f} MiB (conv={r['bounded_mib']:.3f} + attn={r['unbounded_mib']:.3f}) vs full={full_tot_fp32:.3f} MiB -> {full_tot_fp32/r['auto_total_mib']:.2f}x [Paper: 16.3/64.3/256.3 vs 104/416/1664 = 6.4-6.5x]")

    print("\n" + "=" * 80)
    print("7. FIGURE 11(a-d): Cross-GPU & Cross-Engine Portability")
    print("=" * 80)
    for f in ("fig11/Qwen3-8B-5090.json", "fig11/Qwen3-8B-H200.json", "fig11/LFM2-2.6B-5090.json", "fig11/LFM2-2.6B-H200.json"):
        d = load(f)
        if d:
            nv = d["native_vllm"]["workloads"]["govreport"]["median_tok_s"]
            ig = d["infergen_vllm"]["workloads"]["govreport"]["median_tok_s"]
            print(f"  GPU {d['model_label']:22s}: native={nv:7.2f} vs infergen={ig:7.2f} ({d['ratio_infergen_vs_native']['govreport']:.4f}x)")
    for m in ("Qwen3-8B", "LFM2-2.6B"):
        for eng, suf in [("sglang", "sglang"), ("hf(sdpa)", "hf")]:
            n = load(f"fig11/{m}-{suf}-native.json")
            i = load(f"fig11/{m}-{suf}-infergen.json") or load(f"fig11/{m}-{suf}-infergen-sdpa.json")
            if n and i:
                parts = []
                for wl in ("sharegpt", "govreport"):
                    vn = n["workloads"][wl]["median_tok_s"]
                    vi = i["workloads"][wl]["median_tok_s"]
                    parts.append(f"{wl}={vn:.2f} vs {vi:.2f} ({vi/vn:.4f}x)")
                print(f"  Engine {m:10s} {eng:9s}: " + " | ".join(parts))

    print("\n" + "=" * 80)
    print("8. TABLE 5: Cold Compilation Time (median of 3 runs, empty cache, B=1 L=16)")
    print("=" * 80)
    paper_t5 = {
        "Qwen3-8B": (6.7, 7.5),
        "Qwen3-30B-A3B": (40.8, 15.1),
        "Qwen3.5-4B": (12.7, 14.4),
        "Zamba2-2.7B": (6.3, 12.9),
        "LFM2-2.6B": (4.6, 5.4),
        "Gemma3n-E2B": (13.7, 10.6),
        "Ouro-2.6B": (21.4, 26.2),
        "Ouro-1.4B": (None, None),
        "NanoGPT41": (3.0, 3.8),
        "NanoGPT85": (4.8, 4.5),
    }
    for m, (pn, pv) in paper_t5.items():
        d = load(f"table5/{m}.json")
        if not d:
            print(f"  {m:15s} | PENDING [paper native={pn}s, vllm={pv}s]")
            continue
        nat = d.get("native", {})
        vl = d.get("vllm", {})
        print(f"  {m:15s} | Native: {nat.get('median_total_s')}s ({nat.get('mode') or nat.get('error','')[:30]}) [p={pn}s] | vLLM: {vl.get('median_total_s')}s [p={pv}s]")


if __name__ == "__main__":
    main()
