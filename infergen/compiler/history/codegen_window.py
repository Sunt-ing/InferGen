"""History kernel bounded-window synthesis and build() delegate."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS
from infergen.compiler.region import AXIS_SOFTMAX, MATRIX, PERMUTE
from infergen.compiler.history.analysis import _COPY_ALIAS, _DTYPE_CAST, _tval
from infergen.compiler.history.synthesize import _KernelAbort, _req


@dataclass(frozen=True)
class StaticSDPAEmitSpec:
    f_params: str
    q_lns: tuple[str, ...] | list[str]
    vq_var: str
    scale: float
    window: int
    k_trans: bool
    cast_suffix: str
    s_shape_suffix: str
    p_shape_suffix: str
    newest_dev: str | None
    allow_paged_bt: bool
    v_out_var: str | None = None
    v_mm_var: str | None = None
    tail_lns: tuple[str, ...] | list[str] = ()
    v_final_var: str | None = None
    tag: str = ''


def _bind_paged_kernel(base_paged, k_nm, v_nm):
    def _bound(owner, *args):
        return base_paged(owner, k_nm, v_nm, *args)
    return _bound


def _gather_slot_rows(pool, safe_slot_0d, k_idx, f_ax):
    cap = pool.shape[1 + f_ax]
    idx = [slice(None)] * pool.ndim
    idx[0] = safe_slot_0d.expand_as(k_idx)
    idx[1 + f_ax] = k_idx % cap
    out = pool[tuple(idx)]
    return out if f_ax == 0 else out.movedim(0, f_ax)


def _gather_batched_slot_rows(pool, safe_s_col, k_idx_2d, f_ax):
    cap = pool.shape[1 + f_ax]
    idx = [slice(None)] * pool.ndim
    idx[0] = safe_s_col
    idx[1 + f_ax] = k_idx_2d % cap
    out = pool[tuple(idx)]
    return out if f_ax == 0 else out.movedim(1, 1 + f_ax)


class WindowKernelBuilder:
    """Composed bounded-window detector and top-level kernel builder for _HistoryKernelCompiler."""

    def __init__(self, compiler: Any) -> None:
        self.c = compiler

    def _compile_ff_guard(self, comp: Any, *, reset_all: bool = False) -> list[str]:
        if not comp.program.finite_factors:
            return []
        ff_vars = []
        for factor, qax in comp.program.finite_factors:
            fsh = comp.sym_shape(factor)
            fbox = tuple((((1, -1, 0), (1, 0, 0)) if (qax is not None and i == qax) else ((0, 0, 0), d))
                         for i, d in enumerate(fsh))
            ff_vars.append(comp.compile_node(factor, fbox))
        ff_guard = list(comp.lines)
        for fv in ff_vars:
            ff_guard.extend([
                f'    if {fv}.is_cuda:',
                f"        torch._assert_async(torch.isfinite({fv}).all(), 'Causal history mixture requires finite query factors')",
                f'    elif not bool(torch.isfinite({fv}).all()):',
                "        raise FiniteDomainError('Causal history mixture requires finite query factors')",
            ])
        if reset_all:
            comp.reset_codegen()
        else:
            comp.lines.clear()
            comp.memo.clear()
        return ff_guard

    def _classify_softmax_window(self, n: Node, windows: list[int]):
        c = self.c
        sh = c.sym_shape(n)
        ax = int(n.args[1]) % len(sh)
        m_node = n.args[0]
        if ax != len(sh) - 1 or sh[-1] != (1, 0, 0) or not isinstance(m_node, Node) or m_node.op != 'call_function':
            return 'RAW_K'
        sm_in_dt = m_node.meta['val'].dtype
        is_neg = lambda v, _dt=sm_in_dt: v == -math.inf or (type(v) in (int, float) and _dt.is_floating_point and v <= torch.finfo(_dt).min * 0.5)
        matched = c.derived.match_mask_clause(m_node, is_neg, require_zero_kept=False)
        if matched is None:
            return 'RAW_K'
        (win, doc_pair), _ = matched
        if doc_pair is None and 1 <= win <= 512:
            windows.append(win)
            return ('MASKED_PROB', len(sh) - 1)
        return 'RAW_K'

    def _classify_matrix_state(self, n: Node, state: dict):
        c = self.c
        sa = state.get(n.args[0])
        sb = state.get(n.args[1])
        if sa is None or sb is None:
            return None
        if sa == 'Q' and sb == 'Q':
            return 'Q'
        if isinstance(sa, tuple) and sa[0] == 'MASKED_PROB' and sa[1] == len(c.sym_shape(n.args[0])) - 1:
            return 'OUT_CLEAN' if sb == 'RAW_K' and c.sym_shape(n.args[1])[-2] == (1, 0, 0) else None
        if sa == 'Q' and isinstance(sb, tuple) and sb[0] == 'MASKED_PROB' and sb[1] == len(c.sym_shape(n.args[1])) - 1:
            return ('MASKED_PROB', len(c.sym_shape(n)) - 1)
        if isinstance(sa, tuple) and sa[0] == 'MASKED_PROB' and sa[1] == len(c.sym_shape(n.args[0])) - 2 and sb == 'Q':
            return ('MASKED_PROB', len(c.sym_shape(n)) - 2)
        if sa in ('OUT_CLEAN', 'Q') and sb in ('OUT_CLEAN', 'Q'):
            return 'OUT_CLEAN'
        return 'RAW_K'

    def _classify_generic_state(self, n: Node, nm: str, state: dict):
        t_inps = [a for a in n.all_input_nodes if _tval(a) is not None]
        if not t_inps:
            return 'Q'
        st_inps = [state.get(a) for a in t_inps]
        if any(s is None for s in st_inps):
            return None
        if all(s == 'Q' for s in st_inps):
            return 'Q'
        if all(s in ('OUT_CLEAN', 'Q') for s in st_inps):
            return 'OUT_CLEAN'
        mp_inps = [s for s in st_inps if isinstance(s, tuple) and s[0] == 'MASKED_PROB']
        return self._propagate_masked_prob(n, nm, t_inps, st_inps, mp_inps, state)

    def find_bounded_window(self) -> int | None:
        c = self.c
        if c.program.subpositions != 1 or c.program.block not in (None, 1):
            return None
        if (c.program.future_mask_check is not None
                and not c.derived.is_pure_causal_future_mask(c.program.future_mask_check, c.program.future_mask_limit)):
            return None
        order = []
        seen = set()
        stack = [(c.program.output, False)]
        while stack:
            n, done = stack.pop()
            if done:
                order.append(n)
                continue
            if n in seen or not isinstance(n, Node) or _tval(n) is None:
                continue
            seen.add(n)
            stack.append((n, True))
            if n not in c.frontier_index and n.op == 'call_function':
                for inp in reversed(n.all_input_nodes):
                    if _tval(inp) is not None and inp not in seen:
                        stack.append((inp, False))
        state = {}
        windows = []
        for n in order:
            if n in c.frontier_index:
                state[n] = 'Q' if c.frontier_newest[n] else 'RAW_K'
            elif n.op == 'placeholder':
                state[n] = 'Q'
            elif n.op != 'call_function':
                return None
            else:
                nm = c.region.op_name(n)
                if nm in AXIS_SOFTMAX:
                    next_state = self._classify_softmax_window(n, windows)
                elif nm in MATRIX:
                    next_state = self._classify_matrix_state(n, state)
                else:
                    next_state = self._classify_generic_state(n, nm, state)
                if next_state is None:
                    return None
                state[n] = next_state
        return max(windows) if (windows and state.get(c.program.output) == 'OUT_CLEAN') else None

    def _propagate_masked_prob(self, n, nm, t_inps, st_inps, mp_inps, state):
        c = self.c
        if not (len(mp_inps) == 1 and all(s == 'Q' or s is mp_inps[0] for s in st_inps)):
            return 'RAW_K'
        k_ax, nsh = mp_inps[0][1], c.sym_shape(n)
        if nm in (*_COPY_ALIAS, *_DTYPE_CAST):
            return ('MASKED_PROB', k_ax)
        if nm in PERMUTE:
            rk = len(nsh)
            if nm == 'aten.transpose.int':
                perm = list(range(rk))
                a, b = int(n.args[1]) % rk, int(n.args[2]) % rk
                perm[a], perm[b] = perm[b], perm[a]
            elif nm == 'aten.permute.default':
                perm = [int(d) % rk for d in n.args[1]]
            else:
                perm = list(reversed(range(rk)))
            return ('MASKED_PROB', perm.index(k_ax))
        if nm == 'aten.unsqueeze.default':
            return ('MASKED_PROB', k_ax + int(int(n.args[1]) % len(nsh) <= k_ax))
        if nm in ('aten.squeeze.dim', 'aten.squeeze.dims'):
            psh = c.sym_shape(n.args[0])
            dropped = {int(a) % len(psh) for a in (n.args[1] if isinstance(n.args[1], (list, tuple)) else (n.args[1],))}
            if k_ax not in dropped:
                return ('MASKED_PROB', k_ax - sum(1 for d in dropped if d < k_ax and psh[d] == (0, 0, 1)))
        if nm in RESHAPE_OPERATORS:
            psh = c.sym_shape(n.args[0])
            sym_p = [i for i, d in enumerate(psh) if d == (1, 0, 0)]
            sym_n = [i for i, d in enumerate(nsh) if d == (1, 0, 0)]
            if len(sym_p) == len(sym_n) and k_ax in sym_p:
                return ('MASKED_PROB', sym_n[sym_p.index(k_ax)])
        if nm in ('aten.mul.Tensor', 'aten.mul.Scalar') and len(n.args) == 2 and not n.kwargs:
            mp_arg = next(a for a in t_inps if state.get(a) is mp_inps[0])
            return ('MASKED_PROB', k_ax + len(nsh) - len(c.sym_shape(mp_arg)))
        return 'RAW_K'

    def _build_vec_batched_window(self, win: int, fn_params: str):
        c = self.c
        v_comp = type(c)(c.program, static_window=win, batched_dim0=True)
        try:
            v_ff = self._compile_ff_guard(v_comp)
            v_out_box = tuple((((1, -1, 0), (1, 0, 0)) if i == c.program.output_axis else iv)
                              for i, iv in enumerate(v_comp.full_box(c.program.output)))
            v_out_var = v_comp.compile_node(c.program.output, v_out_box)
        except (_KernelAbort, RecursionError):
            return None
        v_rewritten = [re.sub(r'\bf(\d+)\.index_select\((\d+), _k_idx_lag\)', r'_gather_batched_slot_rows(f\1, _safe_s, _k_idx_lag, \2)', ln) for ln in v_comp.lines]
        v_fw_lines = [f'    _fw_{i} = _gather_batched_slot_rows(f{i}, _safe_s, _k_idx, {c.program.frontier_axes[i]})'
                      for i in sorted(v_comp.used_frontiers) if not v_comp.frontier_newest[c.program.frontier[i]]]
        v_newest_lines = [f'    f{i} = _fn_{i}.movedim({c.program.frontier_axes[i]}, 0).unsqueeze({c.program.frontier_axes[i] + 1})'
                          for i in range(len(c.program.frontier)) if v_comp.frontier_newest[c.program.frontier[i]]]
        out_ax, mask_ones = c.program.output_axis, ', '.join(['1'] * len(v_out_box))
        v_body = [
            f'def _fast_batched_static_window({fn_params}, _slot_ids, _seq_lens):',
            f'    kept = {win}', '    block = 1', '    _B = _slot_ids.shape[0]', '    _dev = _seq_lens.device',
            f'    _rel = torch.arange({win - 1}, -1, -1, dtype=torch.int64, device=_dev)',
            '    _safe_s = _slot_ids.clamp_min(0).unsqueeze(1)',
            '    _k_raw = (_seq_lens.unsqueeze(1) - 1) - _rel.unsqueeze(0)',
            '    _k_valid = _k_raw >= 0', '    _k_invalid = ~_k_valid', '    _k_idx = _k_raw.clamp_min(0)',
            *(['    _k_idx_lag = (_k_idx - 1).clamp_min(0)'] if v_comp.used_lag else []),
            *v_newest_lines, *v_fw_lines, *v_ff, *v_rewritten,
            f'    _slot_ok = (_slot_ids >= 0).view(_B, {mask_ones})',
            f'    _masked = torch.where(_slot_ok, {v_out_var}, 0)',
            f'    return _masked.squeeze({out_ax + 1}).movedim(0, {out_ax})',
        ]
        return v_comp.exec_fn(
            v_body, '_fast_batched_static_window', '<infergen_vec_batched_static_window_kernel>',
            {'_gather_batched_slot_rows': _gather_batched_slot_rows},
        )

    def build_static_window(self, win: int):
        c = self.c
        comp = type(c)(c.program, static_window=win)
        try:
            ff_guard = self._compile_ff_guard(comp)
            out_box = tuple((((1, -1, 0), (1, 0, 0)) if i == c.program.output_axis else iv)
                            for i, iv in enumerate(comp.full_box(c.program.output)))
            out_var = comp.compile_node(c.program.output, out_box)
        except (_KernelAbort, RecursionError):
            return None
        non_newest = tuple(i for i in sorted(comp.used_frontiers | comp.used_lag) if not comp.frontier_newest[c.program.frontier[i]])
        if not non_newest:
            return None
        f_params = ', '.join(f'f{i}' for i in range(len(c.program.frontier)))
        fw_lines = [f'    _fw_{i} = f{i}.index_select({c.program.frontier_axes[i]}, _k_idx)'
                    for i in sorted(comp.used_frontiers) if not comp.frontier_newest[c.program.frontier[i]]]
        body = [
            f'def _fast_static_window({f_params}, _pos_t):',
            f'    kept = {win}', '    block = 1', '    _dev = _pos_t.device',
            f'    _k_raw = _pos_t - torch.arange({win - 1}, -1, -1, dtype=torch.int64, device=_dev)',
            '    _k_valid = _k_raw >= 0', '    _k_invalid = ~_k_valid', '    _k_idx = _k_raw.clamp_min(0)',
            *(['    _k_idx_lag = (_k_idx - 1).clamp_min(0)'] if comp.used_lag else []),
            *fw_lines, *ff_guard, *comp.lines, f'    return {out_var}',
        ]
        static_fn = comp.exec_fn(body, '_fast_static_window', '<infergen_static_window_kernel>')

        fn_params = ', '.join((f'_fn_{i}' if comp.frontier_newest[c.program.frontier[i]] else f'f{i}') for i in range(len(c.program.frontier)))
        if (vec_fn := self._build_vec_batched_window(win, fn_params)) is not None:
            return ('static_window', static_fn, vec_fn, int(win), non_newest, bool(comp.used_lag))

        rewritten_lines = [re.sub(r'\bf(\d+)\.index_select\((\d+), _k_idx_lag\)', r'_gather_slot_rows(f\1, _safe_s, _k_idx_lag, \2)', ln) for ln in comp.lines]
        b_fw_lines = [f'        _fw_{i} = _gather_slot_rows(f{i}, _safe_s, _k_idx, {c.program.frontier_axes[i]})'
                      for i in sorted(comp.used_frontiers) if not comp.frontier_newest[c.program.frontier[i]]]
        b_newest_slice = [f'        f{i} = _fn_{i}.narrow({c.program.frontier_axes[i]}, _b, 1)'
                          for i in range(len(c.program.frontier)) if comp.frontier_newest[c.program.frontier[i]]]
        b_body = [
            f'def _fast_batched_static_window({fn_params}, _slot_ids, _seq_lens):',
            f'    kept = {win}', '    block = 1', '    _dev = _seq_lens.device',
            f'    _rel = torch.arange({win - 1}, -1, -1, dtype=torch.int64, device=_dev)', '    _outs = []',
            '    for _b in range(_slot_ids.shape[0]):',
            '        _slot = _slot_ids[_b]', '        _safe_s = _slot.clamp_min(0)',
            '        _k_raw = (_seq_lens[_b:_b + 1] - 1) - _rel',
            '        _k_valid = _k_raw >= 0', '        _k_invalid = ~_k_valid', '        _k_idx = _k_raw.clamp_min(0)',
            *(['        _k_idx_lag = (_k_idx - 1).clamp_min(0)'] if comp.used_lag else []),
            *b_newest_slice, *b_fw_lines, *('    ' + ln for ln in ff_guard), *('    ' + ln for ln in rewritten_lines),
            f'        _outs.append(torch.where(_slot >= 0, {out_var}, 0))',
            f'    return torch.cat(_outs, dim={c.program.output_axis})',
        ]
        batched_fn = comp.exec_fn(
            b_body, '_fast_batched_static_window', '<infergen_batched_static_window_kernel>',
            {'_gather_slot_rows': _gather_slot_rows},
        )
        return ('static_window', static_fn, batched_fn, int(win), non_newest, bool(comp.used_lag))

    def _emit_static_and_batched_sdpa(self, spec: StaticSDPAEmitSpec):
        c = self.c
        s_call = f'torch.ops.infergen.native_kv_decode({spec.vq_var}, _k_buf, _v_buf, _pos_t, {spec.scale!r}, {spec.window}, {spec.k_trans!r}){spec.cast_suffix}{spec.s_shape_suffix}'
        b_ext = f'torch.ops.infergen.native_batched_kv_decode_ext({spec.vq_var}, _k_pool, _v_pool, _slot_ids, _seq_lens, {spec.scale!r}, {spec.window}, {spec.k_trans!r}, _ring_mod, _bf){spec.cast_suffix}{spec.p_shape_suffix}'
        b_std = f'torch.ops.infergen.native_batched_kv_decode({spec.vq_var}, _k_pool, _v_pool, _slot_ids, _seq_lens, {spec.scale!r}, {spec.window}, {spec.k_trans!r}){spec.cast_suffix}{spec.p_shape_suffix}'
        b_pgd = f'torch.ops.infergen.native_paged_kv_decode({spec.vq_var}, _k_pool, _v_pool, _bt, _slot_ids, _seq_lens, {spec.scale!r}, {spec.window}, {spec.k_trans!r}, _bsize, _bf){spec.cast_suffix}{spec.p_shape_suffix}'
        if spec.v_out_var is None:
            s_mid = [f'    return {s_call}']
            b_mid = [
                *(['    if _bt is not None:',
                   '        _bf = _bad_flag if _bad_flag is not None else _k_pool.new_empty((0,), dtype=torch.int32)',
                   f'        return {b_pgd}'] if spec.allow_paged_bt else []),
                '    if _ring_mod or _bad_flag is not None:',
                '        _bf = _bad_flag if _bad_flag is not None else _k_pool.new_empty((0,), dtype=torch.int32)',
                f'        return {b_ext}',
                f'    return {b_std}',
            ]
        else:
            post = [f'    {spec.v_mm_var} = {spec.v_out_var}'] if spec.v_mm_var != spec.v_out_var else []
            s_mid = [f'    {spec.v_out_var} = {s_call}', *post, *spec.tail_lns, f'    return {spec.v_final_var}']
            b_mid = [
                '    if _ring_mod or _bad_flag is not None:',
                '        _bf = _bad_flag if _bad_flag is not None else _k_pool.new_empty((0,), dtype=torch.int32)',
                f'        {spec.v_out_var} = {b_ext}',
                '    else:',
                f'        {spec.v_out_var} = {b_std}',
                *post, *spec.tail_lns, f'    return {spec.v_final_var}',
            ]
        s_fn = c.exec_fn(
            [f'def _fast_static_decode({spec.f_params}, _k_buf, _v_buf, _pos_t):', '    block = 1', spec.newest_dev or '    _dev = _k_buf.device', *spec.q_lns, *s_mid],
            '_fast_static_decode', f'<infergen_static_{spec.tag}decode_kernel>',
        )
        b_fn = c.exec_fn(
            [f'def _fast_batched_decode({spec.f_params}, _k_pool, _v_pool, _slot_ids, _seq_lens, block, _ring_mod=False, _bt=None, _bsize=0, _bad_flag=None):',
             spec.newest_dev or '    _dev = _k_pool.device', *spec.q_lns, *b_mid],
            '_fast_batched_decode', f'<infergen_batched_{spec.tag}decode_kernel>',
        )
        return s_fn, b_fn

    def _compile_paged_and_static_sdpa(self, f_params: str) -> None:
        c = self.c
        q_lns, vq_var, k_idx, v_idx, sc, win, hkv, dq_dim, dv_dim, k_trans, cast_out_dt, out_hdims = c.paged_spec[0]
        k_nm = c.program.frontier[k_idx].name
        v_nm = c.program.frontier[v_idx].name
        cast_suffix = f'.to({c.add_const(cast_out_dt)})' if cast_out_dt is not None else ''
        p_shape_suffix = f'.reshape({", ".join(str(d) for d in out_hdims)}, block, -1)' if out_hdims is not None else ''
        s_shape_suffix = f'.reshape({", ".join(str(d) for d in out_hdims)}, 1, -1)' if out_hdims is not None else ''
        newest_dev = next((f'    _dev = f{i}.device' for i, f in enumerate(c.program.frontier) if c.frontier_newest[f]), None)
        if not k_trans:
            base_paged = c.exec_fn(
                [f'def _fast_paged_history(owner, _k_nm, _v_nm, {f_params}, kept, block):', newest_dev or '    _dev = owner.input_device', *q_lns,
                 f'    return owner._pool.paged_sdpa(owner, {vq_var}, _k_nm, _v_nm, kept, {sc!r}, {win}, {hkv}, {dq_dim}, {dv_dim}){cast_suffix}{p_shape_suffix}'],
                '_fast_paged_history', '<infergen_paged_history_kernel>',
            )
            c.program._paged_template = (base_paged, k_idx, v_idx)
            c.program._fast_paged_kernel = _bind_paged_kernel(base_paged, k_nm, v_nm)
            c.program._paged_kv_names = frozenset({k_nm, v_nm})
        if any('kept' in ln for ln in q_lns):
            return
        s_fn, b_fn = self._emit_static_and_batched_sdpa(StaticSDPAEmitSpec(
            f_params=f_params, q_lns=q_lns, vq_var=vq_var, scale=sc, window=win, k_trans=k_trans,
            cast_suffix=cast_suffix, s_shape_suffix=s_shape_suffix, p_shape_suffix=p_shape_suffix,
            newest_dev=newest_dev, allow_paged_bt=True,
        ))
        c.program._static_template = ('sdpa', s_fn, b_fn, k_idx, v_idx, win, k_trans)
        c.program._bind_static_template(c.program._static_template)
        _q_bad = ('kept', 'cumsum', 'softmax', 'mean', 'sum(', 'conv', 'matmul', 'bmm', 'sdpa')
        if not q_lns and vq_var.startswith('f') and vq_var[1:].isdigit():
            c.program._direct_sdpa = (int(vq_var[1:]), k_idx, v_idx, float(sc), cast_out_dt, int(win), bool(k_trans), None, out_hdims)
        elif all(not any(b in ln for b in _q_bad) for ln in q_lns):
            q_fn = c.exec_fn(
                [f'def _direct_q({f_params}, block):', newest_dev or '    _dev = f0.device', *q_lns, f'    return {vq_var}'],
                '_direct_q', '<infergen_direct_sdpa_q>',
            )
            c.program._direct_sdpa = (-1, k_idx, v_idx, float(sc), cast_out_dt, int(win), bool(k_trans), q_fn, out_hdims)
        else:
            c.program._direct_sdpa = None

    def _compile_derived_static_sdpa(self, f_params: str) -> None:
        c = self.c
        (q_lns, vq_var, v_out_var, v_mm_var, tail_lns, v_final_var,
         k_sp, v_sp, sc, win, subpos, k_trans, cast_out_dt, out_hdims) = c.static_sdpa_spec[0]
        cast_suffix = f'.to({c.add_const(cast_out_dt)})' if cast_out_dt is not None else ''
        s_blk = str(subpos) if subpos > 1 else '1'
        p_blk = f'{subpos} * block' if subpos > 1 else 'block'
        s_shape_suffix = f'.reshape({", ".join(str(d) for d in out_hdims)}, {s_blk}, -1)' if out_hdims is not None else ''
        p_shape_suffix = f'.reshape({", ".join(str(d) for d in out_hdims)}, {p_blk}, -1)' if out_hdims is not None else ''
        newest_dev = next((f'    _dev = f{i}.device' for i, f in enumerate(c.program.frontier) if c.frontier_newest[f]), None)
        s_fn, b_fn = self._emit_static_and_batched_sdpa(StaticSDPAEmitSpec(
            f_params=f_params, q_lns=q_lns, vq_var=vq_var, scale=sc, window=win, k_trans=k_trans,
            cast_suffix=cast_suffix, s_shape_suffix=s_shape_suffix, p_shape_suffix=p_shape_suffix,
            newest_dev=newest_dev, allow_paged_bt=False, v_out_var=v_out_var, v_mm_var=v_mm_var,
            tail_lns=tail_lns, v_final_var=v_final_var, tag='derived_',
        ))
        c.program._static_template = ('sdpa_derived', s_fn, b_fn, k_sp, v_sp, win, subpos, k_trans)
        c.program._bind_static_template(c.program._static_template)

    def build(self):
        c = self.c
        fm_guard, ff_guard = [], []
        try:
            if (c.program.future_mask_check is not None
                    and not c.derived.is_pure_causal_future_mask(c.program.future_mask_check, c.program.future_mask_limit)):
                _req(c.program.subpositions == 1)
                fm_full = c.full_box(c.program.future_mask_check)
                _req(len(fm_full) >= 2)
                fm_var = c.compile_node(c.program.future_mask_check, fm_full[:-2] + (((0, 0, 0), (1, -1, 0)), ((1, -1, 0), (1, 0, 0))))
                fm_guard = ['    if kept > block:', *('    ' + ln for ln in c.lines),
                            f'        if not bool(({fm_var} <= {c.add_const(c.program.future_mask_limit)}).all()):',
                            "            raise FiniteDomainError('Causal mask lost its exclusion constant at old-query/new-key coordinates')"]
                c.reset_codegen()
            ff_guard = self._compile_ff_guard(c, reset_all=True)
            out_box = tuple((((1, -1, 0), (1, 0, 0)) if i == c.program.output_axis else iv) for i, iv in enumerate(c.full_box(c.program.output)))
            try:
                out_var = c.sdpa.try_compile_sdpa(c.program.output, out_box)
            except _KernelAbort:
                out_var = None
            if out_var is None:
                c.reset_codegen()
                out_var = c.compile_node(c.program.output, out_box)
        except (_KernelAbort, RecursionError):
            return None

        from infergen.kernels import native_causal_chunk_sdpa as _native_causal_chunk_sdpa
        f_params = ', '.join(f'f{i}' for i in range(len(c.program.frontier)))
        body = [f'def _fast_history({f_params}, kept, block):', '    _dev = f0.device', *fm_guard, *ff_guard, *c.lines, f'    return {out_var}']
        ns = dict(c.consts, _native_causal_chunk_sdpa=_native_causal_chunk_sdpa)
        exec(compile('\n'.join(body), '<infergen_history_kernel>', 'exec'), ns)
        if c.paged_spec and not fm_guard:
            self._compile_paged_and_static_sdpa(f_params)
        elif c.static_sdpa_spec and not fm_guard:
            self._compile_derived_static_sdpa(f_params)
        elif not fm_guard and (bw := self.find_bounded_window()) is not None:
            if (tmpl := self.build_static_window(bw)) is not None:
                c.program._static_template = tmpl
                c.program._bind_static_template(tmpl)
        return ns['_fast_history']
