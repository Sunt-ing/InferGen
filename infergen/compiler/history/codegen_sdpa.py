"""History kernel SDPA pattern matching and emission delegate."""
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
from infergen.compiler.history.synthesize import _query_row_box


@dataclass(frozen=True)
class SDPAChunkFallbackSpec:
    v_out: str
    vq: str
    vk: str
    vv: str
    vk_raw: str
    scale: float
    window: int
    gqa_arg: str
    k_from_kt: bool
    align_kt_c: str | None
    has_doc: bool
    tot_k: str
    tot_b: str
    doc_pairs: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class SDPARecordSpec:
    mm_node: Node
    out_node: Node
    qsh: Any
    vsh: Any
    k_kv_h: Any
    use_gqa: bool
    q_lines_snap: list[str]
    vq: str
    v_out: str
    v_mm: str
    tail_lns: list[str]
    v_final: str
    k_base: Node
    v_base: Node
    k_sq_lead: bool
    k_unsq_lead: bool
    v_sq_lead: bool
    v_unsq_lead: bool
    scale: float
    window: int
    subpositions: int
    k_from_kt: bool
    cast_out_dtype: Any
    out_head_dims: tuple[int, ...] | None


class SDPAEmitter:
    """Composed SDPA matcher and fast-path code emitter for _HistoryKernelCompiler."""

    def __init__(self, compiler: Any) -> None:
        self.c = compiler

    @staticmethod
    def _emit_narrow(lines: list[str], ind: str, cond: str, start: str, length: str, pairs: list[tuple[str, str, int]] | tuple[tuple[str, str, int], ...],
                     k_from_kt: bool, align_kt_c: str | None, vk_raw: str) -> None:
        narrowed = [
            (f'{ind}    {d} = {align_kt_c}({vk_raw}.narrow(-1, {start}, {length}))'
             if (k_from_kt and d == '_vk_w') else f'{ind}    {d} = {s}.narrow({dim}, {start}, {length})')
            for d, s, dim in pairs
        ]
        lines.extend([f'{ind}if {cond}:', *narrowed, f'{ind}else:', f'{ind}    {", ".join(p[0] for p in pairs)} = {", ".join(p[1] for p in pairs)}'])

    @staticmethod
    def _cm_expr(window: int, doc_term: str) -> str:
        return ' & '.join(p for p in ('(_k_idx <= _q_idx)', f'(_k_idx > _q_idx - {window})' if window > 0 else '', doc_term) if p)

    def _emit_chunk_fallback(self, lines: list[str], spec: SDPAChunkFallbackSpec) -> None:
        if spec.window > 0:
            lines.append(f'        _k_win = {spec.tot_k} if {spec.tot_k} <= {spec.tot_b} + {spec.window - 1} else {spec.tot_b} + {spec.window - 1}')
            self._emit_narrow(
                lines, '        ', f'_k_win < {spec.tot_k}', f'{spec.tot_k} - _k_win', '_k_win',
                spec.doc_pairs, spec.k_from_kt, spec.align_kt_c, spec.vk_raw,
            )
            k_len = '_k_win'
            dk_var = '_dk_w'
        else:
            lines.append(f'        _vk_w, _vv_w = {spec.vk}, {spec.vv}')
            k_len = spec.tot_k
            dk_var = '_dk_1d'
        chunk_k = (
            f'{spec.align_kt_c}({spec.vk_raw}.narrow(-1, _lo, _hi - _lo))'
            if spec.k_from_kt
            else f'{spec.vk}.narrow(-2, _lo, _hi - _lo)'
        )
        lines.extend([
            f'        _k_idx = torch.arange({k_len}, device=_dev)[None, :]',
            f'        _q_idx = torch.arange({k_len} - {spec.tot_b}, {k_len}, device=_dev)[:, None]',
            f'        _cm = {self._cm_expr(spec.window, f"(_dq_1d[:, None] == {dk_var}[None, :])" if spec.has_doc else "")}',
            f'        {spec.v_out} = F.scaled_dot_product_attention({spec.vq}, _vk_w, _vv_w, attn_mask=_cm, scale={spec.scale!r}{spec.gqa_arg})',
            '    else:',
            f'        _chunks, _q_base = [], {spec.tot_k} - {spec.tot_b}',
            f'        for _off in range(0, {spec.tot_b}, 512):',
            f'            _b = 512 if _off + 512 <= {spec.tot_b} else {spec.tot_b} - _off',
            '            _hi = _q_base + _off + _b',
            (f'            _lo = 0 if _q_base + _off < {spec.window - 1} else _q_base + _off - {spec.window - 1}' if spec.window > 0 else '            _lo = 0'),
            '            _k_idx = torch.arange(_lo, _hi, device=_dev)[None, :]',
            '            _q_idx = torch.arange(_q_base + _off, _hi, device=_dev)[:, None]',
            f'            _cm = {self._cm_expr(spec.window, "(_dq_1d[_off:_off + _b, None] == _dk_1d[None, _lo:_hi])" if spec.has_doc else "")}',
            f'            _chunks.append(F.scaled_dot_product_attention({spec.vq}.narrow(-2, _off, _b), '
            f'{chunk_k}, {spec.vv}.narrow(-2, _lo, _hi - _lo), attn_mask=_cm, scale={spec.scale!r}{spec.gqa_arg}))',
            f'        {spec.v_out} = torch.cat(_chunks, dim=-2)',
        ])

    def emit_sdpa_body(self, v_out, vq, vk, vv, vk_raw, scale, window, gqa_arg, k_from_kt, use_gqa, has_doc, cast_out_dtype=None) -> None:
        c = self.c
        lines = c.lines
        S = c.program.subpositions
        align_kt_c = None
        if k_from_kt:
            def _align_kt(t):
                t = t.transpose(-2, -1).contiguous()
                return t.view(t.shape)
            align_kt_c = c.add_const(_align_kt)
            vk = f'{align_kt_c}({vk_raw})'
        if cast_out_dtype is not None:
            cast_c = c.add_const(cast_out_dtype)
            if k_from_kt:
                lines.append(f'    _q_s, _k_s, _v_s, _kt_s = ({vq}).to({cast_c}), ({vk}).to({cast_c}), ({vv}).to({cast_c}), ({vk_raw}).to({cast_c})')
                vk_raw = '_kt_s'
            else:
                lines.append(f'    _q_s, _k_s, _v_s = ({vq}).to({cast_c}), ({vk}).to({cast_c}), ({vv}).to({cast_c})')
            vq, vk, vv = '_q_s', '_k_s', '_v_s'
        kv_pairs = [('_vk_w', vk, -2), ('_vv_w', vv, -2)]
        doc_pairs = tuple([*kv_pairs, ('_dk_w', '_dk_1d', 0)] if has_doc else kv_pairs)
        if S > 1:
            lines.extend([f'    _k_tot = {S} * kept', f'    _b_tot = {S} * block'])
            if not has_doc:
                lines.append('    if _dev.type == "cuda":')
                if window > 0:
                    lines.append(f'        _k_win = _k_tot if _k_tot <= _b_tot + {window - 1} else _b_tot + {window - 1}')
                    self._emit_narrow(lines, '        ', '_k_win < _k_tot', '_k_tot - _k_win', '_k_win', kv_pairs, k_from_kt, align_kt_c, vk_raw)
                    lines.append(f'        {v_out} = _native_causal_chunk_sdpa({vq}, _vk_w, _vv_w, scale={scale!r}, window={window})')
                else:
                    lines.append(f'        {v_out} = _native_causal_chunk_sdpa({vq}, {vk}, {vv}, scale={scale!r}, window=0)')
                lines.append('    elif _b_tot <= 512:')
            else:
                lines.append('    if _b_tot <= 512:')
            self._emit_chunk_fallback(lines, SDPAChunkFallbackSpec(
                v_out=v_out, vq=vq, vk=vk, vv=vv, vk_raw=vk_raw, scale=scale, window=window,
                gqa_arg=gqa_arg, k_from_kt=k_from_kt, align_kt_c=align_kt_c, has_doc=has_doc,
                tot_k='_k_tot', tot_b='_b_tot', doc_pairs=doc_pairs,
            ))
            return

        lines.append('    if block == 1:')
        if has_doc:
            if window > 0:
                self._emit_narrow(lines, '        ', f'kept > {window}', f'kept - {window}', str(window), doc_pairs, k_from_kt, align_kt_c, vk_raw)
            else:
                lines.append(f'        _vk_w, _vv_w, _dk_w = {vk}, {vv}, _dk_1d')
            lines.extend(['        _dm = _dq_1d[:, None] == _dk_w[None, :]',
                          f'        {v_out} = F.scaled_dot_product_attention({vq}, _vk_w, _vv_w, attn_mask=_dm, scale={scale!r}{gqa_arg})'])
        elif k_from_kt and not use_gqa:
            q_s = f'({vq} * {scale!r})' if scale != 1.0 else vq
            lines.append('        if _dev.type == "cpu":')
            if window > 0:
                self._emit_narrow(lines, '            ', f'kept > {window}', f'kept - {window}', str(window), [('_vkt_w', vk_raw, -1), ('_vv_w', vv, -2)], k_from_kt, align_kt_c, vk_raw)
            vkt_e, vv_e = ('_vkt_w', '_vv_w') if window > 0 else (vk_raw, vv)
            lines.extend([f'            {v_out} = torch.matmul(torch.softmax(torch.matmul({q_s}, {vkt_e}), dim=-1), {vv_e})', '        else:'])
            if window > 0:
                self._emit_narrow(lines, '            ', f'kept > {window}', f'kept - {window}', str(window), kv_pairs, k_from_kt, align_kt_c, vk_raw)
            vk_e, vv_e = ('_vk_w', '_vv_w') if window > 0 else (vk, vv)
            lines.append(f'            {v_out} = F.scaled_dot_product_attention({vq}, {vk_e}, {vv_e}, scale={scale!r}, is_causal=False)')
        else:
            if window > 0:
                self._emit_narrow(lines, '        ', f'kept > {window}', f'kept - {window}', str(window), kv_pairs, k_from_kt, align_kt_c, vk_raw)
            vk_e, vv_e = ('_vk_w', '_vv_w') if window > 0 else (vk, vv)
            lines.append(f'        {v_out} = F.scaled_dot_product_attention({vq}, {vk_e}, {vv_e}, scale={scale!r}, is_causal=False{gqa_arg})')

        if not has_doc and window == 0:
            lines.append('    elif block == kept:')
            if k_from_kt and not use_gqa:
                q_s = f'({vq} * {scale!r})' if scale != 1.0 else vq
                lines.extend([
                    '        if _dev.type == "cpu":',
                    '            _cm = torch.arange(kept, device=_dev)[None, :] <= torch.arange(kept, device=_dev)[:, None]',
                    f'            {v_out} = torch.matmul(torch.softmax(torch.matmul({q_s}, {vk_raw}).masked_fill(~_cm, float("-inf")), dim=-1), {vv})',
                    '        else:',
                    f'            {v_out} = F.scaled_dot_product_attention({vq}, {vk}, {vv}, scale={scale!r}, is_causal=True)',
                ])
            else:
                lines.append(f'        {v_out} = F.scaled_dot_product_attention({vq}, {vk}, {vv}, scale={scale!r}, is_causal=True{gqa_arg})')
            lines.extend([
                '    else:',
                '        if _dev.type == "cuda":',
                f'            {v_out} = _native_causal_chunk_sdpa({vq}, {vk}, {vv}, scale={scale!r}, window=0)',
                '        else:',
                '            _cm = torch.arange(kept, device=_dev)[None, :] <= torch.arange(kept - block, kept, device=_dev)[:, None]',
            ])
            if k_from_kt and not use_gqa:
                q_s = f'({vq} * {scale!r})' if scale != 1.0 else vq
                lines.append(f'            {v_out} = torch.matmul(torch.softmax(torch.matmul({q_s}, {vk_raw}).masked_fill(~_cm, float("-inf")), dim=-1), {vv})')
            else:
                lines.append(f'            {v_out} = F.scaled_dot_product_attention({vq}, {vk}, {vv}, attn_mask=_cm, scale={scale!r}{gqa_arg})')
            return

        if not has_doc and window > 0:
            lines.append('    elif _dev.type == "cuda":')
            lines.append(f'        _k_win = kept if kept <= block + {window - 1} else block + {window - 1}')
            self._emit_narrow(lines, '        ', '_k_win < kept', 'kept - _k_win', '_k_win', kv_pairs, k_from_kt, align_kt_c, vk_raw)
            lines.append(f'        {v_out} = _native_causal_chunk_sdpa({vq}, _vk_w, _vv_w, scale={scale!r}, window={window})')
        lines.append('    elif block <= 512:')
        self._emit_chunk_fallback(lines, SDPAChunkFallbackSpec(
            v_out=v_out, vq=vq, vk=vk, vv=vv, vk_raw=vk_raw, scale=scale, window=window,
            gqa_arg=gqa_arg, k_from_kt=k_from_kt, align_kt_c=align_kt_c, has_doc=has_doc,
            tot_k='kept', tot_b='block', doc_pairs=doc_pairs,
        ))

    def extract_sdpa_qk(self, scaled_node: Node, out_dtype: torch.dtype, out_full_sh: Any):
        c = self.c
        sym_t = (c.program.subpositions, 0, 0)
        scale, cur = 1.0, scaled_node
        while isinstance(cur, Node) and cur.op == 'call_function':
            nm = c.region.op_name(cur)
            if nm in ('aten.mul.Scalar', 'aten.mul.Tensor', 'aten.div.Scalar', 'aten.div.Tensor') and len(cur.args) == 2 and not cur.kwargs:
                a0, a1 = cur.args
                if type(a1) in (int, float) and math.isfinite(a1) and a1 > 0:
                    scale, cur = (scale / float(a1) if nm.startswith('aten.div.') else scale * float(a1)), a0
                    continue
                if nm.startswith('aten.mul.') and type(a0) in (int, float) and math.isfinite(a0) and a0 > 0:
                    scale, cur = scale * float(a0), a1
                    continue
            if (unwrapped := c.derived.unwrap_batch_view(cur, allow_dtype=False, stop_at_frontier=True)) is not cur:
                cur = unwrapped
                continue
            if (nm in _DTYPE_CAST and len(cur.args) >= 1 and isinstance(cur.args[0], Node)
                    and (cv := _tval(cur)) is not None and cv.dtype == torch.float32
                    and (pv := _tval(cur.args[0])) is not None and pv.dtype == out_dtype):
                cur = cur.args[0]
                continue
            break
        if not (isinstance(cur, Node) and cur.op == 'call_function' and c.region.op_name(cur) in MATRIX):
            return None
        q_node, kt_node = cur.args[:2]
        if not isinstance(q_node, Node) or not isinstance(kt_node, Node):
            return None
        k_from_kt, k_node = False, None
        kt_cur = kt_node if kt_node in c.frontier_index else c.derived.unwrap_batch_view(kt_node, allow_dtype=False, stop_at_frontier=True)
        if kt_cur in c.frontier_index:
            kt_sh = c.sym_shape(kt_cur)
            if len(kt_sh) >= 3 and kt_sh[-1] == sym_t:
                k_from_kt, k_node = True, kt_cur
        elif kt_cur.op == 'call_function':
            kt_op, rk = c.region.op_name(kt_cur), len(c.sym_shape(kt_cur))
            if ((kt_op == 'aten.transpose.int' and {int(kt_cur.args[1]) % rk, int(kt_cur.args[2]) % rk} == {rk - 2, rk - 1})
                    or (kt_op == 'aten.permute.default' and tuple(int(d) % rk for d in kt_cur.args[1]) == (*range(rk - 2), rk - 1, rk - 2))):
                k_node = c.derived.unwrap_batch_view(kt_cur.args[0], allow_dtype=False, stop_at_frontier=True)
        return None if k_node is None else (scale, q_node, k_node, k_from_kt)

    def _match_sdpa_pattern(self, out_node: Node, out_box: Any):
        c = self.c
        S, sym_t = c.program.subpositions, (c.program.subpositions, 0, 0)
        tail_ops = (*_COPY_ALIAS, *_DTYPE_CAST, *PERMUTE, *RESHAPE_OPERATORS, 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.dims')
        mm_node = out_node
        while isinstance(mm_node, Node) and mm_node not in c.frontier_index and mm_node.op == 'call_function' and c.region.op_name(mm_node) in tail_ops:
            mm_node = mm_node.args[0]
        if not (isinstance(mm_node, Node) and mm_node.op == 'call_function' and c.region.op_name(mm_node) in MATRIX):
            return None
        mm_sh = c.sym_shape(mm_node)
        if len(mm_sh) not in (3, 4) or mm_sh[-2] != sym_t:
            return None
        mm_box = _query_row_box(mm_sh, subpos=S)
        if mm_node is out_node and (out_box != mm_box or c.program.output_axis != len(out_box) - 2):
            return None
        probs_node, v_node = mm_node.args[:2]
        out_dtype, sm_node = mm_node.meta['val'].dtype, c.derived.unwrap_batch_view(probs_node, allow_dtype=True)
        if not (isinstance(sm_node, Node) and sm_node.op == 'call_function' and c.region.op_name(sm_node) in AXIS_SOFTMAX):
            return None
        p_rank, masked_node = len(c.sym_shape(sm_node)), sm_node.args[0]
        sm_in_dtype, sm_out_dtype = masked_node.meta['val'].dtype, sm_node.meta['val'].dtype
        if (int(sm_node.args[1]) % p_rank != p_rank - 1 or probs_node.meta['val'].dtype != out_dtype
                or sm_out_dtype not in (sm_in_dtype, torch.float32) or masked_node.op != 'call_function'):
            return None
        is_neg = lambda v: v == -math.inf or (type(v) in (int, float) and sm_in_dtype.is_floating_point and v <= torch.finfo(sm_in_dtype).min * 0.5)
        if (matched := c.derived.match_mask_clause(masked_node, is_neg, require_zero_kept=False)) is not None:
            window_doc, scaled_node = matched
        elif c.region.op_name(masked_node) == 'aten.add.Tensor' and len(masked_node.args) == 2 and not masked_node.kwargs:
            a, b = masked_node.args
            if (wb := c.derived.additive_causal_window_sdpa(b, is_neg)) is not None:
                window_doc, scaled_node = wb, a
            elif (wa := c.derived.additive_causal_window_sdpa(a, is_neg)) is not None:
                window_doc, scaled_node = wa, b
            else:
                return None
        else:
            return None
        if (qk := self.extract_sdpa_qk(scaled_node, out_dtype, mm_sh)) is None:
            return None
        scale, q_node, k_node, k_from_kt = qk
        q_node = c.derived.unwrap_batch_view(q_node, allow_dtype=False, stop_at_frontier=True)
        v_node = c.derived.unwrap_batch_view(v_node, allow_dtype=False, stop_at_frontier=True)
        vals = (_tval(q_node), _tval(k_node), _tval(v_node))
        if not (all(t is not None for t in vals) and vals[0].is_floating_point() and vals[0].dtype == vals[1].dtype == vals[2].dtype == out_dtype):
            return None
        cast_out_dtype = None
        qsh, ksh_raw, vsh = c.sym_shape(q_node), c.sym_shape(k_node), c.sym_shape(v_node)
        ksh = (ksh_raw[:-2] + (ksh_raw[-1], ksh_raw[-2])) if k_from_kt else ksh_raw
        if not (len(qsh) in (3, 4) and len(ksh) in (3, 4) and len(vsh) in (3, 4)
                and qsh[-2] == ksh[-2] == vsh[-2] == sym_t and qsh[-1] == ksh[-1] and mm_sh[-1] == vsh[-1]):
            return None
        return (mm_node, mm_sh, mm_box, window_doc, scale, q_node, k_node, v_node, k_from_kt, cast_out_dtype, qsh, ksh, vsh)

    def _record_sdpa_specs(self, spec: SDPARecordSpec) -> None:
        c = self.c
        h_kv_dim = spec.k_kv_h if spec.use_gqa else spec.qsh[-3]
        if not (all(d == (0, 0, 1) for d in spec.qsh[:-3])
                and all(dim[:2] == (0, 0) and dim[2] > 0 for dim in (h_kv_dim, spec.qsh[-1], spec.vsh[-1]))):
            return
        non_newest_f = {f'f{c.frontier_index[f]}' for f in c.program.frontier if not c.frontier_newest[f]}
        q_src = '\n'.join([*spec.q_lines_snap, spec.vq])
        tail_src = '\n'.join([*spec.tail_lns, spec.v_final])
        if not (set(re.findall(r'\bf\d+\b', q_src)).isdisjoint(non_newest_f)
                and set(re.findall(r'\bf\d+\b', tail_src)).isdisjoint(non_newest_f)):
            return
        is_raw_k = spec.subpositions == 1 and spec.k_base in c.frontier_index and not c.frontier_newest[spec.k_base] and not spec.k_sq_lead and not spec.k_unsq_lead
        is_raw_v = spec.subpositions == 1 and spec.v_base in c.frontier_index and not c.frontier_newest[spec.v_base] and not spec.v_sq_lead and not spec.v_unsq_lead
        if is_raw_k and is_raw_v and spec.mm_node is spec.out_node:
            c.paged_spec.append((
                spec.q_lines_snap, spec.vq, c.frontier_index[spec.k_base], c.frontier_index[spec.v_base],
                float(spec.scale), int(spec.window), int(h_kv_dim[2]), int(spec.qsh[-1][2]), int(spec.vsh[-1][2]),
                bool(spec.k_from_kt), spec.cast_out_dtype, spec.out_head_dims,
            ))
        elif not any('kept' in ln for ln in spec.q_lines_snap) and not any('kept' in ln for ln in spec.tail_lns):
            k_sp = (('raw', c.frontier_index[spec.k_base], bool(spec.k_from_kt)) if is_raw_k
                    else (None if spec.k_from_kt else c.derived.compile_derived_kv(spec.k_base, squeeze_lead=spec.k_sq_lead, unsqueeze_lead=spec.k_unsq_lead)))
            v_sp = (('raw', c.frontier_index[spec.v_base], False) if is_raw_v
                    else c.derived.compile_derived_kv(spec.v_base, squeeze_lead=spec.v_sq_lead, unsqueeze_lead=spec.v_unsq_lead))
            if k_sp is not None and v_sp is not None:
                c.static_sdpa_spec.append((
                    spec.q_lines_snap, spec.vq, spec.v_out, spec.v_mm,
                    spec.tail_lns, spec.v_final, k_sp, v_sp, float(spec.scale), int(spec.window), int(spec.subpositions),
                    bool(spec.k_from_kt), spec.cast_out_dtype, spec.out_head_dims,
                ))

    def _resolve_sdpa_gqa_and_leads(self, mm_sh, k_node, v_node, k_from_kt, qsh, ksh, vsh):
        c = self.c
        target_rank = len(qsh)
        k_sq_lead = len(ksh) == 4 and target_rank == 3
        k_unsq_lead = len(ksh) == 3 and target_rank == 4
        v_sq_lead = len(vsh) == 4 and target_rank == 3
        v_unsq_lead = len(vsh) == 3 and target_rank == 4
        if ((k_sq_lead and ksh[0] != (0, 0, 1)) or (v_sq_lead and vsh[0] != (0, 0, 1))
                or ((k_unsq_lead or v_unsq_lead) and qsh[0] != (0, 0, 1))):
            return None
        q_lead = qsh[:-2]
        out_head_dims = None
        if q_lead != mm_sh[:-2]:
            if not (all(d[:2] == (0, 0) and d[2] > 0 for d in (*q_lead, *mm_sh[:-2]))
                    and math.prod(d[2] for d in q_lead) == math.prod(d[2] for d in mm_sh[:-2])):
                return None
            out_head_dims = tuple(int(d[2]) for d in mm_sh[:-2])
        k_base, k_sq = (k_node, False) if k_from_kt else c.derived.unwrap_gqa(k_node)
        v_base, v_sq = c.derived.unwrap_gqa(v_node)
        k_kv_h = c.sym_shape(k_base)[-4 if k_sq else -3]
        v_kv_h = c.sym_shape(v_base)[-4 if v_sq else -3]
        q_unsq_for_gqa = (
            not k_from_kt and len(qsh) == 3 and k_sq_lead and v_sq_lead
            and k_base is not k_node and v_base is not v_node
            and k_kv_h == v_kv_h and qsh[-3][0] == 0 and qsh[-3][2] % k_kv_h[2] == 0
            and ksh[1:-2] == qsh[:-2] and vsh[1:-2] == qsh[:-2]
        )
        if q_unsq_for_gqa:
            k_sq_lead = v_sq_lead = False
            out_head_dims = None if mm_sh[:-2] == ((0, 0, 1), qsh[0]) else tuple(int(d[2]) for d in mm_sh[:-2])
        use_gqa = (
            not k_from_kt and not (k_sq_lead or k_unsq_lead or v_sq_lead or v_unsq_lead)
            and (len(qsh) == 4 or q_unsq_for_gqa) and k_base is not k_node and v_base is not v_node
            and k_kv_h == v_kv_h and qsh[-3][0] == 0 and qsh[-3][2] % k_kv_h[2] == 0
        )
        if not use_gqa:
            k_base, v_base, k_sq, v_sq = k_node, v_node, False, False
            k_lead = ksh[1:-2] if k_sq_lead else (((0, 0, 1), *ksh[:-2]) if k_unsq_lead else ksh[:-2])
            v_lead = vsh[1:-2] if v_sq_lead else (((0, 0, 1), *vsh[:-2]) if v_unsq_lead else vsh[:-2])
            if not (q_lead == k_lead == v_lead):
                return None
        return k_base, v_base, k_sq, v_sq, k_kv_h, k_sq_lead, k_unsq_lead, v_sq_lead, v_unsq_lead, q_unsq_for_gqa, use_gqa, out_head_dims

    def try_compile_sdpa(self, out_node: Node, out_box: Any):
        c = self.c
        if (matched := self._match_sdpa_pattern(out_node, out_box)) is None:
            return None
        mm_node, mm_sh, mm_box, (window, doc_pair), scale, q_node, k_node, v_node, k_from_kt, cast_out_dtype, qsh, ksh, vsh = matched
        resolved = self._resolve_sdpa_gqa_and_leads(mm_sh, k_node, v_node, k_from_kt, qsh, ksh, vsh)
        if resolved is None:
            return None
        k_base, v_base, k_sq, v_sq, k_kv_h, k_sq_lead, k_unsq_lead, v_sq_lead, v_unsq_lead, q_unsq_for_gqa, use_gqa, out_head_dims = resolved
        S = c.program.subpositions
        vq = c.compile_node(q_node, _query_row_box(qsh, subpos=S))
        if q_unsq_for_gqa:
            vq = c.emit(f'{vq}.unsqueeze(0)')
        q_lines_snap = list(c.lines)
        vk_raw = c.apply_lead_dim(c.compile_node(k_base, c.full_box(k_base)), k_sq_lead, k_unsq_lead)
        vk = f'{vk_raw}.transpose(-2, -1)' if k_from_kt else (f'{vk_raw}.squeeze(-3)' if k_sq else vk_raw)
        vv_raw = c.apply_lead_dim(c.compile_node(v_base, c.full_box(v_base)), v_sq_lead, v_unsq_lead)
        vv = f'{vv_raw}.squeeze(-3)' if v_sq else vv_raw
        gqa_arg = ', enable_gqa=True' if use_gqa else ''
        v_out = c.fresh()
        if doc_pair is not None:
            dq_node, dk_node = doc_pair
            vdq = c.compile_node(dq_node, _query_row_box(c.sym_shape(dq_node), subpos=S))
            vdk = c.compile_node(dk_node, c.full_box(dk_node))
            c.lines.extend([f'    _dq_1d = {vdq}.reshape(-1)', f'    _dk_1d = {vdk}.reshape(-1)'])
        self.emit_sdpa_body(v_out, vq, vk, vv, vk_raw, scale, window, gqa_arg, k_from_kt, use_gqa, doc_pair is not None, cast_out_dtype=cast_out_dtype)
        v_cur = c.emit(f'{v_out}.to({c.add_const(cast_out_dtype)})') if cast_out_dtype is not None else v_out
        if out_head_dims is not None:
            blk_expr = f'{S} * block' if S > 1 else 'block'
            v_cur = c.emit(f'{v_cur}.reshape({", ".join(str(d) for d in out_head_dims)}, {blk_expr}, -1)')
        v_mm = v_cur
        tail_lns = []
        v_final = v_cur
        if mm_node is not out_node:
            tail_start = len(c.lines)
            c.memo[(mm_node, mm_box)] = v_mm
            c._tail_stop = mm_node
            try:
                v_final = c.compile_node(out_node, out_box)
            finally:
                c._tail_stop = None
            tail_lns = list(c.lines[tail_start:])
        if doc_pair is None:
            self._record_sdpa_specs(SDPARecordSpec(
                mm_node=mm_node, out_node=out_node, qsh=qsh, vsh=vsh, k_kv_h=k_kv_h, use_gqa=use_gqa,
                q_lines_snap=q_lines_snap, vq=vq, v_out=v_out, v_mm=v_mm, tail_lns=tail_lns, v_final=v_final,
                k_base=k_base, v_base=v_base, k_sq_lead=k_sq_lead, k_unsq_lead=k_unsq_lead,
                v_sq_lead=v_sq_lead, v_unsq_lead=v_unsq_lead, scale=scale, window=window,
                subpositions=S, k_from_kt=k_from_kt, cast_out_dtype=cast_out_dtype, out_head_dims=out_head_dims,
            ))
        return v_final
