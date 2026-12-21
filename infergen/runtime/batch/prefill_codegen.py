"""Packed multi-sequence prefill graph codegen."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.fx import Node

import infergen.kernels.custom_ops  # noqa: F401 - register infergen custom ops
from infergen.compiler.program import (
    CodeBuilder,
    CodegenAbort,
    Program,
    classify_frontier_retention,
    collect_ring_specs,
    compute_window_limits,
    emit_source_bound_batched_read,
    format_tuple_expr,
    history_demand_ok,
    stream_axis,
    validate_gated_delta_init,
)
from infergen.runtime.batch.helpers import (
    _batch_fast_op,
    _batched_source_bound_read,
    _collect_ring_fills,
    _packed_gd_prefill,
    _packed_ring_deposit,
    _packed_source_row_prefill,
    _unwrap_program,
)
from infergen.runtime.batch.varlen_helpers import (
    _detect_equal_len_sdpa,
    _packed_dkv_deposit_v2,
    _packed_gd_prefill_v2,
    _packed_history_prefill_v2,
    _packed_kv_deposit_v2,
    _packed_ring_deposit_v2,
    _packed_source_row_prefill_v2,
)


@dataclass
class _PackedPrefillState:
    cb: CodeBuilder
    inner: Program
    region: Any
    window_limits: dict[str, int]
    kv_modes: Any
    dkv_modes: Any
    block_size: int
    ring_specs: list[tuple[str, int, int, Any]]
    ring_index: dict[str, int]
    kv_index: dict[str, int] = field(default_factory=dict)
    kv_specs: list[tuple[str, int, int | None]] = field(default_factory=list)
    derived_kv_specs: list[tuple[Any, ...]] = field(default_factory=list)
    deposited_names: set[str] = field(default_factory=set)
    gd_specs: list[tuple[str, Any, int]] = field(default_factory=list)


def _emit_prefill_source_row(st: _PackedPrefillState, node: Node, detail: dict[str, Any]) -> None:
    if not isinstance(detail, dict) or detail.get('prefix') is not None:
        raise CodegenAbort()
    src_node = detail['source']
    if st.region.source_bound(src_node):
        emit_source_bound_batched_read(st.cb, node, detail, 'pos_packed')
        return
    base_name = src_node.name
    if base_name not in st.ring_index:
        raise CodegenAbort()
    _, b_axis, _span, _fill = st.ring_specs[st.ring_index[base_name]]
    st.cb.emit(
        f'_packed_source_row_prefill_v2({st.cb.ensure(src_node)}, seg_starts, seg_lens, cu_seqlens, max_seqlen, {st.cb.add_const(detail)}, {b_axis}, _packed_source_row_fallback)',
        node,
    )


def _emit_prefill_derived_kv(st: _PackedPrefillState, node: Node, static_spec: tuple[Any, ...]) -> None:
    _, k_sp, v_sp, _win, subpos, _k_trans = static_spec
    for side_tag, sp_side in (('k', k_sp), ('v', v_sp)):
        if sp_side[0] != 'derived':
            continue
        _, all_nms, _dir_nms, _lag_nms, init_fn, _step_fn, bsh, dt, dev = sp_side
        if any(nm not in st.kv_index for nm in all_nms):
            raise CodegenAbort()
        all_kis = tuple(st.kv_index[nm] for nm in all_nms)
        didx = len(st.derived_kv_specs)
        st.derived_kv_specs.append((f'{node.name}__{side_tag}', all_kis[0], all_kis, int(subpos), init_fn, bsh, dt, dev))
        src_fvs_expr = format_tuple_expr([st.cb.ensure(st.region.nodes[nm]) for nm in all_nms])
        src_axes = tuple(st.kv_specs[ki][1] for ki in all_kis)
        d_ring = (st.dkv_modes is not None and didx < len(st.dkv_modes) and st.dkv_modes[didx] == 'ring')
        st.cb.emit_stmt(
            f'_packed_dkv_deposit_v2({st.cb.add_const(init_fn)}, dkv_{didx}, {src_fvs_expr}, {src_axes!r}, {int(subpos)}, {len(bsh) - 2}, seg_starts, seg_lens, slot_ids_list, {d_ring!r})'
        )


def _emit_prefill_history(st: _PackedPrefillState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    fast_k = sub._get_fast_kernel()
    if fast_k is None or not all(history_demand_ok(sub, f, sub.band) for f in detail['frontier']):
        raise CodegenAbort()
    f_vars: list[str] = []
    for front in detail['frontier']:
        fv = st.cb.ensure(front)
        fname, faxis = front.name, st.inner.bank_axes[front.name]
        if fname not in st.deposited_names:
            st.deposited_names.add(fname)
            ret_kind, wlim = classify_frontier_retention(st.inner, fname, st.window_limits)
            if ret_kind == 'kv':
                kidx = len(st.kv_specs)
                st.kv_index[fname] = kidx
                st.kv_specs.append((fname, faxis, wlim))
                km = st.kv_modes[kidx] if (st.kv_modes is not None and kidx < len(st.kv_modes)) else 'dense'
                st.cb.emit_stmt(
                    f'_packed_kv_deposit_v2({fv}, kv_{kidx}, seg_starts, seg_lens, cu_seqlens, max_seqlen, slot_ids_list, slot_ids_t, {faxis}, {km!r}, block_table, {st.block_size})'
                )
        f_vars.append(fv)
    static_spec = getattr(sub, '_static_decode_spec', None)
    if static_spec is not None and static_spec[0] == 'sdpa_derived':
        _emit_prefill_derived_kv(st, node, static_spec)
    fk_c = st.cb.add_const(fast_k)
    faxes_c = st.cb.add_const(tuple(st.inner.bank_axes[f.name] for f in detail['frontier']))
    eq_c = st.cb.add_const(_detect_equal_len_sdpa(sub))
    v = st.cb.emit(
        f'_packed_history_prefill_v2({fk_c}, {faxes_c}, {sub.output_axis}, {eq_c}, {format_tuple_expr(f_vars)}, seg_starts, seg_lens, cu_seqlens, max_seqlen)',
        node,
    )
    st.cb.record_hist_ok(v)


def _emit_prefill_gated_delta(st: _PackedPrefillState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    init_st = validate_gated_delta_init(
        sub, required_attrs=('step_chunk', 'step_slot_batch', 'initialize'), require_b1_dim0=True,
    )
    gidx, n_st = len(st.gd_specs), len(init_st)
    st.gd_specs.append((node.name, sub, n_st))
    pool_tuple = format_tuple_expr([f'gd_{gidx}_{j}' for j in range(n_st)])
    v = st.cb.emit(
        f'_packed_gd_prefill_v2({st.cb.add_const(sub)}, {st.cb.ensure(detail["source"])}, seg_starts, seg_lens, cu_seqlens, max_seqlen, slot_ids_list, slot_ids_t, {pool_tuple}, _packed_gd_fallback)',
        node,
    )
    st.cb.record_hist_ok(v)


def _compile_packed_prefill(
    program: Any,
    head: Any,
    parallel_linears: Any,
    *,
    kv_modes: Any = None,
    dkv_modes: Any = None,
    block_size: int = 0,
) -> dict[str, Any] | None:
    """Compile a dynamic-length packed multi-prompt prefill function."""
    inner = _unwrap_program(program)
    if (not isinstance(inner, Program) or inner.block is not None
            or inner.region.terminal_output
            or stream_axis(inner.region, inner.output) != 0
            or inner.prelude != 0 or head is None):
        return None
    region = inner.region
    ring_fills = _collect_ring_fills(inner)
    if ring_fills is None or (collected := collect_ring_specs(inner, fills=ring_fills)) is None:
        return None
    ring_specs, ring_index = collected

    cb = CodeBuilder(
        region, inner, dim_expr='T', input_var='x_packed',
        extra_consts={
            '_batched_source_bound_read': _batched_source_bound_read,
            '_packed_kv_deposit_v2': _packed_kv_deposit_v2,
            '_packed_dkv_deposit_v2': _packed_dkv_deposit_v2,
            '_packed_history_prefill_v2': _packed_history_prefill_v2,
            '_packed_source_row_prefill_v2': _packed_source_row_prefill_v2,
            '_packed_source_row_fallback': _packed_source_row_prefill,
            '_packed_ring_deposit_v2': _packed_ring_deposit_v2,
            '_packed_ring_fallback': _packed_ring_deposit,
            '_packed_gd_prefill_v2': _packed_gd_prefill_v2,
            '_packed_gd_fallback': _packed_gd_prefill,
        },
    )
    st = _PackedPrefillState(
        cb=cb, inner=inner, region=region, window_limits=compute_window_limits(inner),
        kv_modes=kv_modes, dkv_modes=dkv_modes, block_size=int(block_size),
        ring_specs=ring_specs, ring_index=ring_index,
    )

    try:
        cb.run_schedule(
            {
                'source_row': lambda _i, n, _s, d: _emit_prefill_source_row(st, n, d),
                'history': lambda _i, n, s, d: _emit_prefill_history(st, n, s, d),
                'gated_delta': lambda _i, n, s, d: _emit_prefill_gated_delta(st, n, s, d),
            },
            op_resolver=_batch_fast_op,
            parallel_linears=parallel_linears,
            view_as_reshape=True,
            unpack_linears=True,
            position_emitter=lambda n, d: cb.emit_position(n, d, inner.input_device, 'pos_packed', prelude=0, skip_int64_noop=True),
        )
        out_v = cb.ensure(inner.output)
        for ridx, (base_name, b_axis, span, fill) in enumerate(ring_specs):
            fill_c = 'None' if fill is None else cb.add_const(fill)
            cb.emit_stmt(
                f'_packed_ring_deposit_v2({cb.ensure(region.nodes[base_name])}, ring_{ridx}, seg_starts, seg_lens, cu_seqlens, slot_ids_list, slot_ids_t, {b_axis}, {span}, {fill_c}, _packed_ring_fallback)'
            )
    except CodegenAbort:
        return None

    cb.emit_stmt(f'_out_ok = torch.isfinite({out_v}).all()')
    hist_ret = '_hist_ok' if cb.has_direct_history else '_out_ok'
    last_v = cb.emit(f'{out_v}.index_select(0, last_indices)')
    tok_v = cb.emit(f'{cb.add_const(head)}({last_v}).argmax(dim=-1).reshape(last_indices.shape[0])')
    ret_items = [tok_v, hist_ret, '_out_ok']
    all_params = [
        'x_packed', 'pos_packed', 'seg_starts', 'seg_lens', 'cu_seqlens', 'max_seqlen',
        'slot_ids_list', 'slot_ids_t', 'last_indices', 'block_table',
        *(f'kv_{i}' for i in range(len(st.kv_specs))),
        *(f'dkv_{i}' for i in range(len(st.derived_kv_specs))),
        *(f'ring_{i}' for i in range(len(st.ring_specs))),
        *(f'gd_{gidx}_{j}' for gidx, (_nm, _sub, n_st) in enumerate(st.gd_specs) for j in range(n_st)),
    ]
    fn = cb.compile_fn(
        '_packed_prefill', all_params, f'({", ".join(ret_items)})',
        filename='<infergen_native_packed_prefill>', preamble=('    T = x_packed.shape[0]',), ret_items=ret_items,
    )
    return {
        'fn': fn, 'kv_specs': st.kv_specs, 'derived_kv_specs': st.derived_kv_specs,
        'ring_specs': st.ring_specs, 'gd_specs': st.gd_specs,
    }
