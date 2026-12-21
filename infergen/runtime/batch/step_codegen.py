"""Static-shape bucketed step graph codegen."""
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
    _peephole_fusions,
    _replay_layout_axis,
    collect_ring_specs,
    compute_window_limits,
    emit_source_bound_batched_read,
    format_tuple_expr,
    get_static_history_spec,
    history_demand_ok,
    register_history_frontiers,
    stream_axis,
    validate_gated_delta_init,
    validate_scan_shape,
    validate_static_history_group,
)
from infergen.compiler.program.fusions import _collect_parallel_linears
from infergen.runtime.batch.helpers import (
    _batch_fast_op,
    _batched_generic_history_step,
    _batched_lag1_gather,
    _batched_recurrence_step,
    _batched_ring_update_inplace,
    _batched_scan_step,
    _batched_source_bound_read,
    _batched_source_row_read,
    _collect_ring_fills,
    _fallback_batched_kv_write,
    _get_batched_history_kernel,
    _has_batched_kv_write_op,
    _unwrap_program,
)
from infergen.runtime.batch.varlen_helpers import _batched_source_row_fused


def _batched_source_row_step(base_val, ring_pool, slot_ids, detail, b_axis, span, update_state):
    res = _batched_source_row_fused(base_val, ring_pool, slot_ids, detail, b_axis, span, update_state)
    if res is not None:
        return res
    out = _batched_source_row_read(base_val, ring_pool, slot_ids, detail, b_axis, span)
    if update_state:
        _batched_ring_update_inplace(base_val, ring_pool, slot_ids, b_axis, span)
    return out


@dataclass
class _BatchStepState:
    cb: CodeBuilder
    inner: Program
    region: Any
    B: int
    window_limits: dict[str, int]
    use_native_kv_write: bool
    has_paged_kv: bool
    use_flag: bool
    kv_modes: Any
    dkv_modes: Any
    block_size: int
    ring_specs: list[tuple[str, int, int, Any]]
    ring_index: dict[str, int]
    ring_readers: dict[str, int]
    ring_updated_inline: set[int] = field(default_factory=set)
    kv_index: dict[str, int] = field(default_factory=dict)
    kv_specs: list[tuple[str, int, int | None]] = field(default_factory=list)
    derived_kv_specs: list[tuple[Any, ...]] = field(default_factory=list)
    front_new_var: dict[str, str] = field(default_factory=dict)
    deposited_names: set[str] = field(default_factory=set)
    gd_specs: list[tuple[str, Any, int]] = field(default_factory=list)
    fixed_specs: list[tuple[str, str, int, tuple[Any, ...]]] = field(default_factory=list)
    used_bad_flag: bool = False
    has_kv_writes: bool = False
    has_exotic_history: bool = False

    def kv_mode(self, kidx: int) -> str:
        return self.kv_modes[kidx] if (self.kv_modes is not None and kidx < len(self.kv_modes)) else 'dense'

    def dkv_mode(self, didx: int) -> str:
        return self.dkv_modes[didx] if (self.dkv_modes is not None and didx < len(self.dkv_modes)) else 'dense'


def _emit_single_kv_write(st: _BatchStepState, fv: str, kidx: int, faxis: int) -> None:
    km = st.kv_mode(kidx)
    if km == 'paged':
        st.cb.emit_stmt(
            f'torch.ops.infergen.native_paged_kv_pair_write({fv}, {fv}, kv_{kidx}, kv_{kidx}, block_table, slot_ids, _write_pos, {faxis}, {st.block_size})'
        )
    elif km == 'ring':
        st.cb.emit_stmt(
            f'torch.ops.infergen.native_batched_kv_write_ring({fv}, kv_{kidx}, slot_ids, _write_pos, {faxis})'
        )
    elif st.use_native_kv_write:
        st.cb.emit_stmt(
            f'torch.ops.infergen.native_batched_kv_write({fv}, kv_{kidx}, slot_ids, _write_pos, {faxis})'
        )
    else:
        st.cb.emit_stmt(f'_fallback_batched_kv_write({fv}, kv_{kidx}, slot_ids, _write_pos, {faxis})')


def _validate_fast_batched_history(st: _BatchStepState, static_spec: tuple[Any, ...]) -> bool:
    spec_kind = static_spec[0]
    if spec_kind == 'sdpa':
        _, k_nm, v_nm, _win, _k_trans = static_spec
        return (
            validate_static_history_group((k_nm, v_nm), st.kv_index, st.kv_specs) is not None
            and st.kv_mode(st.kv_index[k_nm]) == st.kv_mode(st.kv_index[v_nm])
        )
    if spec_kind == 'sdpa_derived':
        _, k_sp, v_sp, _win, _subpos, _k_trans = static_spec
        if any(
            sp[0] != 'raw' and any(st.kv_specs[st.kv_index[lnm]][2] is not None for lnm in sp[3] if lnm in st.kv_index)
            for sp in (k_sp, v_sp)
        ):
            return False
        nms = [nm for sp in (k_sp, v_sp) for nm in ((sp[1],) if sp[0] == 'raw' else sp[1])]
        return validate_static_history_group(nms, st.kv_index, st.kv_specs) is not None
    if spec_kind == 'static_window':
        _, _win, non_newest_nms, uses_lag = static_spec
        return validate_static_history_group(non_newest_nms, st.kv_index, st.kv_specs, disallow_window=uses_lag) is not None
    return False


def _emit_batch_sdpa_derived(
    st: _BatchStepState,
    node: Node,
    static_spec: tuple[Any, ...],
    arg_vars: list[str],
    bkern_c: str,
) -> tuple[str, bool]:
    _, k_sp, v_sp, _win, subpos, _k_trans = static_spec
    side_bufs: list[str] = []
    side_ring = False
    for side_tag, sp_side in (('k', k_sp), ('v', v_sp)):
        if sp_side[0] == 'raw':
            ki_s = st.kv_index[sp_side[1]]
            side_bufs.append(f'kv_{ki_s}')
            side_ring = side_ring or (st.kv_mode(ki_s) == 'ring')
            continue
        _, all_nms, dir_nms, lag_nms, init_fn, step_fn, bsh, dt, dev = sp_side
        all_kis = tuple(st.kv_index[nm] for nm in all_nms)
        didx = len(st.derived_kv_specs)
        st.derived_kv_specs.append((f'{node.name}__{side_tag}', all_kis[0], all_kis, int(subpos), init_fn, bsh, dt, dev))
        step_args = [st.front_new_var[nm] for nm in dir_nms]
        for lnm in lag_nms:
            lki = st.kv_index[lnm]
            step_args.append(st.cb.emit(f'_batched_lag1_gather(kv_{lki}, slot_ids, _write_pos, {st.kv_specs[lki][1]})'))
        v_dnew = st.cb.emit(f'{st.cb.add_const(step_fn)}({", ".join(step_args)})')
        dkv_ax = len(bsh) - 2
        st.has_kv_writes = True
        d_ring = (st.dkv_mode(didx) == 'ring')
        side_ring = side_ring or d_ring
        if d_ring:
            st.cb.emit_stmt(f'torch.ops.infergen.native_batched_kv_write_ring({v_dnew}, dkv_{didx}, slot_ids, _write_pos, {dkv_ax})')
        elif st.use_native_kv_write:
            st.cb.emit_stmt(f'torch.ops.infergen.native_batched_kv_write({v_dnew}, dkv_{didx}, slot_ids, _write_pos, {dkv_ax})')
        else:
            st.cb.emit_stmt(f'_fallback_batched_kv_write({v_dnew}, dkv_{didx}, slot_ids, _write_pos, {dkv_ax})')
        side_bufs.append(f'dkv_{didx}')
    bf_expr = '_bad_flag' if st.use_flag else 'None'
    if side_ring or st.use_flag:
        v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, {side_bufs[0]}, {side_bufs[1]}, slot_ids, kv_lens, {st.B}, {side_ring!r}, None, 0, {bf_expr})', node)
        return v, st.use_flag
    v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, {side_bufs[0]}, {side_bufs[1]}, slot_ids, kv_lens, {st.B})', node)
    return v, False


def _emit_batch_history(st: _BatchStepState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    batched_kern, static_spec, fast_k = _get_batched_history_kernel(sub), get_static_history_spec(sub), sub._get_fast_kernel()
    can_fast_batched = (batched_kern is not None and static_spec is not None)
    can_generic_history = (
        sub.block in (None, 1)
        and all(history_demand_ok(sub, f, sub.band) for f in detail['frontier'])
    )
    if not can_fast_batched and not can_generic_history:
        raise CodegenAbort()

    arg_vars, new_deposits = register_history_frontiers(
        st.cb, st.inner, sub, detail,
        kv_index=st.kv_index, kv_specs=st.kv_specs, deposited_names=st.deposited_names,
        window_limits=st.window_limits, front_new_var=st.front_new_var,
    )
    if new_deposits:
        st.has_kv_writes = True

    paired_written: set[str] = set()
    if can_fast_batched and static_spec[0] == 'sdpa' and st.use_native_kv_write:
        _, k_nm, v_nm, _win, k_trans = static_spec
        if not k_trans and k_nm in new_deposits and v_nm in new_deposits and k_nm != v_nm:
            ki, kfv, kax = new_deposits[k_nm]
            vi, vfv, vax = new_deposits[v_nm]
            km_k, km_v = st.kv_mode(ki), st.kv_mode(vi)
            if kax == vax and km_k == km_v:
                if km_k == 'paged':
                    st.cb.emit_stmt(f'torch.ops.infergen.native_paged_kv_pair_write({kfv}, {vfv}, kv_{ki}, kv_{vi}, block_table, slot_ids, _write_pos, {kax}, {st.block_size})')
                else:
                    st.cb.emit_stmt(f'torch.ops.infergen.native_batched_kv_pair_write({kfv}, {vfv}, kv_{ki}, kv_{vi}, slot_ids, _write_pos, {kax}, {km_k == "ring"!r})')
                paired_written.update((k_nm, v_nm))
    for fname, (kidx, fv, faxis) in new_deposits.items():
        if fname not in paired_written:
            _emit_single_kv_write(st, fv, kidx, faxis)

    if can_fast_batched and not _validate_fast_batched_history(st, static_spec):
        can_fast_batched = False
        if not can_generic_history:
            raise CodegenAbort()

    checked_in_kernel = False
    if can_fast_batched:
        bkern_c, spec_kind = st.cb.add_const(batched_kern), static_spec[0]
        if spec_kind == 'sdpa':
            _, k_nm, v_nm, _win, _k_trans = static_spec
            ki, vi = st.kv_index[k_nm], st.kv_index[v_nm]
            km, bf_expr = st.kv_mode(ki), ('_bad_flag' if st.use_flag else 'None')
            if km == 'paged':
                v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, kv_{ki}, kv_{vi}, slot_ids, kv_lens, {st.B}, False, block_table, {st.block_size}, {bf_expr})', node)
                checked_in_kernel = st.use_flag
            elif km == 'ring' or st.use_flag:
                v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, kv_{ki}, kv_{vi}, slot_ids, kv_lens, {st.B}, {km == "ring"!r}, None, 0, {bf_expr})', node)
                checked_in_kernel = st.use_flag
            else:
                v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, kv_{ki}, kv_{vi}, slot_ids, kv_lens, {st.B})', node)
        elif spec_kind == 'sdpa_derived':
            v, checked_in_kernel = _emit_batch_sdpa_derived(st, node, static_spec, arg_vars, bkern_c)
        else:
            v = st.cb.emit(f'{bkern_c}({", ".join(arg_vars)}, slot_ids, kv_lens)', node)
    else:
        st.has_exotic_history = True
        fk_c = 'None' if fast_k is None else st.cb.add_const(fast_k)
        sub_c = st.cb.add_const(sub)
        faxes_c = st.cb.add_const(tuple(st.inner.bank_axes[f.name] for f in detail['frontier']))
        fmodes_c = st.cb.add_const(tuple(
            'newest' if sub.demand.get(f) == ('newest', 1) else st.kv_mode(st.kv_index[f.name])
            for f in detail['frontier']
        ))
        bt_expr = 'block_table' if st.has_paged_kv else 'None'
        v = st.cb.emit(
            f'_batched_generic_history_step({fk_c}, {sub_c}, {sub.band!r}, {faxes_c}, {fmodes_c}, {sub.output_axis}, {format_tuple_expr(arg_vars)}, slot_ids, kv_lens, {st.B}, {bt_expr}, {st.block_size})',
            node,
        )
    if checked_in_kernel:
        st.used_bad_flag = True
    else:
        st.cb.record_hist_ok(v)


def _emit_batch_source_row(st: _BatchStepState, node: Node, detail: dict[str, Any]) -> None:
    if not isinstance(detail, dict) or detail.get('prefix') is not None:
        raise CodegenAbort()
    src_node = detail['source']
    if st.region.source_bound(src_node):
        emit_source_bound_batched_read(st.cb, node, detail, 'pos_vec')
        return
    base_name = src_node.name
    if base_name not in st.ring_index:
        raise CodegenAbort()
    ridx = st.ring_index[base_name]
    _, b_axis, span, _fill = st.ring_specs[ridx]
    if detail.get('offsets'):
        src_meta = src_node.meta.get('val')
        if not isinstance(src_meta, torch.Tensor):
            raise CodegenAbort()
        out_t_axis = _replay_layout_axis(src_meta.ndim, detail.get('layout'), b_axis)
        if out_t_axis is None or out_t_axis == detail['channel_axis']:
            raise CodegenAbort()
    src_v, det_c = st.cb.ensure(src_node), st.cb.add_const(detail)
    if st.ring_readers.get(base_name, 0) == 1 and bool(detail.get('offsets')):
        st.ring_updated_inline.add(ridx)
        st.cb.emit(f'_batched_source_row_step({src_v}, ring_{ridx}, slot_ids, {det_c}, {b_axis}, {span}, True)', node)
    else:
        st.cb.emit(f'_batched_source_row_read({src_v}, ring_{ridx}, slot_ids, {det_c}, {b_axis}, {span})', node)


def _emit_batch_gated_delta(st: _BatchStepState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    init_st = validate_gated_delta_init(sub, required_attrs=('step_slot_batch', 'initialize'), require_b1_dim0=True)
    gidx, n_st = len(st.gd_specs), len(init_st)
    st.gd_specs.append((node.name, sub, n_st))
    pool_tuple = format_tuple_expr([f'gd_{gidx}_{j}' for j in range(n_st)])
    v = st.cb.emit(f'{st.cb.add_const(sub)}.step_slot_batch({st.cb.ensure(detail["source"])}, {pool_tuple}, slot_ids)', node)
    st.cb.record_hist_ok(v)


def _emit_batch_recurrence(st: _BatchStepState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    if not (hasattr(sub, 'body') and hasattr(sub, 'initialize')):
        raise CodegenAbort()
    with torch.inference_mode(False), torch.no_grad():
        init_ts = sub.initialize()
    if not isinstance(init_ts, (tuple, list)) or not init_ts or any(not isinstance(t, torch.Tensor) for t in init_ts):
        raise CodegenAbort()
    out_ax = stream_axis(st.region, node)
    f_axes = tuple(stream_axis(st.region, fr) for fr in detail['frontier'])
    if out_ax is None or any(ax is None for ax in f_axes):
        raise CodegenAbort()
    fidx, n_st = len(st.fixed_specs), len(init_ts)
    st.fixed_specs.append((node.name, 'recurrence', n_st, tuple((tuple(t.shape), t.dtype, t.device) for t in init_ts)))
    f_tuple = format_tuple_expr([st.cb.ensure(fr) for fr in detail['frontier']])
    pool_tuple = format_tuple_expr([f'fst_{fidx}_{j}' for j in range(n_st)])
    o_idx = getattr(sub, 'out_idx', -1)
    st.cb.emit(
        f'_batched_recurrence_step({st.cb.add_const(sub.body)}, {st.cb.add_const(tuple(sub.extra))}, {f_tuple}, {f_axes!r}, {pool_tuple}, slot_ids, {out_ax}, {st.B}, {o_idx})',
        node,
    )


def _emit_batch_scan(st: _BatchStepState, node: Node, detail: Any) -> None:
    val, s_axis, st_sh, st_dt = validate_scan_shape(st.region, node, detail)
    fidx = len(st.fixed_specs)
    st.fixed_specs.append((node.name, 'scan', 1, ((st_sh, st_dt, val.device),)))
    fold = detail.get('fold') if isinstance(detail, dict) else None
    if fold is None:
        fold = 'prod' if str(node.target) == 'aten.cumprod.default' else 'sum'
    src_node = detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0]
    st.cb.emit(
        f'_batched_scan_step({st.cb.ensure(src_node)}, fst_{fidx}_0, slot_ids, {s_axis}, {st.cb.add_const(val.dtype)}, {fold!r})',
        node,
    )


def _compile_batch_step(
    program: Any,
    batch_size: int,
    head: Any = None,
    *,
    parallel_linears: Any = None,
    kv_modes: Any = None,
    dkv_modes: Any = None,
    block_size: int = 0,
    use_bad_flag: bool = False,
) -> dict[str, Any] | None:
    """Compile a static-shape batched decode step function for fixed bucket size B."""
    inner = _unwrap_program(program)
    if (not isinstance(inner, Program) or inner.block is not None
            or inner.region.terminal_output
            or stream_axis(inner.region, inner.output) != 0):
        return None
    region, B = inner.region, int(batch_size)
    if B < 1:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    ring_fills = _collect_ring_fills(inner)
    if ring_fills is None or (collected := collect_ring_specs(inner, fills=ring_fills)) is None:
        return None
    ring_specs, ring_index = collected

    ring_readers: dict[str, int] = {}
    for _k, _n, _s, _d in inner.schedule:
        if _k == 'source_row' and isinstance(_d, dict) and _d.get('prefix') is None and not region.source_bound(_d['source']):
            ring_readers[_d['source'].name] = ring_readers.get(_d['source'].name, 0) + 1

    cb = CodeBuilder(
        region, inner, dim_expr=B, input_var='x_tok',
        extra_consts={
            '_batched_source_row_read': _batched_source_row_read,
            '_batched_source_row_step': _batched_source_row_step,
            '_batched_ring_update_inplace': _batched_ring_update_inplace,
            '_batched_source_bound_read': _batched_source_bound_read,
            '_fallback_batched_kv_write': _fallback_batched_kv_write,
            '_batched_lag1_gather': _batched_lag1_gather,
            '_batched_scan_step': _batched_scan_step,
            '_batched_recurrence_step': _batched_recurrence_step,
            '_batched_generic_history_step': _batched_generic_history_step,
        },
    )
    st = _BatchStepState(
        cb=cb, inner=inner, region=region, B=B, window_limits=compute_window_limits(inner),
        use_native_kv_write=_has_batched_kv_write_op(),
        has_paged_kv=bool(kv_modes and any(m == 'paged' for m in kv_modes)),
        use_flag=bool(use_bad_flag and inner.input_device.type == 'cuda'),
        kv_modes=kv_modes, dkv_modes=dkv_modes, block_size=int(block_size),
        ring_specs=ring_specs, ring_index=ring_index, ring_readers=ring_readers,
    )
    peep = _peephole_fusions(inner)
    lin_pair = _collect_parallel_linears(inner, *peep)[:2] if parallel_linears is None else parallel_linears

    try:
        cb.run_schedule(
            {
                'source_row': lambda _i, n, _s, d: _emit_batch_source_row(st, n, d),
                'history': lambda _i, n, s, d: _emit_batch_history(st, n, s, d),
                'gated_delta': lambda _i, n, s, d: _emit_batch_gated_delta(st, n, s, d),
                'recurrence': lambda _i, n, s, d: _emit_batch_recurrence(st, n, s, d),
                'scan': lambda _i, n, _s, d: _emit_batch_scan(st, n, d),
            },
            op_resolver=_batch_fast_op,
            parallel_linears=lin_pair,
            peephole=peep,
            view_as_reshape=True,
            unpack_linears=True,
            position_emitter=lambda n, d: cb.emit_position(n, d, inner.input_device, 'pos_vec', prelude=d['prelude'], skip_int64_noop=True),
        )
        out_v = cb.ensure(inner.output)
        for ridx, (base_name, b_axis, span, _fill) in enumerate(ring_specs):
            if ridx not in st.ring_updated_inline:
                cb.emit_stmt(f'_batched_ring_update_inplace({cb.ensure(region.nodes[base_name])}, ring_{ridx}, slot_ids, {b_axis}, {span})')
    except CodegenAbort:
        return None

    cb.emit_stmt(f'_out_ok = torch.isfinite({out_v}).all()')
    if st.used_bad_flag and cb.has_direct_history:
        cb.emit_stmt('_hist_ok = _hist_ok & (_bad_flag == 0).squeeze(0)')
        hist_ret = '_hist_ok'
    elif st.used_bad_flag:
        cb.emit_stmt('_hist_ok = (_bad_flag == 0).squeeze(0)')
        hist_ret = '_hist_ok'
    else:
        hist_ret = '_hist_ok' if cb.has_direct_history else '_out_ok'

    ret_items = [cb.emit(f'{cb.add_const(head)}({out_v}).argmax(dim=-1).reshape({B})'), hist_ret, '_out_ok'] if head is not None else [out_v, hist_ret, '_out_ok']
    preamble: list[str] = []
    if st.used_bad_flag:
        preamble.append('    _bad_flag = torch.zeros((1,), dtype=torch.int32, device=x_tok.device)')
    if st.has_kv_writes:
        preamble.append('    _write_pos = kv_lens - 1')
    all_params = [
        'x_tok', 'pos_vec', 'slot_ids', 'kv_lens',
        *(['block_table'] if st.has_paged_kv else []),
        *(f'kv_{i}' for i in range(len(st.kv_specs))),
        *(f'dkv_{i}' for i in range(len(st.derived_kv_specs))),
        *(f'ring_{i}' for i in range(len(st.ring_specs))),
        *(f'gd_{gidx}_{j}' for gidx, (_nm, _sub, n_st) in enumerate(st.gd_specs) for j in range(n_st)),
        *(f'fst_{fidx}_{j}' for fidx, (_nm, _k, n_st, _m) in enumerate(st.fixed_specs) for j in range(n_st)),
    ]
    fn = cb.compile_fn(
        '_batch_step', all_params, f'({", ".join(ret_items)})',
        filename='<infergen_native_batch_step>', preamble=preamble, ret_items=ret_items,
    )
    return {
        'fn': fn, 'batch_size': B, 'kv_specs': st.kv_specs, 'derived_kv_specs': st.derived_kv_specs,
        'ring_specs': st.ring_specs, 'gd_specs': st.gd_specs, 'fixed_specs': st.fixed_specs,
        'has_exotic_history': st.has_exotic_history, 'has_paged_kv': st.has_paged_kv,
    }
