"""Static-shape CUDA B=1 decode executor codegen."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.fx import Node

from infergen.compiler.program.banks import _fast_op, _static_bound_taps
from infergen.compiler.program.code_builder import (
    CodeBuilder,
    CodegenAbort,
    collect_ring_specs,
    compute_window_limits,
    format_tuple_expr,
    get_static_history_spec,
    register_history_frontiers,
    validate_gated_delta_init,
    validate_scan_shape,
    validate_static_history_group,
)
from infergen.compiler.program.fusions import _fuse_parallel_linears, _peephole_fusions
from infergen.compiler.program.runner import _static_source_row_b1


@dataclass
class _CudaCodegenState:
    cb: CodeBuilder
    program: Any
    region: Any
    window_limits: dict[str, int]
    ring_specs: list[tuple[str, int, int]]
    ring_index: dict[str, int]
    kv_index: dict[str, int] = field(default_factory=dict)
    kv_specs: list[tuple[str, int, int | None]] = field(default_factory=list)
    kv_pairs: list[tuple[int, int]] = field(default_factory=list)
    derived_kv_specs: list[tuple[Any, ...]] = field(default_factory=list)
    front_new_var: dict[str, str] = field(default_factory=dict)
    newest_specs: list[tuple[str, int]] = field(default_factory=list)
    newest_vars: list[str] = field(default_factory=list)
    history_nodes: list[str] = field(default_factory=list)
    deposited_names: set[str] = field(default_factory=set)
    gd_specs: list[tuple[str, int]] = field(default_factory=list)
    gd_meta: list[tuple[str, tuple[Any, ...]]] = field(default_factory=list)
    fixed_state_groups: list[tuple[str, bool, int, int]] = field(default_factory=list)
    fixed_state_meta: list[tuple[Any, ...]] = field(default_factory=list)
    fixed_state_out_vars: list[str] = field(default_factory=list)
    bound_checks: list[Any] = field(default_factory=list)


def _emit_cuda_sdpa_derived(
    st: _CudaCodegenState,
    node: Node,
    static_spec: tuple[Any, ...],
    arg_vars: list[str],
    skern_c: str,
) -> str:
    _, k_sp, v_sp, _win, subpos, _k_trans = static_spec
    all_nms_flat = [nm for sp in (k_sp, v_sp) for nm in ((sp[1],) if sp[0] == 'raw' else sp[1])]
    grp = validate_static_history_group(all_nms_flat, st.kv_index, st.kv_specs)
    if grp is None:
        raise CodegenAbort()
    ref_ki = grp[0]
    st.kv_pairs.extend((ref_ki, idx) for idx in grp[1:])
    side_bufs: list[str] = []
    for side_tag, sp_side in (('k', k_sp), ('v', v_sp)):
        if sp_side[0] == 'raw':
            side_bufs.append(f'kv_{st.kv_index[sp_side[1]]}')
            continue
        _, all_nms, dir_nms, lag_nms, init_fn, step_fn, bsh, dt, dev = sp_side
        if any(st.kv_specs[st.kv_index[lnm]][2] is not None for lnm in lag_nms):
            raise CodegenAbort()
        all_kis = tuple(st.kv_index[nm] for nm in all_nms)
        dir_kis = tuple(st.kv_index[nm] for nm in dir_nms)
        lag_kis = tuple(st.kv_index[nm] for nm in lag_nms)
        didx = len(st.derived_kv_specs)
        st.derived_kv_specs.append((
            f'{node.name}__{side_tag}', ref_ki, all_kis, dir_kis, lag_kis,
            int(subpos), st.kv_specs[ref_ki][2], init_fn, step_fn, bsh, dt, dev,
        ))
        step_args = [st.front_new_var[nm] for nm in dir_nms]
        for lnm in lag_nms:
            lki = st.kv_index[lnm]
            lax = st.kv_specs[lki][1]
            step_args.append(st.cb.emit(
                f'kv_{lki}.index_select({lax}, (pos_vec[{1 + lki}:{2 + lki}] - 1).clamp_min(0))'
            ))
        v_dnew = st.cb.emit(f'{st.cb.add_const(step_fn)}({", ".join(step_args)})')
        st.cb.emit_stmt(
            f'torch.ops.infergen.native_kv_write({v_dnew}, dkv_{didx}, pos_vec[{1 + ref_ki}:{2 + ref_ki}], {len(bsh) - 2})'
        )
        side_bufs.append(f'dkv_{didx}')
    return st.cb.emit(
        f'{skern_c}({", ".join(arg_vars)}, {side_bufs[0]}, {side_bufs[1]}, pos_vec[{1 + ref_ki}:{2 + ref_ki}])',
        node,
    )


def _emit_cuda_history(st: _CudaCodegenState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    static_kern, static_spec = sub._get_fast_static_decode_kernel(), get_static_history_spec(sub)
    if static_kern is None or static_spec is None:
        raise CodegenAbort()
    st.history_nodes.append(node.name)
    arg_vars, new_deposits = register_history_frontiers(
        st.cb, st.program, sub, detail,
        kv_index=st.kv_index, kv_specs=st.kv_specs, deposited_names=st.deposited_names,
        window_limits=st.window_limits, front_new_var=st.front_new_var,
        newest_specs=st.newest_specs, newest_vars=st.newest_vars,
    )

    skern_c, spec_kind = st.cb.add_const(static_kern), static_spec[0]
    paired_written: set[str] = set()
    if spec_kind == 'sdpa':
        _, k_nm, v_nm, _win, k_trans = static_spec
        if (not k_trans and k_nm in new_deposits and v_nm in new_deposits and k_nm != v_nm
                and new_deposits[k_nm][2] == new_deposits[v_nm][2]
                and st.kv_specs[new_deposits[k_nm][0]][2] == st.kv_specs[new_deposits[v_nm][0]][2]):
            ki, kfv, kax = new_deposits[k_nm]
            vi, vfv, _ = new_deposits[v_nm]
            st.cb.emit_stmt(
                f'torch.ops.infergen.native_kv_pair_write({kfv}, {vfv}, kv_{ki}, kv_{vi}, pos_vec[{1 + ki}:{2 + ki}], {kax})'
            )
            paired_written.update((k_nm, v_nm))
    for fname, (kidx, fv, faxis) in new_deposits.items():
        if fname not in paired_written:
            st.cb.emit_stmt(
                f'torch.ops.infergen.native_kv_write({fv}, kv_{kidx}, pos_vec[{1 + kidx}:{2 + kidx}], {faxis})'
            )

    if spec_kind == 'sdpa':
        _, k_nm, v_nm, _win, _k_trans = static_spec
        if (grp := validate_static_history_group((k_nm, v_nm), st.kv_index, st.kv_specs)) is None:
            raise CodegenAbort()
        ki, vi = st.kv_index[k_nm], st.kv_index[v_nm]
        st.kv_pairs.append((ki, vi))
        v = st.cb.emit(f'{skern_c}({", ".join(arg_vars)}, kv_{ki}, kv_{vi}, pos_vec[{1 + ki}:{2 + ki}])', node)
    elif spec_kind == 'sdpa_derived':
        v = _emit_cuda_sdpa_derived(st, node, static_spec, arg_vars, skern_c)
    elif spec_kind == 'static_window':
        _, _win, non_newest_nms, uses_lag = static_spec
        if (grp := validate_static_history_group(non_newest_nms, st.kv_index, st.kv_specs, disallow_window=uses_lag)) is None:
            raise CodegenAbort()
        ref_ki = grp[0]
        st.kv_pairs.extend((ref_ki, idx) for idx in grp[1:])
        v = st.cb.emit(f'{skern_c}({", ".join(arg_vars)}, pos_vec[{1 + ref_ki}:{2 + ref_ki}])', node)
    else:
        raise CodegenAbort()
    st.cb.record_hist_ok(v)


def _emit_cuda_source_row(st: _CudaCodegenState, node: Node, detail: dict[str, Any]) -> None:
    if not isinstance(detail, dict) or detail.get('prefix') is not None:
        raise CodegenAbort()
    src_node = detail['source']
    if st.region.source_bound(src_node):
        src_meta, axis = src_node.meta.get('val'), detail['axis']
        if not isinstance(src_meta, torch.Tensor) or type(lim := src_meta.shape[axis]) is not int or lim <= 0:
            raise CodegenAbort()
        src_v = st.cb.ensure(src_node)
        mask_sh = tuple(1 for _ in range(src_meta.ndim))

        def _emit_bound_one(off: int) -> str:
            idx_expr = f'(pos_vec[0:1] + {off})' if off > 0 else (f'(pos_vec[0:1] - {-off})' if off < 0 else 'pos_vec[0:1]')
            if off >= 0 and st.program.position_limit + off <= lim:
                return st.cb.emit(f'{src_v}.index_select({axis}, {idx_expr})')
            v_idx = st.cb.emit(idx_expr)
            v_safe = st.cb.emit(f'{v_idx}.clamp(0, {lim - 1})')
            v_sel = st.cb.emit(f'{src_v}.index_select({axis}, {v_safe})')
            v_mask = st.cb.emit(f'(({v_idx} >= 0) & ({v_idx} < {lim})).view({mask_sh!r})')
            return st.cb.emit(f'torch.where({v_mask}, {v_sel}, 0)')

        if not detail.get('offsets') and not detail.get('layout'):
            st.cb.node_var[node] = _emit_bound_one(detail['offset'])
        else:
            offs = detail.get('offsets') or (detail['offset'],)
            tap_vars = [_emit_bound_one(off) for off in offs]
            st.cb.emit(f'_static_bound_taps({st.cb.add_const(detail)}, {format_tuple_expr(tap_vars)})', node)
        return

    base_name = src_node.name
    if base_name not in st.ring_index:
        raise CodegenAbort()
    ridx = st.ring_index[base_name]
    _, b_axis, span = st.ring_specs[ridx]
    if detail['axis'] != b_axis:
        raise CodegenAbort()
    st.cb.emit(f'_static_source_row_b1({st.cb.ensure(src_node)}, ring_{ridx}, {st.cb.add_const(detail)}, {span})', node)


def _emit_cuda_gated_delta(st: _CudaCodegenState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    init_tensors = validate_gated_delta_init(sub, required_attrs=('step_static_b1', 'initialize'), require_tuple=True)
    gidx, n_st = len(st.gd_specs), len(init_tensors)
    st.gd_specs.append((node.name, n_st))
    st.gd_meta.append((node.name, tuple((tuple(t.shape), t.dtype, t.device) for t in init_tensors)))
    gd_args = ', '.join(f'gd_{gidx}_{j}' for j in range(n_st))
    v = st.cb.emit(f'{st.cb.add_const(sub.step_static_b1)}({st.cb.ensure(detail["source"])}, {gd_args})', node)
    st.cb.record_hist_ok(v)


def _emit_cuda_recurrence(st: _CudaCodegenState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    with torch.inference_mode(False), torch.no_grad():
        init_ts = sub.initialize()
    if not init_ts or not all(isinstance(t, torch.Tensor) and t.is_cuda for t in init_ts):
        raise CodegenAbort()
    s_start = len(st.fixed_state_meta)
    st_in_names: list[str] = []
    for t in init_ts:
        st_in_names.append(f'fst_{len(st.fixed_state_meta)}')
        st.fixed_state_meta.append((tuple(t.shape), t.dtype, t.device))
    st.fixed_state_groups.append((node.name, True, s_start, len(init_ts)))
    f_exprs = [f'{st.cb.ensure(fr)}.squeeze(0)' for fr in detail['frontier']]
    extra_exprs = [st.cb.add_const(ev) for ev in sub.extra]
    v_res = st.cb.emit(f'{st.cb.add_const(sub.body)}({", ".join([*st_in_names, *f_exprs, *extra_exprs])})')
    o_idx = getattr(sub, 'out_idx', -1)
    st.cb.emit(f'{v_res}[{o_idx}].unsqueeze(0)', node)
    for k_i in range(len(init_ts)):
        st.fixed_state_out_vars.append(st.cb.emit(f'{v_res}[{k_i}]'))


def _emit_cuda_scan(st: _CudaCodegenState, node: Node, detail: Any) -> None:
    val, _s_axis, st_sh, st_dt = validate_scan_shape(st.region, node, detail, require_cuda=True)
    s_start = len(st.fixed_state_meta)
    st.fixed_state_meta.append((st_sh, st_dt, val.device))
    st.fixed_state_groups.append((node.name, False, s_start, 1))
    fold = detail.get('fold') if isinstance(detail, dict) else None
    if fold is None:
        fold = 'prod' if str(node.target) == 'aten.cumprod.default' else 'sum'
    src_node = detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0]
    dt_c, st_dt_c = st.cb.add_const(val.dtype), st.cb.add_const(st_dt)
    rhs = f'{st.cb.ensure(src_node)}.to({dt_c}).to({st_dt_c})'
    expr = {
        'prod': f'fst_{s_start} * {rhs}',
        'logsumexp': f'torch.logaddexp(fst_{s_start}, {rhs})',
        'max': f'torch.maximum(fst_{s_start}, {rhs})',
        'min': f'torch.minimum(fst_{s_start}, {rhs})',
    }.get(fold, f'fst_{s_start} + {rhs}')
    v_st = st.cb.emit(expr)
    st.cb.emit(f'{v_st}.to({dt_c})', node)
    st.fixed_state_out_vars.append(v_st)


def _emit_cuda_prefix_count(st: _CudaCodegenState, node: Node, detail: dict[str, Any]) -> None:
    src_val, out_val = detail['source'].meta.get('val'), node.meta.get('val')
    if not isinstance(src_val, torch.Tensor) or not src_val.is_cuda or not isinstance(out_val, torch.Tensor):
        raise CodegenAbort()
    ax = detail['axis'] % src_val.ndim
    cnt_sh: list[int] = []
    for i, s in enumerate(src_val.shape):
        if i == ax:
            continue
        if type(s) is int:
            cnt_sh.append(s)
        else:
            raise CodegenAbort()
    out_sh = tuple(int(s) for s in out_val.shape)
    s_start = len(st.fixed_state_meta)
    st.fixed_state_meta.append((tuple(cnt_sh), detail['dtype'], src_val.device))
    st.fixed_state_groups.append((node.name, False, s_start, 1))
    v_st = st.cb.emit(f'fst_{s_start} + {st.cb.ensure(detail["source"])}.sum(dim={ax}, dtype={st.cb.add_const(detail["dtype"])})')
    st.cb.emit(f'{v_st}.to({st.cb.add_const(out_val.dtype)}).reshape({out_sh!r})', node)
    st.fixed_state_out_vars.append(v_st)


def _build_axis_meta(
    region: Any,
    specs: list[tuple[str, int, Any]],
    *,
    axis_len_from_spec: bool = False,
) -> list[tuple[tuple[int, ...], torch.dtype, torch.device]] | None:
    meta: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    for name, axis, extra in specs:
        val = region.nodes[name].meta.get('val')
        if not isinstance(val, torch.Tensor):
            return None
        shape: list[int] = []
        for i, s in enumerate(val.shape):
            if i == axis:
                shape.append(extra if axis_len_from_spec else 1)
            elif type(s) is int:
                shape.append(s)
            else:
                return None
        meta.append((tuple(shape), val.dtype, val.device))
    return meta


def _compile_cuda_decode_executor(program: Any) -> dict[str, Any] | None:
    """Compile a 100% static-shape CUDA B=1 decode step suitable for torch.compile + CUDAGraph."""
    from infergen.kernels import _HAS_TRITON
    if (not _HAS_TRITON or program.input_device.type != 'cuda'
            or program.block is not None or program.region.terminal_output):
        return None
    region = program.region
    if not any(kind in ('history', 'source_row', 'gated_delta', 'recurrence', 'scan', 'prefix_count')
               for kind, *_ in program.schedule):
        return None

    collected = collect_ring_specs(program)
    if collected is None:
        return None
    ring_specs, ring_index = collected

    cb = CodeBuilder(
        region, program, dim_expr=1, input_var='x_tok',
        extra_consts={'_static_source_row_b1': _static_source_row_b1, '_static_bound_taps': _static_bound_taps},
    )
    st = _CudaCodegenState(cb, program, region, compute_window_limits(program), ring_specs, ring_index)
    peep = _peephole_fusions(program)
    lin_pair = _fuse_parallel_linears(program, *peep)

    try:
        cb.run_schedule(
            {
                'history': lambda _i, n, s, d: _emit_cuda_history(st, n, s, d),
                'source_row': lambda _i, n, _s, d: _emit_cuda_source_row(st, n, d),
                'gated_delta': lambda _i, n, s, d: _emit_cuda_gated_delta(st, n, s, d),
                'recurrence': lambda _i, n, s, d: _emit_cuda_recurrence(st, n, s, d),
                'scan': lambda _i, n, _s, d: _emit_cuda_scan(st, n, d),
                'prefix_count': lambda _i, n, _s, d: _emit_cuda_prefix_count(st, n, d),
            },
            op_resolver=_fast_op,
            parallel_linears=lin_pair,
            peephole=peep,
            unpack_linears=False,
            position_emitter=lambda n, d: cb.emit_position(n, d, program.input_device, 'pos_vec[0:1]', prelude=d['prelude']),
        )
        out_v = cb.ensure(program.output)
        ring_out_vars: list[str] = []
        for ridx, (base_name, b_axis, span) in enumerate(ring_specs):
            bv = cb.ensure(region.nodes[base_name])
            rhs = f'torch.cat((ring_{ridx}.narrow({b_axis}, 1, {span - 1}), {bv}), dim={b_axis})' if span > 1 else bv
            ring_out_vars.append(cb.emit(rhs))
    except CodegenAbort:
        return None

    cb.emit_stmt(f'_out_ok = torch.isfinite({out_v}).all()')
    hist_ret = '_hist_ok' if cb.has_direct_history else '_out_ok'
    kv_meta = _build_axis_meta(region, st.kv_specs, axis_len_from_spec=False)
    ring_meta = _build_axis_meta(region, st.ring_specs, axis_len_from_spec=True)
    if kv_meta is None or ring_meta is None:
        return None

    all_params = [
        'x_tok', 'pos_vec',
        *(f'kv_{i}' for i in range(len(st.kv_specs))),
        *(f'dkv_{i}' for i in range(len(st.derived_kv_specs))),
        *(f'ring_{i}' for i in range(len(st.ring_specs))),
        *(f'gd_{gidx}_{j}' for gidx, (_, n_st) in enumerate(st.gd_specs) for j in range(n_st)),
        *(f'fst_{i}' for i in range(len(st.fixed_state_meta))),
    ]
    ret_items = [out_v, hist_ret, '_out_ok', *ring_out_vars, *st.fixed_state_out_vars, *st.newest_vars]
    fn = cb.compile_fn(
        '_static_decode', all_params, f'({", ".join(ret_items)},)',
        filename='<infergen_cuda_static_decode>', prune=False,
    )
    return {
        'fn': fn, 'kv_specs': st.kv_specs, 'kv_meta': kv_meta, 'kv_pairs': st.kv_pairs,
        'derived_kv_specs': st.derived_kv_specs, 'history_nodes': st.history_nodes,
        'ring_specs': st.ring_specs, 'ring_meta': ring_meta, 'newest_specs': st.newest_specs,
        'gd_specs': st.gd_specs, 'gd_meta': st.gd_meta,
        'fixed_state_groups': st.fixed_state_groups, 'fixed_state_meta': st.fixed_state_meta,
        'bound_checks': st.bound_checks,
    }
