"""Fast Python executor and pure-step codegen built on the shared CodeBuilder."""
from __future__ import annotations

import torch

from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.compiler.history import FiniteDomainError
from infergen.compiler.program.banks import (
    _fast_op,
    _source_bound_row_chunk,
    _source_row_chunk,
    _update_row_rings,
)
from infergen.compiler.program.code_builder import (
    CodeBuilder,
    CodegenAbort,
    classify_frontier_retention,
    compute_window_limits,
    history_demand_ok,
)
from infergen.compiler.program.fusions import _fuse_parallel_linears, _peephole_fusions


def _get_prog():
    from infergen.compiler.program.program_core import Program, _ORIG_ROLLBACK
    return Program, _ORIG_ROLLBACK


def _bad_source_row(detail) -> bool:
    return not isinstance(detail, dict) or detail.get('prefix') is not None


def _scan_axis_ok(region, node, detail) -> bool:
    s_ax = detail.get('axis') if isinstance(detail, dict) else None
    return (s_ax if s_ax is not None else stream_axis(region, node)) is not None


def _emit_fast_history_deposit(cb: CodeBuilder, program, fname: str, fv: str, faxis: int,
                               paged_only: set[str], window_limits: dict[str, int]) -> None:
    consumers = program.frontier_consumers[fname]
    all_newest = all(p.demand.get(fr) == ('newest', 1) for fr, p in consumers)
    all_prefix = not all_newest and any(
        getattr(p, 'band', None) is None and p.demand.get(fr, ('prefix', 0))[0] == 'prefix'
        for fr, p in consumers
    )
    if all_newest:
        cb.emit_stmt(
            f'bank[{fname!r}] = ({fv}.narrow({faxis}, {fv}.shape[{faxis}] - 1, 1) '
            f'if {fv}.shape[{faxis}] != 1 else {fv}).clone(memory_format=torch.contiguous_format)'
        )
        return
    if all_prefix:
        ind = '        ' if fname in paged_only else '    '
        if fname in paged_only:
            cb.lines.extend([
                f'    if _use_pool and {fname!r} in _pool_slots:',
                f'        _dep.deposit_pool_write({fname!r}, {fv}, {faxis}, _len, B, bank)',
                '    else:',
            ])
        cb.lines.extend([
            f'{ind}_b = _bufs.get({fname!r}) if _can_buf else None; _p = bank.get({fname!r}) if _b is not None else None',
            f'{ind}if _p is not None and _p._base is _b and _b.shape[{faxis}] >= _len and _p.shape[{faxis}] + B == _len and _b.dtype == {fv}.dtype and _b.device == {fv}.device:',
            f'{ind}    _b.narrow({faxis}, _len - B, B).copy_({fv} if {fv}.shape[{faxis}] == B else {fv}.narrow({faxis}, {fv}.shape[{faxis}] - B, B))',
            f'{ind}    bank[{fname!r}] = _b.narrow({faxis}, 0, _len)',
            f'{ind}else:',
            f'{ind}    bank[{fname!r}] = _dep.deposit_prefix({fname!r}, bank, {fv}, {faxis}, _len, B)',
        ])
    elif fname in window_limits:
        cb.emit_stmt(f'bank[{fname!r}] = _dep.deposit_window({fname!r}, bank, {fv}, {faxis}, {window_limits[fname]}, _len, B)')
    else:
        cb.emit_stmt(f'bank[{fname!r}] = _dep.deposit_chunk({fname!r}, bank, {fv}, {faxis}, _len, B)')


def _emit_fast_history(cb: CodeBuilder, program, sched_i: int, node, sub, detail,
                       deposited_names: set[str], paged_only: set[str],
                       window_limits: dict[str, int], last_consumer_idx: dict[str, int]) -> None:
    sub_c, node_name, sub_band = cb.add_const(sub), node.name, sub.band
    fast_k = sub._get_fast_kernel()
    paged_k = sub._get_fast_paged_kernel() if fast_k is not None else None
    direct = fast_k is not None and all(history_demand_ok(sub, f, sub_band) for f in detail['frontier'])
    use_paged = (
        direct and paged_k is not None and sub_band is None and bool(sub._paged_kv_names)
        and all(sub.demand.get(f) == ('newest', 1) or f.name in paged_only for f in detail['frontier'])
    )
    cb.emit_stmt(f'_len = states[{node_name!r}]["length"] + B')
    if direct and sub_band is not None:
        cb.emit_stmt(f'_kept = _len if _len <= {sub_band - 1} + B else {sub_band - 1} + B')
    arg_vars, paged_arg_vars = [], []
    for front in detail['frontier']:
        fv, fname, faxis = cb.ensure(front), front.name, program.bank_axes[front.name]
        if fname not in deposited_names:
            deposited_names.add(fname)
            _emit_fast_history_deposit(cb, program, fname, fv, faxis, paged_only, window_limits)
        if sub.demand.get(front) == ('newest', 1) and fast_k is not None:
            arg_vars.append(fv)
            paged_arg_vars.append(fv)
        elif direct and sub_band is not None and window_limits.get(fname) != sub_band:
            va = cb.fresh()
            cb.emit_stmt(f'_bk = bank[{fname!r}]; {va} = _bk if _bk.shape[{faxis}] == _kept else _bk.narrow({faxis}, _bk.shape[{faxis}] - _kept, _kept)')
            arg_vars.append(va)
            paged_arg_vars.append('None')
        else:
            arg_vars.append(f'bank[{fname!r}]')
            paged_arg_vars.append('None' if fname in sub._paged_kv_names else f'bank[{fname!r}]')
    v = cb.fresh()
    if direct:
        kept_arg = '_kept' if sub_band is not None else '_len'
        call_direct = f'{cb.add_const(fast_k)}({", ".join(arg_vars)}, {kept_arg}, B)'
        if use_paged:
            pcheck = ' and '.join(f'{kn!r} in _pool_slots' for kn in sorted(sub._paged_kv_names))
            cb.lines.extend([
                f'    if _use_pool and {pcheck}:',
                f'        {v} = {cb.add_const(paged_k)}(owner, {", ".join(paged_arg_vars)}, {kept_arg}, B)',
                '    else:',
                f'        {v} = {call_direct}',
            ])
        else:
            cb.emit_stmt(f'{v} = {call_direct}')
        cb.emit_stmt(f'states[{node_name!r}] = {{"length": _len}}')
        cb.record_hist_ok(v)
    else:
        op_dict = ', '.join(f'{f.name!r}: bank[{f.name!r}]' for f in detail['frontier'])
        if fast_k is not None:
            cb.lines.extend([
                f'    _fres = {sub_c}.fast_chunk_step(states[{node_name!r}], [{", ".join(arg_vars)}], B)',
                '    if _fres is not None:',
                f'        {v}, states[{node_name!r}] = _fres',
                '    else:',
                f'        _hv, states[{node_name!r}] = {sub_c}.step(states[{node_name!r}], {{{op_dict}}}, allow_unverified_numerics=True, block=B)',
                f'        {v} = _hv.unsqueeze({sub.output_axis}) if B == 1 else _hv',
            ])
        else:
            cb.lines.extend([
                f'    _hv, states[{node_name!r}] = {sub_c}.step(states[{node_name!r}], {{{op_dict}}}, allow_unverified_numerics=True)',
                f'    {v} = _hv.unsqueeze({sub.output_axis})',
            ])
    for front in detail['frontier']:
        if (wlim := window_limits.get(front.name)) is not None and last_consumer_idx.get(front.name) == sched_i:
            ax = program.bank_axes[front.name]
            cb.emit_stmt(f'if B > 1 and _len > {wlim}: bank[{front.name!r}] = bank[{front.name!r}].narrow({ax}, bank[{front.name!r}].shape[{ax}] - {wlim}, {wlim})')
    cb.node_var[node] = v


def _emit_fast_stateful(cb: CodeBuilder, region, kind: str, node, sub, detail) -> None:
    if kind == 'scan':
        dtype_c = cb.add_const(node.meta['val'].dtype)
        fold = detail.get('fold') if isinstance(detail, dict) else None
        if fold is None:
            fold = 'prod' if str(node.target) == 'aten.cumprod.default' else 'sum'
        src_node = detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0]
        head = detail.get('head') if isinstance(detail, dict) else None
        offset = int(detail.get('offset', 0)) if isinstance(detail, dict) else 0
        s_axis = detail.get('axis') if isinstance(detail, dict) else None
        if s_axis is None:
            s_axis = stream_axis(region, node)
        cb.emit_stmt(f'_sv = {cb.ensure(src_node)}.to({dtype_c})' + ('.to(torch.float64)' if node.meta['val'].is_floating_point() else ''))
        if offset > 0 and s_axis is not None:
            cb.emit_stmt(f'_sh = _sv.narrow({s_axis}, 0, {offset})')
            cb.emit_stmt(f'_sv = _sv.narrow({s_axis}, {offset}, B)')
        if s_axis is not None:
            chunk_expr = {
                'prod': f'torch.cumprod(_sv, dim={s_axis})',
                'logsumexp': f'torch.logcumsumexp(_sv, dim={s_axis})',
                'max': f'torch.cummax(_sv, dim={s_axis}).values',
                'min': f'torch.cummin(_sv, dim={s_axis}).values',
            }.get(fold, f'torch.cumsum(_sv, dim={s_axis})')
            cb.lines.extend(['    if B > 1:', f'        _sv = {chunk_expr}'])
        combine = lambda a, b: {
            'prod': f'({a} * {b})',
            'logsumexp': f'torch.logaddexp({a}, {b})',
            'max': f'torch.maximum({a}, {b})',
            'min': f'torch.minimum({a}, {b})',
        }.get(fold, f'({a} + {b})')
        if head is not None:
            ax = detail['axis']
            hc = cb.add_const(head)
            fh_expr = {
                'prod': f'{hc}.to(_sv.dtype).prod(dim={ax}, keepdim=True)',
                'logsumexp': f'torch.logsumexp({hc}.to(_sv.dtype), dim={ax}, keepdim=True)',
                'max': f'{hc}.to(_sv.dtype).amax(dim={ax}, keepdim=True)',
                'min': f'{hc}.to(_sv.dtype).amin(dim={ax}, keepdim=True)',
            }.get(fold, f'{hc}.to(_sv.dtype).sum(dim={ax}, keepdim=True)')
            cb.lines.extend([
                f'    if {node.name!r} not in states:',
                f'        _sv = {combine(fh_expr, "_sv.clone()")}',
                '    else:',
                f'        _sv = {combine(f"states[{node.name!r}]", "_sv")}',
            ])
        else:
            cb.lines.extend([
                f'    _prev = states.get({node.name!r})',
                f'    _sv = _sv.clone() if _prev is None else {combine("_prev", "_sv")}',
            ])
        cb.emit_stmt(
            f'states[{node.name!r}] = _sv if B == 1 else _sv.narrow({s_axis}, B - 1, 1).clone()'
            if s_axis is not None else f'states[{node.name!r}] = _sv'
        )
        if offset > 0 and s_axis is not None:
            cb.emit(f'torch.cat((_sh, _sv), dim={s_axis}).to({dtype_c})', node)
        else:
            cb.emit(f'_sv.to({dtype_c})', node)
    elif kind == 'recurrence':
        f_vars = ', '.join(cb.ensure(front) for front in detail['frontier'])
        f_tuple = f'({f_vars},)' if f_vars else '()'
        v = cb.fresh()
        cb.emit_stmt(f'{v}, states[{node.name!r}] = {cb.add_const(sub)}.step_chunk(states[{node.name!r}], {f_tuple})')
        cb.node_var[node] = v
    elif kind == 'gated_delta':
        v = cb.fresh()
        cb.emit_stmt(f'{v}, states[{node.name!r}] = {cb.add_const(sub)}.step_chunk(states[{node.name!r}], {cb.ensure(detail["source"])})')
        cb.node_var[node] = v
    elif kind in ('summary', 'solve'):
        f_args = ', '.join(
            f'{cb.ensure(front)}.squeeze({ax}).to(torch.float64)'
            for front, ax in zip(detail['frontier'], detail['frontier_axes'])
        )
        extra = (
            f', rhs={cb.ensure(detail["rhs"])}.squeeze({detail["rhs_axis"]}).to(torch.float64)'
            if kind == 'solve' else ''
        )
        cb.emit_stmt(f'_fv, states[{node.name!r}] = {cb.add_const(sub)}.step(states[{node.name!r}], {f_args}{extra}, allow_unverified_numerics=True)')
        cb.emit(f'_fv.unsqueeze({detail["output_axis"]}).to({cb.add_const(node.meta["val"].dtype)})', node)
    elif kind == 'prefix_count':
        cb.lines.extend([
            f'    _inc = {cb.ensure(detail["source"])}.sum(dim={detail["axis"]}, dtype={cb.add_const(detail["dtype"])})',
            f'    _cnt = states.get({node.name!r})',
            f'    states[{node.name!r}] = _cnt = _inc if _cnt is None else _cnt + _inc',
        ])
        cb.emit(f'_cnt.to({cb.add_const(node.meta["val"].dtype)}).reshape({tuple(node.meta["val"].shape)!r})', node)
    elif kind == 'terminal_selection':
        sv = cb.ensure(detail['source'])
        cb.emit(f'{sv}.squeeze({detail["axis"]})' if detail['remove_axis'] else sv, node)
    elif kind == 'source_row':
        if _bad_source_row(detail):
            raise CodegenAbort()
        src_node = detail['source']
        if region.source_bound(src_node):
            src_v, axis, src_meta = cb.ensure(src_node), detail['axis'], src_node.meta.get('val')
            if (not detail.get('offsets') and not detail.get('layout')
                    and isinstance(src_meta, torch.Tensor) and type(lim := src_meta.shape[axis]) is int):
                off = detail['offset']
                s_expr = f'(pos + {off})' if off > 0 else (f'(pos - {-off})' if off < 0 else 'pos')
                cb.emit(
                    f'({src_v}.narrow({axis}, {s_expr}, B) if 0 <= {s_expr} and {s_expr} + B <= {lim} '
                    f'else {cb.add_const(_source_bound_row_chunk)}({src_v}, {cb.add_const(detail)}, pos, B))',
                    node,
                )
            else:
                cb.emit(f'{cb.add_const(_source_bound_row_chunk)}({src_v}, {cb.add_const(detail)}, pos, B)', node)
        else:
            b_ax = stream_axis(region, src_node)
            if b_ax is None:
                raise CodegenAbort()
            cb.emit(f'{cb.add_const(_source_row_chunk)}(owner, {cb.ensure(src_node)}, {cb.add_const(detail)}, B, {b_ax})', node)
    elif kind == 'terminal_tail':
        cb.emit(f'{cb.add_const(node.target)}({cb.call_args(node.args, node.kwargs)})', node)
    else:
        raise CodegenAbort()


def _compile_fast_executor(program):
    region = program.region
    if program.block is not None:
        return None, False

    prog_cls, orig_rb = _get_prog()
    cb = CodeBuilder(
        region, program, dim_expr='B', input_var='x_chunk',
        extra_consts={'FiniteDomainError': FiniteDomainError, '_Prog': prog_cls, '_ORIG_RB': orig_rb},
    )
    supports_chunk = (
        not region.terminal_output and stream_axis(region, program.output) == 0
        and all(
            k in ('local', 'position', 'step_scalar', 'history', 'constant',
                  'source_row', 'recurrence', 'gated_delta', 'scan')
            and (k != 'scan' or _scan_axis_ok(region, n, d))
            and (k != 'history' or (s._get_fast_kernel() is not None
                 and (s.band is None or all(history_demand_ok(s, f, s.band) for f in d['frontier']))))
            and (k != 'constant' or stream_axis(region, n) is None)
            and (k != 'source_row' or not _bad_source_row(d))
            for k, n, s, d in program.schedule
        )
    )
    deposited_names = set()
    window_limits = compute_window_limits(program)
    last_consumer_idx = {
        f.name: i for i, (k, _, _, det) in enumerate(program.schedule) if k == 'history' for f in det['frontier']
    }
    paged_only = {
        fname for fname, consumers in program.frontier_consumers.items()
        if not all(p.demand.get(fr) == ('newest', 1) for fr, p in consumers)
        and all(p.demand.get(fr) == ('newest', 1)
                or (p._get_fast_paged_kernel() is not None and fname in p._paged_kv_names)
                for fr, p in consumers)
    }
    peep = _peephole_fusions(program)
    lin_pair = _fuse_parallel_linears(program, *peep)

    try:
        cb.run_schedule(
            {
                'history': lambda i, n, s, d: _emit_fast_history(
                    cb, program, i, n, s, d, deposited_names, paged_only, window_limits, last_consumer_idx,
                ),
            },
            op_resolver=_fast_op,
            parallel_linears=lin_pair,
            peephole=peep,
            unpack_linears=False,
            allow_stream_const=True,
            position_emitter=lambda n, d: cb.emit_position_arange(n, d, d['prelude']),
            fallback_handler=lambda k, n, s, d: _emit_fast_stateful(cb, region, k, n, s, d),
        )
        out_v = cb.ensure(program.output)
        if program.row_rings:
            ring_items = []
            for base_name, span in program.row_span.items():
                bn = region.nodes[base_name]
                if (b_axis := stream_axis(region, bn)) is None:
                    raise CodegenAbort()
                ring_items.append(f'({base_name!r}, {cb.ensure(bn)}, {b_axis}, {span})')
            cb.emit_stmt(f'{cb.add_const(_update_row_rings)}(owner, [{", ".join(ring_items)}], B)')
    except CodegenAbort:
        return None, False

    if cb.has_direct_history:
        cb.lines.extend([
            '    if _hist_ok.is_cuda:',
            "        torch._assert_async(_hist_ok, 'history contraction result is outside the finite inference domain')",
            '    elif not bool(_hist_ok):',
            "        raise FiniteDomainError('history contraction result is outside the finite inference domain')",
        ])
    preamble = (
        '    B = x_chunk.shape[0]',
        '    _dep = owner._deposit_mgr',
        '    _use_pool = owner._pool is not None',
        '    _pool_slots = owner._pool_slots',
        '    _bufs = owner._bank_bufs',
        '    _can_buf = not _use_pool and _bufs is not None and _Prog._rollback_on_failure is _ORIG_RB',
    )
    fn = cb.compile_fn(
        '_fast_exec', ['owner', 'x_chunk', 'pos', 'states', 'bank'], out_v,
        filename='<infergen_program_exec>', preamble=preamble, prune=True,
    )
    return fn, supports_chunk


def _scan_pure_ring_inputs(program, region):
    ring_in_map, ring_in_specs = {}, []
    for k, _, _, d in program.schedule:
        if k != 'source_row':
            continue
        if _bad_source_row(d):
            return None
        src = d['source']
        if region.source_bound(src):
            continue
        if d.get('offsets') or d.get('layout'):
            return None
        off = d['offset']
        if off > 0:
            b_ax = stream_axis(region, src)
            smeta = src.meta.get('val')
            if (b_ax is None or not isinstance(smeta, torch.Tensor)
                    or any(type(s) is not int for i, s in enumerate(smeta.shape) if i != b_ax)):
                return None
            fill = d.get('fill')
            rkey = (src.name, b_ax, id(fill) if fill is not None else None)
            if rkey in ring_in_map:
                idx = ring_in_map[rkey]
                if off > ring_in_specs[idx][2]:
                    old = ring_in_specs[idx]
                    ring_in_specs[idx] = (old[0], old[1], off, old[3], old[4], old[5], old[6])
            else:
                ring_in_map[rkey] = len(ring_in_specs)
                sh = tuple(1 if i == b_ax else int(s) for i, s in enumerate(smeta.shape))
                ring_in_specs.append((src.name, b_ax, off, sh, smeta.dtype, smeta.device, fill))
    return ring_in_map, ring_in_specs


def _emit_pure_history(cb: CodeBuilder, program, node, sub, detail, window_limits,
                       prefix_specs, window_specs, newest_names, newest_vars,
                       hist_names, deposited_var) -> None:
    sub_band = sub.band
    fast_k = sub._get_fast_kernel()
    if fast_k is None or not all(history_demand_ok(sub, f, sub_band) for f in detail['frontier']):
        raise CodegenAbort()
    hist_names.append(node.name)
    if sub_band is not None:
        cb.emit_stmt(f'_kept = _len if _len <= {sub_band - 1} + B else {sub_band - 1} + B')
    arg_vars = []
    for front in detail['frontier']:
        fv, fname, faxis = cb.ensure(front), front.name, program.bank_axes[front.name]
        if fname not in deposited_var:
            ret_kind, wlim = classify_frontier_retention(program, fname, window_limits)
            fmeta = front.meta.get('val')
            if ret_kind == 'newest':
                nv = cb.emit(f'({fv}.narrow({faxis}, {fv}.shape[{faxis}] - 1, 1) if {fv}.shape[{faxis}] != 1 else {fv}).clone(memory_format=torch.contiguous_format)')
                newest_names.append(fname)
                newest_vars.append(nv)
                deposited_var[fname] = (nv, None)
            else:
                if not isinstance(fmeta, torch.Tensor) or any(type(s) is not int for i, s in enumerate(fmeta.shape) if i != faxis):
                    raise CodegenAbort()
                sh = tuple(1 if i == faxis else int(s) for i, s in enumerate(fmeta.shape))
                if wlim is None:
                    pidx = len(prefix_specs)
                    prefix_specs.append((fname, faxis, sh, fmeta.dtype, fmeta.device))
                    cb.emit_stmt(f'pb{pidx}.narrow({faxis}, pos, B).copy_({fv} if {fv}.shape[{faxis}] == B else {fv}.narrow({faxis}, {fv}.shape[{faxis}] - B, B))')
                    deposited_var[fname] = (cb.emit(f'pb{pidx}.narrow({faxis}, 0, _len)'), None)
                else:
                    widx = len(window_specs)
                    window_specs.append((fname, faxis, wlim, sh, fmeta.dtype, fmeta.device))
                    cb.emit_stmt(f'wb{widx}.narrow({faxis}, we{widx}, B).copy_({fv} if {fv}.shape[{faxis}] == B else {fv}.narrow({faxis}, {fv}.shape[{faxis}] - B, B))')
                    cb.emit_stmt(f'_wk{widx} = _len if _len <= {wlim - 1} + B else {wlim - 1} + B')
                    deposited_var[fname] = (cb.emit(f'wb{widx}.narrow({faxis}, we{widx} + B - _wk{widx}, _wk{widx})'), wlim)
        if sub.demand.get(front) == ('newest', 1):
            arg_vars.append(fv)
        else:
            bvar, bwlim = deposited_var[fname]
            if sub_band is not None and bwlim != sub_band:
                arg_vars.append(cb.emit(f'{bvar} if {bvar}.shape[{faxis}] == _kept else {bvar}.narrow({faxis}, {bvar}.shape[{faxis}] - _kept, _kept)'))
            else:
                arg_vars.append(bvar)
    kept_arg = '_kept' if sub_band is not None else '_len'
    v = cb.emit(f'{cb.add_const(fast_k)}({", ".join(arg_vars)}, {kept_arg}, B)', node)
    cb.record_hist_ok(v)


def _compile_pure_step(program, *, for_decode: bool):
    """Build a pure-tensor step function (no dict/object mutations) for torch.compile."""
    region = program.region
    if program.block is not None or region.terminal_output or stream_axis(region, program.output) != 0:
        return None
    if not all(k in ('local', 'position', 'step_scalar', 'constant', 'history', 'source_row')
               for k, *_ in program.schedule):
        return None
    scanned = _scan_pure_ring_inputs(program, region)
    if scanned is None:
        return None
    ring_in_map, ring_in_specs = scanned

    cb = CodeBuilder(region, program, dim_expr=(1 if for_decode else 'B'), input_var='x_chunk')
    window_limits = compute_window_limits(program)
    peep = _peephole_fusions(program)
    lin_pair = _fuse_parallel_linears(program, *peep)
    prefix_specs, window_specs, newest_names, newest_vars = [], [], [], []
    hist_names, bound_checks, deposited_var = [], [], {}

    def _emit_pure_source_row(_i, node, _sub, detail):
        src_node = detail['source']
        if region.source_bound(src_node):
            axis, src_meta = detail['axis'], src_node.meta.get('val')
            if detail.get('offsets') or detail.get('layout') or not isinstance(src_meta, torch.Tensor) or type(lim := src_meta.shape[axis]) is not int:
                raise CodegenAbort()
            off = detail['offset']
            bound_checks.append((lim, off))
            s_expr = f'(pos + {off})' if off > 0 else (f'(pos - {-off})' if off < 0 else 'pos')
            cb.emit(f'{cb.ensure(src_node)}.narrow({axis}, {s_expr}, B)', node)
        else:
            off, base_v = detail['offset'], cb.ensure(src_node)
            if off == 0:
                cb.node_var[node] = base_v
            else:
                b_ax, fill = stream_axis(region, src_node), detail.get('fill')
                r_idx = ring_in_map[(src_node.name, b_ax, id(fill) if fill is not None else None)]
                max_off = ring_in_specs[r_idx][2]
                rhs = (
                    f'rb{r_idx}.narrow({b_ax}, {max_off - off}, 1)'
                    if for_decode
                    else f'torch.cat((rb{r_idx}, {base_v}), dim={b_ax}).narrow({b_ax}, {max_off - off}, B)'
                )
                cb.emit(rhs, node)

    try:
        cb.run_schedule(
            {
                'source_row': _emit_pure_source_row,
                'history': lambda _i, n, s, d: _emit_pure_history(
                    cb, program, n, s, d, window_limits,
                    prefix_specs, window_specs, newest_names, newest_vars, hist_names, deposited_var,
                ),
            },
            op_resolver=_fast_op,
            parallel_linears=lin_pair,
            peephole=peep,
            unpack_linears=False,
            allow_stream_const=True,
            position_emitter=lambda n, d: cb.emit_position_arange(n, d, d['prelude']),
        )

        out_v = cb.ensure(program.output)
        ring_out_specs, ring_out_vars = [], []
        for base_name, span in program.row_span.items():
            bn = region.nodes[base_name]
            b_ax = stream_axis(region, bn)
            if b_ax is None:
                raise CodegenAbort()
            bv = cb.ensure(bn)
            ring_out_specs.append((base_name, b_ax, span))
            rhs = (
                f'{bv}.detach().clone()'
                if for_decode
                else f'({bv}.narrow({b_ax}, B - {span}, {span}) if B > {span} else {bv}).detach().clone()'
            )
            ring_out_vars.append(cb.emit(rhs))
    except CodegenAbort:
        return None

    params = [
        'x_chunk', 'pos',
        *(f'pb{i}' for i in range(len(prefix_specs))),
        *(f'wb{i}' for i in range(len(window_specs))),
        *(f'we{i}' for i in range(len(window_specs))),
        *(f'rb{i}' for i in range(len(ring_in_specs))),
    ]
    ret_items = [out_v, '_hist_ok' if cb.has_direct_history else 'None', *newest_vars, *ring_out_vars]
    preamble = ('    B = 1' if for_decode else '    B = x_chunk.shape[0]', '    _len = pos + B')
    fn = cb.compile_fn(
        '_pure_step', params, f'({", ".join(ret_items)},)',
        filename='<infergen_compiled_step>', preamble=preamble, prune=False,
    )
    return (
        fn, tuple(hist_names), tuple(prefix_specs), tuple(window_specs),
        tuple(newest_names), tuple(ring_in_specs), tuple(ring_out_specs), tuple(bound_checks),
    )
