"""ScanReference, scan/delay/conv/cumulative lowering passes, and engine conv custom ops."""
import operator
from typing import List, Optional

import torch
from torch import nn

from infergen.kernels.affine_scan import (
    _affine_reduction,
    try_affine_scan as _kernel_try_affine_scan,
)
from infergen.acceleration.primitives.engine_delta import _get_forward_context
from infergen.acceleration.recurrence.short_conv_kernels import (
    check_scan_state,
    _check_finite_output,
    _unpack_history_meta,
)
from infergen.acceleration.recurrence.window_sdpa import (
    _run_history_segment,
)


def _try_affine_scan(affine_mode, carry, streams):
    fast = _kernel_try_affine_scan(affine_mode, (carry,), streams, ())
    if fast is None:
        return None
    out, (final_carry,) = fast
    _check_finite_output(out)
    return final_carry, out


def _ensure_positions(graph, positions, ref_node, axis):
    if positions is not None:
        return positions
    first = next(n for n in graph.graph.nodes if n.op not in ('placeholder', 'get_attr'))
    with graph.graph.inserting_before(first):
        positions = graph.graph.placeholder('positions')
    val = ref_node.meta['val']
    positions.meta['val'] = val.new_empty((val.shape[axis],), dtype=torch.int64)
    return positions


def _install_scan_node(
    graph, specs, positions, node, ref, spec_entry, make_initial, sources, axes, output_axis,
    *, extra=(), out_val=None, layout=(), erase=False,
):
    index = len(specs)
    specs.append(spec_entry)
    graph.add_submodule(f'kernels_{index}', ref)
    with graph.graph.inserting_before(node):
        initial = make_initial(graph.graph)
        streams = []
        for src, ax in zip(sources, axes):
            stream = graph.graph.call_function(torch.ops.aten.movedim.int, (src, ax, 0))
            stream.meta['val'] = src.meta['val'].movedim(ax, 0)
            streams.append(stream)
        call = graph.graph.call_module(f'kernels_{index}', (positions, initial, streams, extra))
        stream_out = graph.graph.call_function(operator.getitem, (call, ref.count))
        stream_val = out_val if out_val is not None else node.meta['val'].movedim(output_axis, 0)
        stream_out.meta['val'] = stream_val
        call.meta['val'] = (*[v.meta['val'] for v in initial], stream_val)
        value = graph.graph.call_function(torch.ops.aten.movedim.int, (stream_out, 0, output_axis))
        if layout:
            value.meta['val'] = stream_val.movedim(0, output_axis)
            for hop in reversed(layout):
                prior = value.meta['val']
                value = graph.graph.call_function(hop.target, (value, *hop.args[1:]), dict(hop.kwargs))
                value.meta['val'] = hop.target(prior, *hop.args[1:], **hop.kwargs)
        value.meta = node.meta.copy()
    node.replace_all_uses_with(value)
    if erase:
        graph.graph.erase_node(node)
    return value

class ScanReference(nn.Module):
    def __init__(self, body, count, invalid_state_index=None, *, state_shapes=None, state_dtypes=None):
        super().__init__()
        self.body, self.count = body, count
        self.invalid_state_index = invalid_state_index
        self._history_meta = None
        self._conv_meta = None
        self._delay_lag = None
        self._fold_meta = None
        self._affine_mode_cached = None
        self._affine_mode_ready = False
        self._state_shapes = tuple(tuple(s) for s in state_shapes) if state_shapes is not None else None
        self._state_dtypes = tuple(state_dtypes) if state_dtypes is not None else None

    @property
    def _affine_mode(self):
        if not self._affine_mode_ready:
            if (self._history_meta is not None or self._conv_meta is not None
                    or self._delay_lag is not None or self._fold_meta is not None):
                self._affine_mode_cached = None
            else:
                body_code = getattr(self.body, 'code', None)
                self._affine_mode_cached = _affine_reduction(body_code) if isinstance(body_code, str) else None
            self._affine_mode_ready = True
        return self._affine_mode_cached

    @_affine_mode.setter
    def _affine_mode(self, value):
        self._affine_mode_cached = value
        self._affine_mode_ready = True

    def _materialize_initial(self, state, streams):
        if state:
            return state
        if self._state_shapes is None or self._state_dtypes is None:
            raise ValueError('empty initial state requires state_shapes and state_dtypes metadata')
        dev = streams[0].device
        return tuple(
            torch.zeros(shape, dtype=getattr(torch, dt), device=dev)
            for shape, dt in zip(self._state_shapes, self._state_dtypes, strict=True)
        )

    def run_conv_batch(self, prev_batch, x_batch, extra):
        """Batched 1-step causal conv1d across B sequences.
        prev_batch: (B, C, H), x_batch: (B, 1, C) -> updated: (B, 1, C, H), out: (B, 1, C_out)."""
        cm = self._conv_meta
        x_bc1 = x_batch.transpose(1, 2)  # (B, C, 1)
        window = torch.cat((prev_batch, x_bc1), dim=-1)  # (B, C, H + 1)
        updated = window[..., 1:].contiguous()
        weight = extra[0]
        bias = extra[1] if len(extra) > 1 else None
        out = torch.nn.functional.conv1d(
            window, weight, bias, stride=1, padding=0,
            dilation=cm['dilation'], groups=cm['groups'],
        ).transpose(1, 2)  # (B, 1, C_out)
        return updated.unsqueeze(1), out

    def run(self, state, streams, extra):
        state = self._materialize_initial(state, streams)
        raw_meta = getattr(self, '_history_meta', None)
        if raw_meta is not None:
            meta = _unpack_history_meta(raw_meta)
            n_ret = len(meta['retained'])
            seg_len = streams[0].shape[0]
            n0 = int(state[n_ret].item())
            if n0 < 0 or n0 + seg_len > meta['max_length']:
                raise ValueError('history request exceeds its allocated prefix capacity')
            bufs = [state[r].clone() for r in range(n_ret)]
            out = _run_history_segment(self, meta, bufs, streams, extra, 0, seg_len, n0, write_back=True)
            _check_finite_output(out)
            return (*bufs, state[n_ret] + seg_len, out)
        conv_meta = getattr(self, '_conv_meta', None)
        if conv_meta is not None:
            prev = state[0]  # (1, C, H)
            x = streams[0]   # (T, 1, C)
            hist = conv_meta['history']
            window = torch.cat((prev, x.permute(1, 2, 0)), dim=-1)  # (1, C, H + T)
            updated = window[..., -hist:].contiguous()
            weight = extra[0]
            bias = extra[1] if len(extra) > 1 else None
            out = torch.nn.functional.conv1d(
                window, weight, bias, stride=1, padding=0,
                dilation=conv_meta['dilation'], groups=conv_meta['groups'],
            ).permute(2, 0, 1)
            check_scan_state((updated,), self.invalid_state_index)
            return (updated, out)
        delay_lag = getattr(self, '_delay_lag', None)
        if delay_lag is not None:
            prev = state[0]  # (*row_shape, lag)
            x = streams[0]   # (T, *row_shape)
            window = torch.cat((prev, x.movedim(0, -1)), dim=-1)
            updated = window[..., -delay_lag:].contiguous()
            out = window[..., :x.shape[0]].movedim(-1, 0)
            check_scan_state((updated,), self.invalid_state_index)
            return (updated, out)
        fold_meta = getattr(self, '_fold_meta', None)
        if fold_meta is not None:
            fold_kind, out_dtype, acc_dtype = fold_meta
            vals = streams[0].to(out_dtype).to(acc_dtype)
            stacked = torch.cat((state[0].unsqueeze(0), vals), dim=0)
            if fold_kind == 'prod':
                running = torch.cumprod(stacked, dim=0)[1:]
            elif fold_kind == 'logsumexp':
                running = torch.logcumsumexp(stacked, dim=0)[1:]
            elif fold_kind == 'max':
                running = torch.cummax(stacked, dim=0).values[1:]
            elif fold_kind == 'min':
                running = torch.cummin(stacked, dim=0).values[1:]
            else:
                running = torch.cumsum(stacked, dim=0)[1:]
            updated = running[-1]
            check_scan_state((updated,), self.invalid_state_index)
            return (updated, running.to(out_dtype))
        affine_mode = getattr(self, '_affine_mode', None)
        if affine_mode and len(state) == 1 and not extra:
            fused = _try_affine_scan(affine_mode, state[0], streams)
            if fused is not None:
                final_carry, out = fused
                check_scan_state((final_carry,), self.invalid_state_index)
                return (final_carry, out)
        rows = []
        for index in range(streams[0].shape[0]):
            result = self.body(*state, *(value[index] for value in streams), *extra)
            state = tuple(result[:self.count])
            rows.append(result[self.count])
        check_scan_state(state, self.invalid_state_index)
        return (*state, torch.stack(rows))

    def forward(self, positions, initial, streams, extra):
        if not torch.equal(positions, torch.arange(positions.numel(), device=positions.device)):
            raise ValueError('scan reference requires a complete request starting at position zero')
        return self.run(initial, streams, extra)

def _normalize_repeat_first_delay(graph, covered):
    for node in list(graph.graph.nodes):
        if node in covered or str(node.target) != 'aten.cat.default' or node.kwargs:
            continue
        parts = node.args[0]
        if not isinstance(parts, (list, tuple)) or len(parts) != 2:
            continue
        ndim = node.meta['val'].ndim
        axis = (node.args[1] if len(node.args) > 1 else 0) % ndim

        def split(value, end):
            features = []
            while isinstance(value, torch.fx.Node) and str(value.target) == 'aten.slice.Tensor':
                args = value.args
                if value.kwargs or len(args) not in (4, 5) or len(args) == 5 and args[4] != 1:
                    return None
                dim = args[1] % ndim
                if dim == axis:
                    return (args[0], features) if args[2] in (0, None) and args[3] == end else None
                if any(type(arg) is not int for arg in args[1:]):
                    return None
                features.append(value)
                value = args[0]
            return None

        head, tail = split(parts[0], 1), split(parts[1], -1)
        if head is None or tail is None or head[0] is not tail[0]:
            continue
        if [n.args[1:] for n in head[1]] != [n.args[1:] for n in tail[1]]:
            continue
        source = head[0]
        if not isinstance(source.meta['val'].shape[axis], torch.SymInt):
            continue
        with graph.graph.inserting_before(node):
            def call(target, args, kwargs=None):
                result = graph.graph.call_function(target, args, kwargs or {})
                values = torch.fx.map_arg(args, lambda n: n.meta['val'])
                with source.meta['val'].fake_mode:
                    result.meta['val'] = target(*values, **(kwargs or {}))
                return result

            for feature in reversed(head[1]):
                source = call(feature.target, (source, *feature.args[1:]))
            padding = [0] * (2 * (ndim - axis))
            padding[-2:] = [1, -1]
            delayed = graph.graph.call_function(torch.ops.aten.constant_pad_nd.default, (source, padding, 0))
            delayed.meta['val'] = source.meta['val'].new_empty(source.meta['val'].shape)
            length = call(torch.ops.aten.sym_size.int, (source, axis))
            positions = call(torch.ops.aten.arange.default, (length,),
                             dict(dtype=torch.int64, device=source.meta['val'].device))
            first = call(torch.ops.aten.eq.Scalar, (positions, 0))
            broadcast = [1] * ndim
            broadcast[axis] = -1
            first = call(torch.ops.aten.view.default, (first, broadcast))
            result = call(torch.ops.aten.where.self, (first, source, delayed))
        node.replace_all_uses_with(result)
    graph.graph.eliminate_dead_code()

def lower_scans(graph, specs, *, covered=()):
    from infergen.compiler.capture.loops import scan_region, scan_result
    from infergen.compiler.capture.contract import validate_graph_purity
    _normalize_repeat_first_delay(graph, covered)
    def source_bound(value):
        if isinstance(value, (list, tuple)):
            return all(source_bound(v) for v in value)
        if not isinstance(value, torch.fx.Node):
            return True
        if value.op == 'get_attr' or type(value.meta.get('val')) in (int, float, bool):
            return True
        if value.op != 'call_function':
            return False
        args = value.args
        if str(value.target) in ('aten.new_zeros.default', 'aten.zeros_like.default', 'aten.full_like.default'):
            args = args[1:]
        return source_bound(args) and all(source_bound(v) for v in value.kwargs.values())
    positions = next((n for n in graph.graph.nodes if n.op == 'placeholder' and n.target == 'positions'), None)
    scans = [scan_region(node) for node in graph.graph.nodes if node not in covered]
    for boundary in scans:
        if boundary is None:
            continue
        node, body = boundary.node, boundary.body
        validate_graph_purity(body.graph, ValueError)
        initial, streams, extra = boundary.initial, boundary.streams, boundary.extra
        if not source_bound(initial) or not source_bound(extra):
            raise ValueError(f'{node.name}: recurrence initializers and extra operands must be source-bound')
        count = len(initial)
        values = node.meta['val']
        if (not count or len(values) != count + 1 or not streams
                or any(scan_result(u) != (node, count) and u.users for u in node.users)):
            raise ValueError(f'{node.name}: recurrence requires one stream output and no live terminal carry')
        for value, result in zip(initial, values[:count]):
            before = value.meta['val']
            if (not isinstance(before, torch.Tensor) or not all(type(d) is int for d in before.shape)
                    or before.shape != result.shape or before.dtype != result.dtype or before.device != result.device):
                raise ValueError(f'{node.name}: recurrence carry must have fixed shape and dtype')
        symbols = {str(v.meta['val'].shape[0]) for v in streams}
        if len(symbols) != 1 or not isinstance(streams[0].meta['val'].shape[0], torch.SymInt):
            raise ValueError(f'{node.name}: recurrence streams require a common leading token axis')
        if any(n.op in ('get_attr', 'call_module') for n in body.graph.nodes):
            raise ValueError(f'{node.name}: recurrence body must lift all weights as explicit operands')
        first = next(n for n in body.graph.nodes if n.op != 'placeholder')
        carry = next(n for n in body.graph.nodes if n.op == 'placeholder')
        with body.graph.inserting_before(first):
            body_device = body.graph.call_function(getattr, (carry, 'device'))
            if isinstance(carry.meta.get('val'), torch.Tensor):
                body_device.meta['val'] = carry.meta['val'].device
        for n in body.graph.nodes:
            if str(n.target) == 'aten.to.device':
                n.target = torch.ops.aten.to.dtype
                n.args = (n.args[0], n.args[2])
            if isinstance(n.kwargs.get('device'), torch.device):
                n.kwargs = {**n.kwargs, 'device': body_device}
        body.recompile()
        positions = _ensure_positions(graph, positions, streams[0], 0)
        index = len(specs)
        specs.append(dict(kind='recurrence', source='', node=node.name, body=body.code,
                          state_shapes=[list(v.meta['val'].shape) for v in initial],
                          state_dtypes=[str(v.meta['val'].dtype).removeprefix('torch.') for v in initial]))
        graph.add_submodule(f'kernels_{index}', ScanReference(body, count))
        with graph.graph.inserting_before(node):
            replacement = graph.graph.call_module(f'kernels_{index}', (positions, initial, streams, extra))
        replacement.meta = node.meta.copy()
        node.replace_all_uses_with(replacement)
        graph.graph.erase_node(node)
    from infergen.compiler.history.state_regions import delay_region, convolution_region
    delays = [delay_region(node) for node in graph.graph.nodes if node not in covered]
    delay = next((item for item in delays if item is not None and item.offset), None)
    convolutions = [convolution_region(node) for node in graph.graph.nodes if node not in covered]
    boundary = delay or next((item for item in convolutions if item is not None and item.offsets[0]), None)
    if boundary is not None:
        positions = _ensure_positions(graph, positions, boundary.source, boundary.axis)
    if positions is not None:
        lower_delays(graph, specs, positions, covered=covered)
        lower_convolutions(graph, specs, positions, convolutions, source_bound)
        first = next(n for n in graph.graph.nodes if n.op not in ('placeholder', 'get_attr'))
        with graph.graph.inserting_before(first):
            device = graph.graph.call_function(getattr, (positions, 'device'))
            if isinstance(positions.meta.get('val'), torch.Tensor):
                device.meta['val'] = positions.meta['val'].device
        for node in graph.graph.nodes:
            if isinstance(node.kwargs.get('device'), torch.device):
                node.kwargs = {**node.kwargs, 'device': device}
    graph.graph.eliminate_dead_code()

def lower_delays(graph, specs, positions, *, covered=()):
    from torch.fx import Graph, GraphModule
    from infergen.compiler.history.state_regions import delay_region
    for node in list(graph.graph.nodes):
        boundary = None if node in covered else delay_region(node)
        if boundary is None:
            continue
        source, axis, lag = boundary.source, boundary.axis, boundary.offset
        shape = source.meta['val'].shape
        if str(shape[axis]) != str(positions.meta['val'].shape[0]):
            raise ValueError('recurrence delay must preserve the request token axis')
        if not lag:
            value = source
            with graph.graph.inserting_before(node):
                for hop in reversed(boundary.layout):
                    prior = value.meta['val']
                    value = graph.graph.call_function(hop.target, (value, *hop.args[1:]), dict(hop.kwargs))
                    value.meta['val'] = hop.target(prior, *hop.args[1:], **hop.kwargs)
            node.replace_all_uses_with(value)
            continue
        row_shape = [d for i, d in enumerate(shape) if i != axis]
        if any(type(d) is not int for d in row_shape):
            raise ValueError('recurrence delay requires fixed non-token dimensions')
        state_shape = [*row_shape, lag]
        step_graph = Graph()
        state, row = step_graph.placeholder('state'), step_graph.placeholder('row')
        first = step_graph.call_function(torch.ops.aten.select.int, (state, -1, 0))
        tail = step_graph.call_function(torch.ops.aten.slice.Tensor, (state, -1, 1, lag))
        expanded = step_graph.call_function(torch.ops.aten.unsqueeze.default, (row, -1))
        updated = step_graph.call_function(torch.ops.aten.cat.default, ([tail, expanded], -1))
        step_graph.output((updated, first))
        body = GraphModule(nn.Module(), step_graph)
        dtype = str(source.meta['val'].dtype).removeprefix('torch.')
        spec_entry = dict(kind='recurrence', source='', node=node.name, body=body.code,
                          state_shapes=[state_shape], state_dtypes=[dtype], delay=lag,
                          output_shape_tail=list(row_shape), output_dtype=dtype)
        ref = ScanReference(body, 1, state_shapes=[state_shape], state_dtypes=[dtype])
        ref._delay_lag = lag
        def _make_delay_init(g, _b=boundary, _src=source, _ax=axis, _lag=lag, _sh=state_shape):
            if _b.prefix is not None:
                start = _b.prefix.meta['val'].shape[_ax] - _lag
                init = g.call_function(torch.ops.aten.slice.Tensor, (_b.prefix, _ax, start, start + _lag))
                init = g.call_function(torch.ops.aten.movedim.int, (init, _ax, -1))
            else:
                init = g.call_function(torch.ops.aten.new_full.default, (_src, _sh, _b.fill))
            init.meta['val'] = _src.meta['val'].new_zeros(_sh)
            return [init]
        _install_scan_node(
            graph, specs, positions, node, ref, spec_entry, _make_delay_init,
            [source], [axis], axis, out_val=source.meta['val'].movedim(axis, 0), layout=boundary.layout,
        )

def lower_convolutions(graph, specs, positions, boundaries, source_bound):
    from torch.fx import Graph, GraphModule
    for boundary in boundaries:
        if boundary is None or not boundary.offsets[0]:
            continue
        node, source = boundary.node, boundary.source
        if not source_bound((boundary.weight, boundary.bias)):
            raise ValueError('causal convolution weights must be source-bound')
        history, channels = boundary.offsets[0], source.meta['val'].shape[1]
        if str(source.meta['val'].shape[2]) != str(positions.meta['val'].shape[0]):
            raise ValueError('causal convolution must preserve the request token axis')
        state_shape = [1, channels, history]
        step = Graph()
        state, row, weight = (step.placeholder(name) for name in ('state', 'row', 'weight'))
        bias = step.placeholder('bias') if boundary.bias is not None else None
        expanded = step.call_function(torch.ops.aten.unsqueeze.default, (row, -1))
        window = step.call_function(torch.ops.aten.cat.default, ([state, expanded], -1))
        updated = step.call_function(torch.ops.aten.slice.Tensor, (window, -1, 1, history + 1))
        output = step.call_function(torch.ops.aten.conv1d.default,
            (window, weight, bias, [1], [0], [boundary.dilation], boundary.groups))
        output = step.call_function(torch.ops.aten.squeeze.dim, (output, -1))
        step.output((updated, output))
        body = GraphModule(nn.Module(), step)
        conv_dtype = str(source.meta['val'].dtype).removeprefix('torch.')
        spec_entry = dict(kind='recurrence', source='', node=node.name, body=body.code,
                          state_shapes=[state_shape], state_dtypes=[conv_dtype],
                          sample_offsets=list(boundary.offsets),
                          convolution=dict(channels=channels, groups=boundary.groups,
                                           dilation=boundary.dilation,
                                           width=boundary.weight.meta['val'].shape[-1]))
        conv_ref = ScanReference(body, 1, state_shapes=[state_shape], state_dtypes=[conv_dtype])
        conv_ref._conv_meta = dict(
            history=history, dilation=boundary.dilation,
            groups=boundary.groups, width=boundary.weight.meta['val'].shape[-1],
        )
        extra = [boundary.weight] + ([boundary.bias] if boundary.bias is not None else [])
        output_value = source.meta['val'].new_empty((1, boundary.weight.meta['val'].shape[0], source.meta['val'].shape[2]))
        def _make_conv_init(g, _src=source, _sh=state_shape):
            init = g.call_function(torch.ops.aten.new_zeros.default, (_src, _sh))
            init.meta['val'] = _src.meta['val'].new_empty(_sh)
            return [init]
        _install_scan_node(
            graph, specs, positions, node, conv_ref, spec_entry, _make_conv_init,
            [source], [2], 2, extra=extra, out_val=output_value.movedim(2, 0), layout=boundary.layout,
        )

def lower_cumulative(graph, specs, positions):
    from torch.fx import Graph, GraphModule
    from infergen.compiler.history.state_regions import cumulative_region
    token = next(n for n in graph.graph.nodes if n.op == 'placeholder' and n is not positions)
    extent = token.meta['val'].shape[0]
    for node in list(graph.graph.nodes):
        boundary = cumulative_region(node)
        if boundary is None:
            continue
        source, axis = boundary.source, boundary.axis
        value = source.meta['val']
        row_shape = [d for i, d in enumerate(value.shape) if i != axis]
        if str(value.shape[axis]) != str(extent) or any(type(d) is not int for d in row_shape):
            raise ValueError('cumulative state requires one request token axis and fixed row geometry')
        dtype = node.meta['val'].dtype
        accumulator = torch.float64 if node.meta['val'].is_floating_point() else dtype
        step = Graph()
        state, row = step.placeholder('state'), step.placeholder('row')
        cast = step.call_function(torch.ops.aten.to.dtype, (row, dtype))
        cast = step.call_function(torch.ops.aten.to.dtype, (cast, accumulator))
        operation = torch.ops.aten.mul.Tensor if boundary.fold == 'prod' else torch.ops.aten.add.Tensor
        updated = step.call_function(operation, (state, cast))
        output = step.call_function(torch.ops.aten.to.dtype, (updated, dtype))
        step.output((updated, output))
        body = GraphModule(nn.Module(), step)
        acc_name = str(accumulator).removeprefix('torch.')
        out_name = str(dtype).removeprefix('torch.')
        spec_entry = dict(kind='recurrence', source='', node=node.name, body=body.code,
                          state_shapes=[row_shape], state_dtypes=[acc_name],
                          fold=boundary.fold, fold_out_dtype=out_name,
                          output_shape_tail=list(row_shape), output_dtype=out_name)
        fold_ref = ScanReference(body, 1, state_shapes=[row_shape], state_dtypes=[acc_name])
        fold_ref._fold_meta = (boundary.fold, dtype, accumulator)
        factory = torch.ops.aten.new_ones.default if boundary.fold == 'prod' else torch.ops.aten.new_zeros.default
        def _make_fold_init(g, _fac=factory, _src=source, _sh=row_shape, _acc=accumulator, _val=value):
            init = g.call_function(_fac, (_src, _sh), {'dtype': _acc})
            init.meta['val'] = _val.new_empty(_sh, dtype=_acc)
            return [init]
        _install_scan_node(
            graph, specs, positions, node, fold_ref, spec_entry, _make_fold_init,
            [source], [axis], axis, erase=True,
        )

def _supports_convolution(spec):
    conv = spec.get('convolution')
    return (conv is not None and conv['groups'] == conv['channels']
            and conv['dilation'] == 1 and conv['width'] in (2, 3, 4)
            and spec['state_shapes'] == [[1, conv['channels'], conv['width'] - 1]])


def _supports_compiled_recurrence(spec):
    if _supports_convolution(spec):
        return True
    if spec.get('output_shape_tail') is None or spec.get('output_dtype') is None:
        return False
    if spec.get('history_dynamic_block'):
        return True
    if spec.get('delay') == 1:
        return True
    if spec.get('fold') in ('sum', 'prod'):
        return True
    return False


def _resolve_runtime_dtype(dtype_name, vllm_config=None):
    dtype = getattr(torch, dtype_name)
    if (vllm_config is not None and dtype == torch.float32
            and vllm_config.model_config.dtype in (torch.float16, torch.bfloat16)):
        return vllm_config.model_config.dtype
    return dtype


def _convolution_state_dtypes(spec, vllm_config=None):
    return tuple(_resolve_runtime_dtype(d, vllm_config) for d in spec['state_dtypes'])


_CAUSAL_CONV1D_OPS = None


def _get_causal_conv1d_ops():
    global _CAUSAL_CONV1D_OPS
    if _CAUSAL_CONV1D_OPS is None:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn, causal_conv1d_update,
        )
        _CAUSAL_CONV1D_OPS = (causal_conv1d_fn, causal_conv1d_update)
    return _CAUSAL_CONV1D_OPS


_ENGINE_CONV_DISPATCH = None
_ENGINE_REC_DISPATCH = None


def _engine_convolution_scan_impl(positions, x, weight, bias, output, layer_name):
    layer = _get_forward_context().no_compile_layers[layer_name]
    output.copy_(layer._run_native_convolution(positions, x, weight, bias))


def _engine_recurrence_scan_impl(positions, initial, streams, extra, output, layer_name):
    layer = _get_forward_context().no_compile_layers[layer_name]
    output.copy_(layer._run_engine_recurrence(positions, initial, streams, extra)[-1])


def _bind_engine_scan_dispatch():
    global _ENGINE_CONV_DISPATCH, _ENGINE_REC_DISPATCH
    if _ENGINE_CONV_DISPATCH is None:
        try:
            from vllm.compilation.breakable_cudagraph import (
                eager_break_during_capture as _eager_break_during_capture,
            )
        except Exception:
            def _eager_break_during_capture(fn):
                return fn
        _ENGINE_CONV_DISPATCH = _eager_break_during_capture(_engine_convolution_scan_impl)
        _ENGINE_REC_DISPATCH = _eager_break_during_capture(_engine_recurrence_scan_impl)


@torch.library.custom_op('infergen::engine_convolution_scan', mutates_args=('output',))
def _engine_convolution_scan(positions: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
                             bias: Optional[torch.Tensor], output: torch.Tensor, layer_name: str) -> None:
    if _ENGINE_CONV_DISPATCH is None:
        _bind_engine_scan_dispatch()
    _ENGINE_CONV_DISPATCH(positions, x, weight, bias, output, layer_name)


@_engine_convolution_scan.register_fake
def _engine_convolution_scan_fake(positions, x, weight, bias, output, layer_name) -> None:
    return None


@torch.library.custom_op('infergen::engine_recurrence_scan', mutates_args=('output',))
def _engine_recurrence_scan(
    positions: torch.Tensor,
    initial: List[torch.Tensor],
    streams: List[torch.Tensor],
    extra: List[torch.Tensor],
    output: torch.Tensor,
    layer_name: str,
) -> None:
    if _ENGINE_REC_DISPATCH is None:
        _bind_engine_scan_dispatch()
    _ENGINE_REC_DISPATCH(positions, initial, streams, extra, output, layer_name)


@_engine_recurrence_scan.register_fake
def _engine_recurrence_scan_fake(positions, initial, streams, extra, output, layer_name) -> None:
    return None


def _convolution_forward(cache, metadata, positions, initial, streams, extra):
    causal_conv1d_fn, causal_conv1d_update = _get_causal_conv1d_ops()

    raw_x = streams[0]
    is_3d = raw_x.ndim == 3
    x_2d = raw_x.squeeze(1) if is_3d else raw_x
    weight = extra[0].squeeze(1) if extra[0].ndim == 3 else extra[0]
    if not weight.is_contiguous():
        weight = weight.contiguous()
    bias = extra[1] if len(extra) == 2 else None
    init0 = initial[0] if initial else None
    if metadata is None:
        x_dt = x_2d.T
        if not x_dt.is_contiguous():
            x_dt = x_dt.contiguous()
        output = torch.nn.functional.conv1d(
            x_dt.unsqueeze(0), weight.unsqueeze(1), bias,
            padding=weight.shape[-1] - 1, groups=weight.shape[0],
        )[..., :x_2d.shape[0]].squeeze(0).T
        return (init0, output.unsqueeze(1) if is_3d else output)
    if not cache:
        raise ValueError('convolution engine cache is not bound')
    state = cache[0].squeeze(1)
    counters = cache[-1].view(-1)
    decode = metadata.num_decode_tokens
    prefill = metadata.num_prefill_tokens

    def check_and_advance(slots, first, following):
        live = slots > 0
        safe = slots.clamp_min(0).long()
        valid = (~live) | (first == 0) | (counters[safe] == first)
        torch._assert_async(valid.all(), 'convolution cache position does not match request continuation')
        counters.index_copy_(0, safe, torch.where(live, following, 0))
        return safe

    def run_decode(x_d, out_d):
        slots = metadata.state_indices_tensor_d.reshape(-1)
        pos_d = positions if decode == positions.shape[0] else positions[:decode]
        check_and_advance(slots, pos_d, pos_d + 1)
        causal_conv1d_update(
            x_d, state, weight, bias, activation=None,
            conv_state_indices=metadata.state_indices_tensor_d, out=out_d,
        )

    def run_prefill(x_p, offset):
        starts = metadata.query_start_loc_p.long()
        slots = metadata.state_indices_tensor_p.reshape(-1)
        check_and_advance(slots, positions[offset + starts[:-1]], positions[offset + starts[1:] - 1] + 1)
        x_dt = x_p.T
        if not (x_dt.is_contiguous() or (x_dt.stride(0) == 1 and x_dt.stride(1) == x_dt.shape[0])):
            x_dt = x_dt.contiguous()
        return causal_conv1d_fn(
            x_dt, weight, bias, activation=None,
            conv_states=state, has_initial_state=metadata.has_initial_states_p,
            cache_indices=metadata.state_indices_tensor_p,
            query_start_loc=metadata.query_start_loc_p, metadata=metadata,
        ).T

    if decode and not prefill and decode == x_2d.shape[0]:
        x_d = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        output = torch.empty_like(x_d)
        run_decode(x_d, output)
    elif prefill and not decode and prefill == x_2d.shape[0]:
        output = run_prefill(x_2d, 0)
    else:
        x = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        output = torch.empty_like(x) if decode + prefill == x.shape[0] else torch.zeros_like(x)
        if decode:
            run_decode(x if decode == x.shape[0] else x[:decode], output if decode == output.shape[0] else output[:decode])
        if prefill:
            output[decode:decode + prefill] = run_prefill(x[decode:decode + prefill], decode)
    _check_finite_output(output)
    return (init0, output.unsqueeze(1) if is_3d else output)

