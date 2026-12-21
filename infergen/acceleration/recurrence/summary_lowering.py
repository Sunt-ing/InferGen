"""Summary and linear-solve recurrence lowering passes."""
import math

import torch
from torch import nn

from infergen.acceleration.recurrence.scan_lowering import (
    ScanReference,
    _ensure_positions,
    _install_scan_node,
)


def _stack_scalars(state, values):
    return torch.stack([v if isinstance(v, torch.Tensor) else state.new_full((), v) for v in values])


def _transport_moments(state, transport, started, moments, anchors, key_centers, invalid):
    shifts = torch.where(started, anchors - key_centers, torch.zeros_like(anchors))
    moved = _stack_scalars(state, transport._transport(*shifts.unbind(), *moments.unbind()))
    coefficients = transport._transfer_coefficients(*shifts.unbind())
    tiny = torch.finfo(torch.float64).tiny
    for (row, column), coefficient in zip(transport.nonzero_transfers, coefficients):
        coefficient = coefficient if isinstance(coefficient, torch.Tensor) else state.new_full((), coefficient)
        invalid = invalid | (started & (moments[column] != 0) &
                             ((coefficient.abs() < tiny) | (moved[row].abs() < tiny)))
    invalid = invalid | ~torch.isfinite(moved).all()
    return moved, key_centers, invalid


def _finalize_symbolic_carry(state, moments, anchors, output, dtype, rows, invalid):
    carry = torch.cat((moments, anchors, state.new_ones(1)))
    output = output.to(dtype)
    invalid = invalid | ~torch.isfinite(carry).all() | ~torch.isfinite(output).all()
    for row in rows:
        invalid = invalid | ~torch.isfinite(row).all()
    return torch.cat((carry, invalid.to(state.dtype).reshape(1))), output


def lower_summaries(graph, specs, positions, *, allow_unverified_numerics=False, summary_recenter=False):
    if not allow_unverified_numerics:
        return
    from torch.fx.experimental.proxy_tensor import make_fx
    from infergen.compiler.history.state_regions import summary_region
    boundaries = [item for node in graph.graph.nodes if (item := summary_region(node)) is not None]
    if not boundaries:
        return
    positions = _ensure_positions(graph, positions, boundaries[0].node, boundaries[0].axis)
    lowered = {}
    for boundary in boundaries:
        program, node = boundary.program, boundary.node
        count, center_count = len(program.bases), len(program.centers)
        if count + center_count > 1024:
            raise ValueError('symbolic summary exceeds 1024 scalar state elements; use a tensor transition')
        from infergen.compiler.capture.algebra_core import TransportProgram
        transport = TransportProgram(program) if summary_recenter and center_count else None
        state_size, dtype = count + center_count + 2, node.meta['val'].dtype

        def transition(state, *rows, first_step=False):
            flat = tuple(v for row in rows for v in row.to(torch.float64).reshape(-1).unbind())
            moments, anchors = state[:count], state[count:count + center_count]
            started, invalid = state[count + center_count] != 0, state[-1] != 0
            key_tokens = query_tokens = flat
            if center_count:
                key_centers = _stack_scalars(state, program._center_key(*flat))
                if transport is not None:
                    moments, anchors, invalid = _transport_moments(state, transport, started, moments, anchors, key_centers, invalid)
                else:
                    anchors = torch.where(started, anchors, key_centers)
                key_tokens = flat + tuple((key_centers - anchors).unbind())
                query_tokens = flat + tuple((_stack_scalars(state, program._center_query(*flat)) + anchors).unbind())
            updated = moments + _stack_scalars(state, program._update(*key_tokens))
            reading = updated if boundary.include_current else moments
            if first_step and not boundary.include_current:
                output = state.new_zeros(program.output_shape)
            elif first_step:
                output = program.bootstrap(*(row.to(torch.float64).unsqueeze(0).contiguous()
                                             for row in rows)).reshape(program.output_shape)
            else:
                output = _stack_scalars(state, program._read(*query_tokens, *reading.unbind())).reshape(program.output_shape)
            return _finalize_symbolic_carry(state, updated, anchors, output, dtype, rows, invalid)

        examples = tuple(torch.ones(tuple(d for i, d in enumerate(value.meta['val'].shape) if i != ax),
                                    dtype=value.meta['val'].dtype)
                         for value, ax in zip(boundary.frontier, boundary.axes))
        steady = make_fx(transition)(torch.zeros(state_size, dtype=torch.float64), *examples)
        first = make_fx(lambda state, *rows: transition(state, *rows, first_step=True))(
            torch.zeros(state_size, dtype=torch.float64), *examples)
        code = steady.code.replace('def forward(', 'def _steady(', 1)
        code += first.code.replace('def forward(', 'def _first(', 1)
        code += (f'\ndef forward(self, state, *rows):\n'
                 f'    if bool(state[{count + center_count}] != 0):\n'
                 '        return _steady(self, state, *rows)\n'
                 '    return _first(self, state, *rows)\n')
        namespace = dict(torch=torch, device=torch.device, inf=math.inf, nan=math.nan)
        exec(code, namespace)
        body = nn.Module()
        body.forward, body.code = namespace['forward'].__get__(body, nn.Module), code
        detail = dict(summary_reassociation=True, invalid_state_index=state_size - 1)
        if transport is not None:
            detail.update(summary_center_policy='current-key')
        lowered[node] = install_symbolic_state(graph, specs, positions, node, body, state_size,
            boundary.frontier, boundary.axes, boundary.axis, detail, lowered)
    graph.graph.eliminate_dead_code()

def install_symbolic_state(graph, specs, positions, node, body, state_size,
                           frontier, axes, output_axis, detail, lowered):
    spec_entry = dict(kind='recurrence', source='', node=node.name, body=body.code,
                      state_shapes=[[state_size]], state_dtypes=['float64'], **detail)
    ref = ScanReference(body, 1, detail.get('invalid_state_index'))
    sources = [lowered.get(front, front) for front in frontier]
    def _make_init(g):
        init = g.call_function(torch.ops.aten.new_zeros.default, (sources[0], [state_size]), {'dtype': torch.float64})
        init.meta['val'] = sources[0].meta['val'].new_zeros((state_size,), dtype=torch.float64)
        return [init]
    return _install_scan_node(graph, specs, positions, node, ref, spec_entry, _make_init, sources, axes, output_axis)

def lower_solves(graph, specs, positions, *, allow_unverified_numerics=False):
    if not allow_unverified_numerics:
        return
    from torch.fx.experimental.proxy_tensor import make_fx
    from infergen.compiler.history.state_regions import solve_region
    boundaries = [solve_region(node) for node in graph.graph.nodes]
    lowered = {}
    for boundary in boundaries:
        if boundary is None:
            continue
        program, node = boundary.program, boundary.node
        base, transport = program.base, program.transport
        count, centers = len(base.bases), len(base.centers)
        size, dtype = count + centers + 2, node.meta['val'].dtype

        def transition(state, *rows):
            known, rhs = rows[:-1], rows[-1].to(torch.float64)
            flat = tuple(v for row in known for v in row.to(torch.float64).reshape(-1).unbind())
            started, invalid = state[-2] != 0, state[-1] != 0
            moments, anchors = state[:count], state[count:count + centers]
            key_centers = _stack_scalars(state, program._key_centers(*flat)) if centers else anchors
            if centers:
                moments, anchors, invalid = _transport_moments(state, transport, started, moments, anchors, key_centers, invalid)
            query = flat + tuple((_stack_scalars(state, program._query_centers(*flat)) + anchors).unbind()) if centers else flat
            history = _stack_scalars(state, program._read_history(*query, *moments.unbind())).reshape(program.output_shape)
            solved = torch.where(started, torch.broadcast_to(rhs, program.output_shape) - history,
                                 torch.broadcast_to(rhs, program.output_shape))
            key = flat + tuple(solved.reshape(-1).unbind()) + tuple((key_centers - anchors).unbind())
            moments = moments + _stack_scalars(state, base._update(*key))
            return _finalize_symbolic_carry(state, moments, anchors, solved, dtype, rows, invalid)

        frontier, axes = (*boundary.frontier, boundary.rhs), (*boundary.axes, boundary.rhs_axis)
        examples = tuple(torch.ones(tuple(d for i, d in enumerate(value.meta['val'].shape) if i != axis),
                                    dtype=value.meta['val'].dtype) for value, axis in zip(frontier, axes))
        body = make_fx(transition)(torch.zeros(size, dtype=torch.float64), *examples)
        lowered[node] = install_symbolic_state(graph, specs, positions, node, body, size,
            frontier, axes, boundary.axis, dict(solve_reassociation=True, invalid_state_index=size - 1), lowered)
    graph.graph.eliminate_dead_code()
