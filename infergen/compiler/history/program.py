"""HistoryProgram runtime wrapper and kernel entry point."""
import math
import torch

from infergen.compiler.region import FiniteDomainError
from infergen.compiler.analysis.stream_rules import stream_axis

from infergen.compiler.history.synthesize import (
    RowEvaluation,
    mask_band,
    frontier_demand,
)
from infergen.compiler.history.codegen_window import (
    _bind_paged_kernel,
)
from infergen.compiler.history.codegen_nodes import (
    _HistoryKernelCompiler,
)

def _compile_history_kernel(program):
    if program.block not in (None, 1) or not program.frontier:
        return None
    return _HistoryKernelCompiler(program).build()

class HistoryProgram:
    def _init_kernel_state(self, kernel_box, frontier_newest):
        self._fast_kernel = self._fast_paged_kernel = self._paged_template = None
        self._fast_static_decode_kernel = self._static_kv_pair = self._static_template = self._static_decode_spec = None
        self._fast_batched_decode_kernel = self._direct_sdpa = None
        self._paged_kv_names, self._fast_kernel_checked = frozenset(), False
        self._kernel_box = kernel_box
        self._frontier_names = tuple(node.name for node in self.frontier)
        self._frontier_newest = frontier_newest
        self._get_fast_kernel()

    def __init__(self, region, output, frontier, finite_rejection, future_mask_check=None,
                 future_mask_limit=None, prefix_limit=None, block=None, subpositions=1,
                 finite_factors=(), reconstructed_frontiers=()):
        self.region, self.output, self.frontier = region, output, frontier
        self.frontier_axes = tuple(stream_axis(region, node) for node in frontier)
        self.output_axis = stream_axis(region, output)
        self.finite_rejection, self.future_mask_check = finite_rejection, future_mask_check
        self.future_mask_limit = -math.inf if future_mask_limit is None else future_mask_limit
        self.prefix_limit, self.block, self.subpositions = prefix_limit, block, subpositions
        self.finite_factors, self.reconstructed_frontiers = finite_factors, frozenset(reconstructed_frontiers)
        self.band = mask_band(region, output, tuple(frontier))
        self.demand = frontier_demand(region, output, tuple(frontier), future_mask_check,
                                      block=block or 1, subpositions=subpositions, band=self.band)
        self._init_kernel_state(
            [False, None, None, None, None],
            tuple(self.demand.get(node) == ('newest', 1) for node in self.frontier),
        )

    def _clone_for_region(self, region, output, frontier, finite_rejection, future_mask_check,
                          finite_factors, reconstructed_frontiers, demand_by_pos):
        clone = object.__new__(HistoryProgram)
        clone.region, clone.output, clone.frontier = region, output, frontier
        clone.frontier_axes, clone.output_axis = self.frontier_axes, self.output_axis
        clone.finite_rejection, clone.future_mask_check = finite_rejection, future_mask_check
        clone.future_mask_limit, clone.prefix_limit = self.future_mask_limit, self.prefix_limit
        clone.block, clone.subpositions = self.block, self.subpositions
        clone.finite_factors, clone.reconstructed_frontiers = finite_factors, reconstructed_frontiers
        clone.band = self.band
        clone.demand = {f: d for f, d in zip(frontier, demand_by_pos) if d is not None}
        clone._init_kernel_state(self._kernel_box, self._frontier_newest)
        return clone

    def _bind_static_template(self, tmpl):
        if tmpl is None:
            return
        kind, self._fast_static_decode_kernel, self._fast_batched_decode_kernel = tmpl[0], tmpl[1], tmpl[2]
        self._static_kv_pair = None
        if kind == 'sdpa':
            _, _, _, k_idx, v_idx, win, k_trans = tmpl
            k_nm, v_nm = self.frontier[k_idx].name, self.frontier[v_idx].name
            self._static_kv_pair = (k_nm, v_nm, win, k_trans)
            self._static_decode_spec = ('sdpa', k_nm, v_nm, win, k_trans)
        elif kind == 'sdpa_derived':
            _, _, _, k_sp, v_sp, win, subpos, k_trans = tmpl
            def _bind_side(sp):
                if sp[0] == 'raw':
                    return ('raw', self.frontier[sp[1]].name, sp[2])
                _, all_i, dir_i, lag_i, init_fn, step_fn, bsh, dt, dev = sp
                return ('derived', tuple(self.frontier[i].name for i in all_i),
                        tuple(self.frontier[i].name for i in dir_i),
                        tuple(self.frontier[i].name for i in lag_i),
                        init_fn, step_fn, bsh, dt, dev)
            self._static_decode_spec = ('sdpa_derived', _bind_side(k_sp), _bind_side(v_sp), win, subpos, k_trans)
        elif kind == 'static_window':
            _, _, _, win, non_newest_i, uses_lag = tmpl
            self._static_decode_spec = ('static_window', win, tuple(self.frontier[i].name for i in non_newest_i), uses_lag)

    def _get_fast_kernel(self):
        if not self._fast_kernel_checked:
            self._fast_kernel_checked = True
            box = self._kernel_box
            if box[0]:
                self._fast_kernel = box[1]
                self._paged_template = box[2]
                if box[2] is not None:
                    base_paged, k_idx, v_idx = box[2]
                    k_nm, v_nm = self.frontier[k_idx].name, self.frontier[v_idx].name
                    self._fast_paged_kernel = _bind_paged_kernel(base_paged, k_nm, v_nm)
                    self._paged_kv_names = frozenset({k_nm, v_nm})
                self._static_template = box[3]
                if box[3] is not None:
                    self._bind_static_template(box[3])
                self._direct_sdpa = box[4]
            else:
                self._fast_kernel = _compile_history_kernel(self)
                box[0], box[1], box[2], box[3], box[4] = (
                    True, self._fast_kernel, self._paged_template, self._static_template, self._direct_sdpa,
                )
        return self._fast_kernel

    def _get_fast_paged_kernel(self):
        self._get_fast_kernel()
        return self._fast_paged_kernel

    def _get_fast_static_decode_kernel(self):
        self._get_fast_kernel()
        return self._fast_static_decode_kernel

    def _get_fast_batched_decode_kernel(self):
        self._get_fast_kernel()
        return self._fast_batched_decode_kernel

    @staticmethod
    def _narrow_bank(node, val, axis, count):
        rows = val.shape[axis]
        if rows < count:
            raise ValueError(f'{node.name}: shared bank holds {rows} row(s), this contraction reads {count}')
        return val if rows == count else val.narrow(axis, rows - count, count)

    def fast_chunk_step(self, state, operands_by_idx, block, advance=True):
        kernel = self._get_fast_kernel()
        if kernel is None:
            return None
        length = state['length'] + (block if advance else 0)
        kept = min(self.band, length) if self.band is not None else length
        if kept < block:
            return None
        args = []
        for idx, (node, axis, is_newest) in enumerate(zip(self.frontier, self.frontier_axes, self._frontier_newest)):
            val = operands_by_idx[idx]
            if is_newest:
                val = val if val.shape[axis] == block else val.narrow(axis, val.shape[axis] - block, block)
            else:
                count = self.retained_count(node, kept)
                val = self._narrow_bank(node, val, axis, count)
                if count < kept:
                    return None
            args.append(val)
        result = kernel(*args, kept, block)
        if not bool(torch.isfinite(result).all()):
            raise FiniteDomainError('history contraction result is outside the finite inference domain')
        return result, {'length': length}

    def retained_count(self, node, kept):
        kind, count = self.demand.get(node, ('prefix', 0))
        return min(1, kept) if kind == 'newest' else (min(count, kept) if kind == 'window' else kept)

    def initialize(self):
        return {'length': 0}

    def step(self, state, operands, allow_unverified_numerics=False, block=1, advance=True):
        if not allow_unverified_numerics:
            raise ArithmeticError('Sliced reductions require the explicit research numerical contract')
        if len(operands) != len(self.frontier):
            raise ValueError('History operand count changed')
        if self._get_fast_kernel() is not None:
            if (fast_res := self.fast_chunk_step(state, [operands[n] for n in self._frontier_names], block=block, advance=advance)) is not None:
                result, next_state = fast_res
                return (result.squeeze(self.output_axis) if block == 1 else result), next_state
        length = state['length'] + (1 if advance else 0)
        kept = min(self.band, length) if self.band is not None else length
        counts = tuple(self.retained_count(node, kept) for node in self.frontier)
        exposed = {}
        for node, axis, count in zip(self.frontier, self.frontier_axes, counts):
            value = self._narrow_bank(node, operands[node.name], axis, count)
            if count < kept:
                if self.demand.get(node) != ('newest', 1):
                    raise ValueError('Only a certified newest-row demand may be broadcast')
                shape = list(value.shape)
                shape[axis] = kept
                value = value.narrow(axis, value.shape[axis] - 1, 1).expand(shape)
            exposed[node] = value
        evaluation = RowEvaluation(self.region, exposed, kept, retained_origins={
            node: (axis, kept - count) for node, axis, count in zip(self.frontier, self.frontier_axes, counts) if count < kept
        }, reconstructed_frontiers=self.reconstructed_frontiers)
        for factor, query_axis in self.finite_factors:
            demand = list(evaluation.full(factor))
            if query_axis is not None:
                demand[query_axis] = self.subpositions * (kept - block), self.subpositions * kept
            if not bool(torch.isfinite(evaluation.get(factor, tuple(demand))).all()):
                raise FiniteDomainError('Causal history mixture requires finite query factors')
        if self.future_mask_check is not None and kept > block:
            future = list(evaluation.full(self.future_mask_check))
            edge, end = self.subpositions * (kept - block), self.subpositions * kept
            future[-2], future[-1] = (0, edge), (edge, end)
            if not bool((evaluation.get(self.future_mask_check, tuple(future)) <= self.future_mask_limit).all()):
                raise FiniteDomainError('Causal mask lost its exclusion constant at old-query/new-key coordinates')
        box = list(evaluation.full(self.output))
        box[self.output_axis] = kept - block, kept
        return evaluation.get(self.output, tuple(box)).squeeze(self.output_axis), {'length': length}

    def describe(self):
        banded = self.band is not None
        return {
            'kind': 'history_contraction', 'block': self.block, 'expression': self.output.format_node(),
            'frontier': [n.name for n in self.frontier], 'frontier_axes': self.frontier_axes,
            'output_axis': self.output_axis, 'prefix_limit': self.prefix_limit,
            'window_band': None if not banded else {
                'rows': self.band,
                'basis': f'proved: the mask excludes keys older than {self.band} rows throughout the captured length domain and all leading axes',
                'eviction': 'rows older than the band are dropped at commit; their scores were -inf for support, so dropping them cannot change a supported output',
                'residual_risk': 'unproved predicates retain the full prefix; the suffix bound need not be minimal'},
            'future_mask_check': None if self.future_mask_check is None else {
                'expression': self.future_mask_check.format_node(),
                'required_value': ('-inf' if self.future_mask_limit == -math.inf else f'<= {self.future_mask_limit!r} (the dtype minimum the graph writes)') + ' at every old-query/new-key coordinate',
                'cost': 'evaluate the mask operand on one O(T) column including its matrix contractions and the comparison against the exclusion constant; fixed graph, batch and feature widths',
                'temporary_state': 'requested column intermediates remain in the private RowEvaluation cache until step returns; O(T) tensor elements, no persistent column cache',
                'excluded_work': 'no old-query softmax or full score-matrix evaluation'},
            'invariant': ('each operand cache holds exactly the rows its measured demand can reach: one row for a newest-row operand, '
                          'the band for a window operand, every committed row for a prefix operand; the graph still presents the specialized '
                          'length, so a narrowed operand is exposed as its newest row repeated and any read below that row raises'),
            'read': 'evaluate original contraction on the newest query row' + (' and check the original additive mask on the newest future column' if self.future_mask_check is not None else ''),
            'state_size': (f'bounded per operand: one row for a newest-row operand and {self.band} row(s) for a window operand, constant in prefix length' if banded
                           else 'one row per newest-row operand and the full prefix per prefix operand; linear in prefix length through the prefix operands, no derived-state claim'),
            'storage_update': ('functional concatenation copies the retained rows, then evicts the rows it can no longer reach; previous committed and candidate histories coexist with evaluation temporaries until chunk commit' if banded
                               else 'functional concatenation copies the retained prefix of the prefix operands; previous committed and candidate histories coexist with evaluation temporaries until chunk commit; not an optimized cache allocator'),
        }
