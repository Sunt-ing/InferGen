from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, make_dataclass
from types import MappingProxyType
from typing import Any, Literal, NotRequired, TypedDict


class StateContract(TypedDict):
    """Schema-versioned cross-layer storage and recovery contract for one lowered region."""
    schema_version: int
    producer: str
    representation: Literal['stateless', 'kv_prefix', 'history_prefix', 'recurrent', 'engine_managed']
    retention: str
    recoverability: Literal['truncatable', 'length_bound']
    truncate: str
    token_axis: int | None
    length_slot: int | None
    state_slots: list[int]
    capacity: int | None


class CombinedStateContract(TypedDict):
    """Aggregate recoverability contract across all lowered regions of a model."""
    recoverability: Literal['truncatable', 'block_truncatable', 'length_bound']
    truncatable: bool


class ChangeSet(TypedDict):
    """Exact block-revision change-set reported by Program.change_set."""
    start: int
    length: int
    end: int
    revisions: int


class KVPoolPlan(TypedDict):
    """Per-KV storage layout and capacity plan produced by plan_kv_pools()."""
    kv_modes: tuple[Literal['dense', 'paged', 'ring'], ...]
    kv_caps: tuple[int, ...]
    dkv_modes: tuple[str, ...]
    dkv_caps: tuple[int, ...]
    max_slots: int
    bytes_per_slot: int
    use_paged: bool
    block_size: int
    num_blocks: int


class BucketRunnerSpec(TypedDict):
    """Compiled CUDA-graph or eager bucketed step runner owned by NativeBatchEngine."""
    bucket: int
    fn: Any
    compiled: bool
    packed: bool
    cpu_meta: Any
    gpu_meta: Any
    static_x: Any
    static_pos: Any
    static_slots: Any
    static_kvlens: Any
    graph: Any
    graph_exec: NotRequired[int]
    static_out: Any


class LoweredKernelSpec(TypedDict, total=False):
    """Structural specification of a lowered operator region consumed by backends."""
    kind: str
    node: str
    source: str
    state_shapes: list[list[int]]
    state_dtypes: list[str]
    history_capacity: int | None
    history_window: int | None
    dynamic_key_bias: bool
    qk_centered: bool
    full_prefix_refresh: bool
    weight_paths: dict[str, str]


class RetentionEntry(TypedDict):
    item: str
    kind: str
    owner: str
    bounded: bool
    truncatable: bool
    truncation: Literal['none', 'block', 'exact']
    retained_bytes: int
    demand_bound_bytes: int
    bytes: int
    state_shapes: NotRequired[list[list[int]]]
    producer: NotRequired[str]
    consumers: NotRequired[list[str]]
    last_use: NotRequired[str]
    retention: NotRequired[str]
    not_truncatable_because: NotRequired[str]
    frontier_rows: NotRequired[dict[str, tuple[str, int, int]] | None]
    frontier_consumers: NotRequired[dict[str, list[str]] | None]


@dataclass(slots=True)
class CompileContext:
    """Explicit compiler configuration context for deterministic capture & synthesis."""
    max_length: int | None = None
    term_budget: int = 64
    allow_unverified_numerics: bool = False
    external_libraries: tuple[str, ...] = ()
    derived_only: bool = False


class SequenceProgram(ABC):
    @abstractmethod
    def append(self, tokens: Any, *, allow_unverified_numerics: bool = False) -> Any: ...
    @abstractmethod
    def reset(self) -> None: ...
    @abstractmethod
    def snapshot(self) -> Any: ...
    @abstractmethod
    def restore(self, snapshot: Any) -> None: ...
    @abstractmethod
    def clone(self) -> SequenceProgram: ...
    @abstractmethod
    def retention(self, committed: int | None = None) -> Mapping[str, Any]: ...
    @abstractmethod
    def truncate(self, length: int) -> None: ...
    @abstractmethod
    def retained_tensors(self) -> Sequence[Any]: ...

def _region(name, fields, namespace=None): return make_dataclass(name, fields, frozen=True, namespace=namespace, module=__name__)

AttentionRegion = _region('AttentionRegion', [('source', str), ('head_dim', int), ('projection_paths', tuple[tuple[str, str], ...]), ('members', tuple[str, ...], ()), ('input_rank', int, 3)])
DelayRegion = _region('DelayRegion', [('node', object), ('source', object), ('axis', int), ('offset', int), ('fill', int | float, 0), ('prefix', object, None), ('layout', tuple, ())])
CumulativeRegion = _region('CumulativeRegion', [('node', object), ('source', object), ('axis', int), ('fold', str)])
ConvolutionRegion = _region('ConvolutionRegion', [('node', object), ('source', object), ('weight', object), ('bias', object), ('offsets', tuple[int, ...]), ('dilation', int), ('groups', int, 1), ('layout', tuple, ())], {'axis': property(lambda self: 2)})
RecurrenceRegion = _region('RecurrenceRegion', [('node', object), ('body', object), ('initial', tuple | list), ('streams', tuple | list), ('extra', tuple | list)])
SolveRegion = _region('SolveRegion', [('node', object), ('program', object), ('frontier', tuple), ('axes', tuple), ('rhs', object), ('rhs_axis', int), ('axis', int)])
SummaryRegion = _region('SummaryRegion', [('node', object), ('program', object), ('frontier', tuple), ('axes', tuple), ('axis', int), ('include_current', bool, True)])

@dataclass(frozen=True)
class StateRule:
    initialization: str = 'none'
    retention: str = 'none'
    truncation: str = 'stateless'
    cost_class: str | None = None
    transition: str | None = None
    accounting: str = 'local'
    def bind(self, context_type):
        handler = getattr(context_type, self.transition, None) if self.transition else None
        if not callable(handler):
            raise ValueError(f'no executor for state transition: {self.transition}')
        return handler
    def step(self, context, node, program, detail): return self.bind(type(context))(context, node, program, detail)
    def initialize(self, program):
        if self.initialization != 'program':
            raise ValueError('this state rule initializes lazily or has no state')
        return program.initialize()

STATE_RULES = MappingProxyType({
    'local': StateRule(transition='local', accounting='local'),
    'constant': StateRule(transition='constant', accounting='local'),
    'terminal_tail': StateRule(transition='terminal_tail', accounting='local'),
    'terminal_selection': StateRule(cost_class='bookkeeping', transition='terminal_selection', accounting='bookkeeping'),
    'position': StateRule(cost_class='bookkeeping', transition='position', accounting='bookkeeping'),
    'step_scalar': StateRule(cost_class='bookkeeping', transition='local', accounting='local'),
    'source_row': StateRule('lazy', 'row_ring', 'none', transition='source_row', accounting='row_ring'),
    'scan': StateRule('lazy', 'accumulator', 'none', transition='scan', accounting='accumulator'),
    'prefix_count': StateRule('lazy', 'accumulator', 'none', 'bookkeeping', transition='prefix_count', accounting='accumulator'),
    'summary': StateRule('program', 'frontier', 'none', transition='frontier', accounting='frontier'),
    'solve': StateRule('program', 'frontier', 'none', transition='solve', accounting='frontier'),
    'history': StateRule('program', 'history', 'per_operand', transition='history', accounting='history'),
    'recurrence': StateRule('program', 'tensors', 'none', 'arithmetic', transition='recurrence', accounting='tensors'),
    'gated_delta': StateRule('program', 'tensors', 'none', 'arithmetic', transition='gated_delta', accounting='tensors'),
})

def state_rule(kind: str) -> StateRule:
    if kind not in STATE_RULES:
        raise ValueError(f'unregistered schedule state rule: {kind}')
    return STATE_RULES[kind]

def recoverability_from_truncations(truncations: Iterable[str]) -> str:
    policies = set(truncations)
    if policies - {'none', 'block', 'exact', 'stateless'}:
        raise ValueError(f'unknown state truncation policies: {sorted(policies)}')
    return 'length_bound' if 'none' in policies else 'block_truncatable' if 'block' in policies else 'truncatable'

_CONTRACT_FIELDS = frozenset(('schema_version', 'producer', 'representation', 'retention', 'recoverability', 'truncate', 'token_axis', 'length_slot', 'state_slots', 'capacity'))
_CONTRACT_POLICIES = {
    'stateless': ('none', 'truncatable', 'none'),
    'kv_prefix': ('prefix', 'truncatable', 'slice_prefix'),
    'history_prefix': ('prefix', 'truncatable', 'set_length'),
    'recurrent': ('fixed', 'length_bound', 'reject'),
    'engine_managed': ('engine_managed', 'length_bound', 'reject'),
}

def validate_state_contract(contract: Mapping[str, Any]) -> StateContract:
    if not isinstance(contract, dict) or set(contract) != _CONTRACT_FIELDS:
        raise ValueError('incomplete or unknown state contract fields')
    if contract['schema_version'] != 1 or not isinstance(contract['producer'], str):
        raise ValueError('unsupported state contract version or producer')
    rep = contract['representation']
    if rep not in _CONTRACT_POLICIES or tuple(contract[k] for k in ('retention', 'recoverability', 'truncate')) != _CONTRACT_POLICIES[rep]:
        raise ValueError('inconsistent state storage and recovery contract')
    slots, axis, length, capacity = contract['state_slots'], contract['token_axis'], contract['length_slot'], contract['capacity']
    if not isinstance(slots, (list, tuple)) or any(type(s) is not int or s < 0 for s in slots) or len(set(slots)) != len(slots):
        raise ValueError('invalid state contract slots')
    if rep == 'history_prefix':
        if axis != 0 or type(capacity) is not int or capacity < 1 or not slots or type(length) is not int or length != len(slots) or list(slots) != list(range(length)):
            raise ValueError('invalid history prefix storage contract')
    elif length is not None or capacity is not None:
        raise ValueError('unexpected state contract cursor or capacity')
    if rep == 'kv_prefix' and (axis != -2 or list(slots) != [0, 1]):
        raise ValueError('invalid key/value prefix storage contract')
    if rep not in ('kv_prefix', 'history_prefix') and axis is not None:
        raise ValueError('non-prefix state cannot declare a token axis')
    if rep in ('stateless', 'engine_managed') and slots:
        raise ValueError('unexpected tensor slots for unrepresented state')
    return {**contract, 'state_slots': list(slots)}

def combine_state_contracts(contracts: Iterable[Mapping[str, Any]]) -> CombinedStateContract:
    policies = {'truncatable': 'exact', 'length_bound': 'none'}
    recovery = recoverability_from_truncations(policies[validate_state_contract(item)['recoverability']] for item in contracts)
    return dict(recoverability=recovery, truncatable=recovery == 'truncatable')

_STATELESS_REGIONS = frozenset({'norm', 'mlp', 'dense_mlp', 'moe', 'token_routed_moe', 'ungated_moe', 'clamped_moe', 'biased_clamped_moe', 'routed_expert_bank', 'weighted_shared_expert_bank'})
_ENGINE_MANAGED_REGIONS = frozenset({'mixer', 'gated_delta', 'causal_short_conv', 'gated_short_conv', 'retention', 'cross_attention', 'prefix_attention', 'routed_attention', 'sparse_attention', 'dense_mla', 'block_sparse_attention'})

def lowered_state_contract(spec: LoweredKernelSpec) -> StateContract:
    kind, rep, extra = spec['kind'], 'stateless', {}
    if kind == 'attention' and not any(spec.get(k) for k in ('dynamic_key_bias', 'qk_centered', 'full_prefix_refresh')):
        rep, extra = 'kv_prefix', dict(token_axis=-2, state_slots=[0, 1])
    elif kind == 'recurrence':
        shapes, dtypes = spec['state_shapes'], spec['state_dtypes']
        if not shapes or len(shapes) != len(dtypes) or any(any(type(d) is not int or d < 0 for d in s) for s in shapes):
            raise ValueError('recurrence requires fixed, nonempty state storage')
        capacity = spec.get('history_capacity')
        if capacity is not None and (type(capacity) is not int or capacity < 1 or len(shapes) < 2 or list(shapes[-1]) != [1] or dtypes[-1] != 'int64' or any(not s or s[0] != capacity for s in shapes[:-1])):
            raise ValueError('history state does not match its prefix/cursor contract')
        if capacity is not None and spec.get('history_window') is None:
            rep, extra = 'history_prefix', dict(token_axis=0, capacity=capacity, length_slot=len(shapes) - 1, state_slots=list(range(len(shapes) - 1)))
        else:
            rep, extra = 'recurrent', dict(state_slots=list(range(len(shapes))))
    elif kind in _ENGINE_MANAGED_REGIONS or kind == 'attention':
        rep = 'engine_managed'
    elif kind not in _STATELESS_REGIONS:
        raise ValueError(f'no state contract for lowered region: {kind}')
    ret, rec, trunc = _CONTRACT_POLICIES[rep]
    contract = dict(schema_version=1, producer=spec.get('node') or spec.get('source', ''), representation=rep, retention=ret, recoverability=rec, truncate=trunc, token_axis=None, length_slot=None, state_slots=[], capacity=None)
    contract.update(extra)
    return validate_state_contract(contract)

def describe_state(program: Any) -> dict[str, Any]:
    deps = {}
    for node in program.graph.nodes:
        deps[node] = ({node.name} if node.op == 'placeholder' else set()).union(*(deps[p] for p in node.all_input_nodes))
    selected = program.materialized | {n for n in program.graph.nodes if str(n.target) == 'aten.linear.default' and program.axes(n)}
    entries = []
    for node in program.graph.nodes:
        if node not in selected:
            continue
        cache, resident = program.caches.get(node.name), None
        if cache is not None:
            val, axis, start = cache['value'], cache['axis'], cache['start']
            box = [[start, start + val.shape[axis]] if i == axis else [0, s] for i, s in enumerate(val.shape)]
            resident = dict(box=box, dtype=str(val.dtype), device=str(val.device), logical_bytes=val.numel() * val.element_size())
        roots = sorted(deps[node])
        entries.append(dict(
            node=node.name, operator=str(node.target), expression=node.format_node(),
            sources=[n for n in roots if n in program.parameters], stream_dependencies=[n for n in roots if n not in program.parameters],
            growing_axes=list(program.axes(node)), resident=resident,
            last_transition=dict(previous_prefix=program._committed_transition['previous_prefix'], current_prefix=program.length, stable_origin_box_bounds=program._committed_transition['stable_bounds'].get(node.name)),
            initialization='empty; computed on first demand', update='intersect retained region with stable(node), compute demanded missing rows',
            invariant='resident value approximates this original graph node on the committed prefix, restricted to resident.box',
            numeric_guarantee='validated tolerance only; no bitwise or formal error-bound guarantee'))
    return dict(
        schema_version=1, execution='growing-prefix', epoch=program.epoch, prefix_length=program.length, maximum_prefix=program.maximum,
        reference_layout=program.reference_layout, reference_output='last position of each complete prefix Forward',
        generated_graph=program.graph_module.code, conservative_fallback_nodes=[n.name for n in program.graph.nodes if n in program.fallback_nodes],
        fallback_semantics='original complete ancestor subgraph per prefix; no stable output region inferred; counted as full work',
        fallback_execution_contract='native PyTorch execution; no determinism setting is required or supplied, so a fallback step reproduces only as far as the operator implementations do',
        states=entries, retained_input_bytes=0 if program.inputs is None else program.inputs.numel() * program.inputs.element_size(),
        source_contract='module/configuration/tensor values remain immutable after capture; recapture after changes',
        transaction='append commits all chunk outputs and states together; exceptions restore the previous committed state',
        reset='clears stream/cache/certificates and advances epoch; does not rebind changed model sources',
        numerical_backend=None if program.numerical_backend is None else dict(program.numerical_backend), execution_policy=deepcopy(program.execution_policy))
