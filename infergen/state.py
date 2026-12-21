from __future__ import annotations
from contextlib import contextmanager
from typing import Any
import copy
import dataclasses
import torch
from infergen.ir import SequenceProgram

def copy_tensor_state(value: Any, *, detach: bool = True) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone() if detach else value.clone()
    if isinstance(value, dict):
        return {k: copy_tensor_state(v, detach=detach) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value,
            **{f.name: copy_tensor_state(getattr(value, f.name), detach=detach) for f in dataclasses.fields(value)},
        )
    return type(value)(copy_tensor_state(v, detach=detach) for v in value) if isinstance(value, (tuple, list)) else value


def iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from iter_tensors(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from iter_tensors(getattr(value, field.name))


def validate_chunk_input(tensor: Any, input_shape: tuple[int, ...], input_dtype: torch.dtype,
                         input_device: torch.device, *, exact_rows: int | None = None, msg: str = '') -> None:
    ok_t = isinstance(tensor, torch.Tensor) and tensor.ndim == len(input_shape) + 1
    bad_rows = True if not ok_t else (tensor.shape[0] != exact_rows if exact_rows is not None else tensor.shape[0] < 1)
    if (not ok_t or tensor.dtype != input_dtype or tensor.device != input_device
            or tensor.layout != torch.strided or tuple(tensor.shape[1:]) != input_shape
            or bad_rows or tensor.requires_grad):
        raise ValueError(msg)

class PooledStateIdentity:
    def __init__(self, value):
        self.tensor, self.storage = value, value.untyped_storage()
        self.metadata = (id(value), value.dtype, value.device, value.layout, value.requires_grad, tuple(value.shape), tuple(value.stride()), value.storage_offset())
    def __eq__(self, other): return isinstance(other, PooledStateIdentity) and self.storage is other.storage and self.metadata == other.metadata

class SnapshotProgram(SequenceProgram):
    _shallow_clone = False
    def _reset_recovery(self):
        if not hasattr(self, '_recovery_owner'):
            self._recovery_owner = object()
        self.epoch = getattr(self, 'epoch', 0) + 1
    def snapshot(self): return dict(owner=self._recovery_owner, epoch=self.epoch, state=copy_tensor_state(self._snapshot_state()))
    def restore(self, snapshot):
        if snapshot.get('owner') is not self._recovery_owner or snapshot.get('epoch') != self.epoch:
            raise ValueError('Snapshot belongs to another plan or reset epoch')
        self._load_recovery_state(copy_tensor_state(snapshot['state']))
    def clone(self):
        if self._shallow_clone:
            result = copy.copy(self)
            result.restore(self.snapshot())
            return result
        return copy.deepcopy(self, {id(self._recovery_owner): self._recovery_owner})

class CanvasProgram(SnapshotProgram):
    _shallow_clone = True
    def __init__(self, module, example, canvas_rows, max_length=None, pinned=None, revision=None):
        self.module, self.example = module, example.detach().clone(memory_format=torch.contiguous_format)
        self.input_shape, self.input_dtype, self.input_device = tuple(self.example.shape[1:]), self.example.dtype, self.example.device
        self.canvas_rows = None if canvas_rows is None else int(canvas_rows)
        self.declared_block, self.revision, self.max_length, self.pinned = self.canvas_rows, revision, max_length, pinned
        limit = max_length if max_length is not None else 2**63 - 1
        self.position_limit = min(limit, pinned) if pinned is not None else limit
        self.position, self.epoch, self._recovery_owner, self.open_block = 0, 0, object(), None
    @contextmanager
    def _rollback_on_failure(self):
        saved = (self.position, self.open_block, self.epoch)
        try:
            yield
        except BaseException:
            self.position, self.open_block, self.epoch = saved
            raise
    grain = property(lambda self: self.canvas_rows)
    def reset(self):
        self.position, self.open_block = 0, None
        self._reset_recovery()
    def _snapshot_state(self): return dict(position=self.position, open_block=self.open_block)
    def _load_recovery_state(self, state): self.position, self.open_block = state['position'], state['open_block']
    def retained_tensors(self): return []  # Pending canvas rows are not committed retained state.
    def append(self, tokens, *, allow_unverified_numerics=False, _from_revise=False):
        if self.canvas_rows is None:
            raise ValueError('A revisable prefix has no row append: use revise() with the whole prefix')
        if not _from_revise:
            raise ValueError(f'A canvas plan advances one canvas of {self.canvas_rows} rows at a time: use revise(); append would claim one row is a step')
        raise ValueError('A canvas plan has no row append: revise() is the only advance')
    def revise(self, values):
        validate_chunk_input(
            values, self.input_shape, self.input_dtype, self.input_device,
            msg='Expected a nonempty raw input chunk with the captured shape, device and dtype and without grad',
        )
        if self.canvas_rows is None and values.shape[0] > self.position_limit:
            raise ValueError('The revised prefix would exceed the declared length domain')
        with torch.inference_mode(False), torch.no_grad():
            owned = values.detach().clone(memory_format=torch.contiguous_format)
            if not torch.isfinite(owned).all().item():
                raise ValueError('Nonfinite canvas outside the research numerical domain')
            out = self.module(owned)
            rows = owned.shape[0] if self.canvas_rows is None else self.canvas_rows
            if not isinstance(out, torch.Tensor) or out.ndim < 1 or out.shape[0] != rows:
                raise ArithmeticError('The source Forward did not answer one canvas per step')
            if not torch.isfinite(out).all().item():
                raise ArithmeticError('Nonfinite source output')
            revisions = 1 if self.open_block is None else self.open_block['revisions'] + 1
            self.open_block = {'start': self.position, 'rows': owned, 'revisions': revisions}
            return out
    def retention(self, committed=None):
        committed, unblocked = (self.position if committed is None else committed), self.canvas_rows is None
        return {
            'items': [], 'committed': committed, 'retained_bytes': 0, 'demand_bound_bytes': 0, 'peak_bytes': 0,
            'bounded': True, 'recoverability': 'truncatable' if unblocked else 'block_truncatable',
            'truncatable': unblocked, 'block_truncatable': not unblocked, 'block': self.canvas_rows,
            'block_items': [], 'length_bound_items': [],
            'truncation_cost': {'kind': 'canvas', 'block': self.canvas_rows, 'recommit': 1,
                                'detail': 'the whole source prefix; no committed state' if unblocked else f'one canvas of {self.canvas_rows} rows'}}
    def commit(self, values):
        if self.canvas_rows is None:
            raise ValueError('A revisable prefix has no independent canvas commits: use revise()')
        if self.position + self.canvas_rows > self.position_limit:
            raise ValueError('The committed canvas would exceed the declared length domain')
        with self._rollback_on_failure():
            out = self.revise(values)
            self.position += self.canvas_rows
            self.open_block = None
            return out
    def truncate(self, length):
        if not 0 <= length <= self.position:
            raise ValueError(f'Cannot truncate to {length} from {self.position} committed tokens')
        if self.canvas_rows is not None and length % self.canvas_rows:
            below = length - length % self.canvas_rows
            raise ValueError(f'a canvas plan cuts only at canvas boundaries: {self.canvas_rows} rows per step, and {length} is not a multiple of it (the nearest are {below} and {below + self.canvas_rows})')
        with self._rollback_on_failure():
            self.open_block, self.position = None, length
            return self
    def describe(self):
        return {
            'schedule': [], 'mode': 'canvas', 'boundary': 'canonical', 'canvas_rows': self.canvas_rows,
            'revision': self.revision, 'input_shape': self.input_shape, 'input_dtype': str(self.input_dtype),
            'output_semantics': 'whole prefix, including replacements of earlier rows, written by revise()' if self.canvas_rows is None else 'one whole canvas per step, written by revise()',
            'length_domain': {'canvas': self.canvas_rows, 'max': self.max_length},
            'position_metadata': {'committed_tokens': self.position, 'limit': self.position_limit},
            'cost_per_step': 'one source Forward over the canvas; no row reuse',
            'numerics': 'the source Forward itself, executed unmodified', 'scope': 'a family whose step refines a whole canvas'}

class AlignedRegion:
    def __init__(self, program):
        if program.position != 0:
            raise ValueError('alignment requires a fresh derived plan')
        self.program, self.inputs, self.outputs = program, None, []
        self.short, self.first_changed = {0: program.snapshot()}, 0
    def replace(self, rows, *, allow_unverified_numerics=False):
        saved, outputs, short = self.program.snapshot(), list(self.outputs), dict(self.short)
        try:
            return self._replace(rows, allow_unverified_numerics=allow_unverified_numerics)
        except Exception:
            self.program.restore(saved)
            self.outputs, self.short = outputs, short
            raise
    def _replace(self, rows, *, allow_unverified_numerics=False):
        if not allow_unverified_numerics:
            raise ArithmeticError('aligned derived execution requires explicit numerical opt-in')
        if not isinstance(rows, torch.Tensor) or rows.ndim < 1 or rows.shape[0] == 0:
            raise ValueError('expected nonempty region rows')
        first = 0
        if self.inputs is not None:
            if rows.shape[1:] != self.inputs.shape[1:] or rows.dtype != self.inputs.dtype or rows.device != self.inputs.device:
                raise ValueError('region feature dimensions, dtype and device must remain unchanged')
            shared = min(rows.shape[0], self.inputs.shape[0])
            changed = (rows[:shared] != self.inputs[:shared]).reshape(shared, -1).any(1).nonzero()
            first = int(changed[0].item()) if changed.numel() else shared
            if first < self.program.position:
                self.program.restore(self.short[first]) if first < 2 else self.program.truncate(first)
            self.outputs = self.outputs[:first]
        for index in range(first, rows.shape[0]):
            self.outputs.append(self.program.append(rows[index:index + 1].contiguous(), allow_unverified_numerics=True))
            if index == 0:
                self.short[1] = self.program.snapshot()
        self.inputs, self.first_changed = rows.clone(), first
        return torch.cat(self.outputs)

def _bank_slice(pool, entry, clone):
    rows, axis = entry['rows'], entry['axis']
    if not rows:
        return torch.zeros(bank_shape(entry), dtype=pool.dtype, device=pool.device), False
    slots, n = entry['slots'], len(entry['slots'])
    if n == 1 or (n > 1 and slots[-1] - slots[0] == n - 1 and all(slots[i] == slots[0] + i for i in range(1, n))):
        view = torch.movedim(pool[slots[0]:slots[0] + n].reshape(-1, *pool.shape[2:]).narrow(0, 0, rows), 0, axis)
        return (view.clone() if clone else view), True
    idx = torch.tensor(slots, dtype=torch.long, device=pool.device)
    return torch.movedim(pool.index_select(0, idx).reshape(-1, *pool.shape[2:]).narrow(0, 0, rows), 0, axis), False

def gather(table: Any, entry: dict[str, Any], pools: dict[str, Any]) -> Any: return _bank_slice(pools[entry['operand']], entry, True)[0]
def bank_view(pools: dict[str, Any], entry: dict[str, Any]) -> tuple[Any, bool]: return _bank_slice(pools[entry['operand']], entry, False)
def bank_shape(entry: dict[str, Any]) -> tuple[int, ...]:
    shape = list(entry['row_shape'])
    shape.insert(entry['axis'], entry['rows'])
    return tuple(shape)
