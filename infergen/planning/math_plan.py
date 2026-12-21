"""DynamicValueAttention, MathPlan, dynamic patch compilation, and synthesize_forward()."""
from __future__ import annotations
import contextlib
from functools import reduce
import operator
import sys
import types
import uuid

import sympy
import torch
from torch import nn
from torch.fx import Graph, GraphModule
from torch.fx.experimental import _config
from torch.fx.experimental.symbolic_shapes import PendingUnbackedSymbolNotFound
from torch.fx.graph import CodeGen
from torch.overrides import TorchFunctionMode
from torch._dynamo.exc import UserError

from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.capture.contract import (
    eliminate_identity_dropout, eliminate_metadata_asserts, eliminate_set_grad_hop,
    export_forward, time_axis_law_of, validate_graph_purity)
from infergen.compiler.capture.feature_bridge import validate_purity
from infergen.ir import CompileContext, SequenceProgram
from infergen.state import AlignedRegion, SnapshotProgram

from infergen.planning.sparse import (
    _require_opt_in,
    _check_finite,
    _retention_report,
    _rope_theta,
    _get_attr,
    synthesize_native_with_fallback,
    _clone_module_shell,
    candidate,
    synthesize,
)

class DynamicValueAttention(nn.Module):
    kind = 'dynamic_value_attention'
    def __init__(self, math, coordinates, example):
        super().__init__()
        self.math, self.coordinates, self.example, self.input_rows, self.realign = math, coordinates, example, None, False
    def reset(self): self.input_rows = None
    def forward(self, x, positions):
        unbatched = x.ndim == 2
        x = x.unsqueeze(0) if unbatched else x
        history = x if self.realign or self.input_rows is None else torch.cat((self.input_rows, x), dim=1)
        output = self.math(history, *(v.to(device=x.device) for v in self.coordinates(self.example.new_zeros(history.shape[1]))))
        self.input_rows = history.detach().clone()
        output = output if self.realign else output[:, -x.shape[1]:]
        return output.squeeze(0) if unbatched else output

class MathRegion(nn.Module):
    def __init__(self, math):
        super().__init__()
        self.math = math
    def forward(self, x): return self.math(x)

class MathPlan(SnapshotProgram):
    def __init__(self, graph, specs, example, max_length):
        self.graph, self.specs, self.example, self.max_length = graph, specs, example, max_length
        self.regions = [m for m in graph.modules() if isinstance(m, DynamicValueAttention)]
        self.reset()
    states = property(lambda self: dict(tokens=self.tokens, regions=[r.input_rows for r in self.regions]))
    def _snapshot_state(self): return dict(position=self.position, **self.states)
    def retained_tensors(self): return [self.tokens, *(r.input_rows for r in self.regions if r.input_rows is not None)]
    def reset(self):
        self.position, self.tokens = 0, self.example[:0].clone()
        self._reset_recovery()
        for region in self.regions:
            region.reset()
    def _load_recovery_state(self, state):
        position, tokens, rows = state['position'], state['tokens'], state['regions']
        if (type(position) is not int or not 0 <= position <= self.max_length or not isinstance(tokens, torch.Tensor)
                or tokens.shape != (position,) or tokens.dtype != self.example.dtype or tokens.device != self.example.device
                or len(rows) != len(self.regions)
                or any((row is not None if position == 0 else
                        not isinstance(row, torch.Tensor) or row.shape != (1, position, r.math.q_proj.in_features)
                        or row.dtype != r.math.q_proj.weight.dtype or row.device != self.example.device)
                       for r, row in zip(self.regions, rows))):
            raise ValueError('Snapshot does not match this math plan state layout')
        self.position, self.tokens = position, tokens
        for region, row in zip(self.regions, rows):
            region.input_rows = row
    def retention(self, committed=None):
        committed = self.position if committed is None else committed
        size = committed * (self.example.element_size() + sum(r.math.q_proj.in_features * r.math.q_proj.weight.element_size() for r in self.regions))
        return _retention_report(committed, size, [dict(item='dynamic_value_rows', kind='dynamic_value_attention', retained_bytes=size, bounded=False, truncatable=False)],
                                 recoverability='length_bound', length_bound_items=['dynamic_value_rows'])
    def truncate(self, length):
        if type(length) is not int or length != self.position:
            raise ValueError('Dynamic value state is length_bound; restore a saved snapshot')
        return self
    def append(self, tokens, *, allow_unverified_numerics=False):
        _require_opt_in(allow_unverified_numerics)
        if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 1 or tokens.dtype != self.example.dtype
                or tokens.device != self.example.device or not tokens.is_contiguous() or not tokens.numel()):
            raise ValueError('Expected a contiguous token chunk matching the captured dtype and device')
        if self.position + tokens.numel() > self.max_length:
            raise ValueError('Prefix exceeds the declared length domain')
        snapshot = self.snapshot()
        try:
            outputs = []
            with torch.no_grad():
                for token in tokens.split(1):
                    history = torch.cat((self.tokens, token))
                    realign = history.numel() > min(r.math.keep_window_size for r in self.regions)
                    for region in self.regions:
                        region.realign = realign
                    value, = self.graph(history if realign else token,
                                        torch.arange(history.numel(), device=token.device) if realign else token.new_tensor([self.position]))
                    _check_finite(value, ArithmeticError, 'Nonfinite math plan output')
                    outputs.append(value[-1:].clone())
                    self.tokens, self.position = history, history.numel()
            return torch.cat(outputs)
        except BaseException:
            self.restore(snapshot)
            raise
    def describe(self):
        return dict(mode='derived', execution='torch_math', engine_required=False, schedule=self.specs, position=self.position, max_length=self.max_length,
                    state=dict(tokens='committed token IDs', dynamic_value_attention='per-layer input rows; coordinates regenerated at each transition'),
                    alignment='append one row; rebase every layer above the top-k window',
                    cost='own torch mathematics; attention recomputes its prefix; above the window the decoder prefix is realigned')

def synthesize_math_plan(source: nn.Module, example: torch.Tensor, *, max_length: int) -> MathPlan:
    from infergen.acceleration.lowering import lower
    from infergen.acceleration.emission import EmissionReference
    if (not isinstance(example, torch.Tensor) or example.ndim != 1 or example.dtype != torch.int64 or example.numel() < 3
            or example.device.type not in ('cpu', 'cuda') or not example.is_contiguous() or example.storage_offset() != 0):
        raise ValueError('Math plan capture requires contiguous int64 tokens with length >= 3')
    config = next((m.config for m in source.modules() if hasattr(m, 'config')), None)
    if config is None or not hasattr(config, 'max_position_embeddings'):
        raise ValueError('Math plan requires a declared position domain')
    max_length = config.max_position_embeddings if max_length is None else max_length
    if type(max_length) is not int or max_length < example.numel():
        raise ValueError('max_length must cover the capture example')
    specs, graph = lower(source, example, max_length=max_length, rope_theta=_rope_theta(config),
                         max_position=config.max_position_embeddings, fuse_residual_norm=False)
    if any(s['kind'] == 'attention' and not s.get('dynamic_key_bias') for s in specs):
        raise ValueError('Math plan requires certified dynamic value attention in every attention region')
    for index, spec in enumerate(specs):
        ref = graph.get_submodule(f'kernels_{index}')
        if not isinstance(ref, EmissionReference):
            raise ValueError('Math plan requires a certified arithmetic region')
        if spec.get('dynamic_key_bias'):
            spec['kind'] = DynamicValueAttention.kind
            region = DynamicValueAttention(ref.native, ref.coordinates, example)
        elif spec['kind'] in ('norm', 'mlp', 'dense_mlp'):
            region = MathRegion(ref.native)
        else:
            raise ValueError(f'Math plan has no transition for {spec["kind"]}')
        graph.set_submodule(f'kernels_{index}', region)
    graph.graph.set_codegen(CodeGen())
    executable = GraphModule(graph, graph.graph)
    executable.delete_all_unused_submodules()
    return MathPlan(_clone_module_shell(executable), specs, example.detach().clone(), max_length)

class _RuntimeSlice(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.storage = {}
    def __torch_function__(self, func, types, args=(), kwargs=None):
        name, schema = getattr(func, '__name__', ''), getattr(func, '_schema', None)
        writes = (name == '__setitem__' or name.endswith('_') and not name.endswith('__')
                  or schema is not None and any(a.alias_info is not None and a.alias_info.is_write for a in schema.arguments))
        if writes and any(isinstance(arg, torch.Tensor) and arg.untyped_storage()._cdata in self.storage
                          for arg in torch.utils._pytree.tree_leaves((args, kwargs or {}))):
            raise ValueError('runtime slice aliases must remain read-only')
        if func is torch.Tensor.__getitem__ and len(args) == 2 and isinstance(args[1], tuple):
            x, key = args
            if (x.ndim == 2 and len(key) == 2 and all(isinstance(k, slice) for k in key) and key[0] == slice(None)
                    and key[1].start is None and key[1].step is None and isinstance(key[1].stop, torch.Tensor)
                    and key[1].stop.ndim == 0 and key[1].stop.dtype == torch.int64):
                end = torch.where(key[1].stop < 0, key[1].stop + x.shape[1], key[1].stop)
                result = x.clone() if type(x.shape[1]) is int and x.shape[1] == 0 else x[:, torch.arange(x.shape[1], device=x.device) < end]
                for value in (x, result):
                    self.storage[value.untyped_storage()._cdata] = value.untyped_storage()
                return result
        return func(*args, **(kwargs or {}))

@contextlib.contextmanager
def _categorical_math(validation, logits=None):
    original = torch.distributions.Categorical.__init__
    def constructor(self, *args, **kwargs):
        if type(self) is not torch.distributions.Categorical:
            raise ValueError('categorical subclasses need their own validation contract')
        if logits is not None:
            logits.append(args[1] if len(args) > 1 else kwargs.get('logits'))
        flag = args[2] if len(args) > 2 else kwargs.get('validate_args')
        validation.append(self._validate_args if flag is None else flag)
        args, kwargs = ((*args[:2], False), kwargs) if len(args) > 2 else (args, {**kwargs, 'validate_args': False})
        return original(self, *args, **kwargs)
    torch.distributions.Categorical.__init__ = constructor
    try:
        yield
    finally:
        torch.distributions.Categorical.__init__ = original

def _capture_with_categorical(source, example, err, dynamic_shapes=None):
    validation, observed = [], []
    with torch.no_grad(), _RuntimeSlice(), _categorical_math(validation, observed), _config.patch(backed_size_oblivious=True):
        exported = torch.export.export(source, (example,), dynamic_shapes=dynamic_shapes, strict=False)
    for fn in (eliminate_identity_dropout, eliminate_set_grad_hop, eliminate_metadata_asserts, validate_purity):
        fn(exported)
    flags = set(validation)
    if len(validation) != 1 or len(flags) != 1:
        raise ValueError(err)
    return exported, flags.pop(), observed

def _math_module(root, graph):
    lifted, env, attrs = Graph(), {}, []
    for node in graph.nodes:
        if node.op == 'get_attr':
            value = _get_attr(root, node.target)
            if not isinstance(value, torch.Tensor):
                raise ValueError('dynamic mathematical regions require tensor state')
            attrs.append((node.target, value))
            env[node] = lifted.placeholder(node.name)
            env[node].meta = dict(node.meta)
        else:
            env[node] = lifted.node_copy(node, lambda arg: env[arg])
    validate_graph_purity(lifted, ValueError)
    code = GraphModule(root, graph).graph.python_code('self')
    namespace = types.ModuleType('infergen_dynamic_math_' + uuid.uuid4().hex)
    namespace.__dict__.update(code.globals)
    sys.modules[namespace.__name__] = namespace
    exec(compile(code.src, '<captured-dynamic-math>', 'exec'), namespace.__dict__)
    result = nn.Module()
    for target, value in attrs:
        owner, parts = result, target.split('.')
        for part in parts[:-1]:
            if not hasattr(owner, part):
                owner.add_module(part, nn.Module())
            owner = getattr(owner, part)
        (owner.register_parameter if isinstance(value, nn.Parameter) else owner.register_buffer)(parts[-1], value)
    result.forward = types.MethodType(namespace.forward, result)
    return result.eval()

def _cut(root, target, inputs, *, squeeze=False):
    graph, env = Graph(), {}
    for node, name, batched in inputs:
        value = graph.placeholder(name)
        env[node] = graph.call_function(torch.ops.aten.unsqueeze.default, (value, 0)) if batched else value
    def copy_node(node):
        if node not in env:
            if node.op == 'placeholder':
                raise ValueError('region has an undeclared live input')
            env[node] = graph.node_copy(node, copy_node)
        return env[node]
    result = copy_node(target)
    graph.output(graph.call_function(torch.ops.aten.squeeze.dim, (result, 0)) if squeeze else result)
    return _math_module(root, graph)

def _boundaries(root, path, patch_tensor):
    members = {n for n in root.graph.nodes if any(p == path for p, _ in n.meta.get('nn_module_stack', {}).values())}
    inputs = list(dict.fromkeys(arg for n in members for arg in n.all_input_nodes if arg not in members and patch_tensor(arg)))
    outputs = [n for n in root.graph.nodes if n in members and patch_tensor(n) and any(u not in members for u in n.users)]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('causal patch region needs one patch input and one patch output')
    return inputs[0], outputs[0]

def _patch_math(root, boundary, output):
    graph = Graph()
    rows = graph.placeholder('rows')
    env = {boundary: graph.call_function(torch.ops.aten.unsqueeze.default, (rows, 0))}
    extent = boundary.meta['val'].shape[1].node.expr
    if len(extent.free_symbols) != 1:
        raise ValueError('patch extent needs one data-dependent counter')
    symbol, coordinate = next(iter(extent.free_symbols)), sympy.Symbol('patch_rows')
    solutions = sympy.solve(extent - coordinate, symbol)
    if len(solutions) != 1:
        raise ValueError('patch counter must have an invertible extent')
    length = graph.call_function(torch.ops.aten.sym_size.int, (rows, 0))
    def expression(expr):
        expr = expr.subs(symbol, solutions[0])
        if expr == coordinate:
            return length
        if expr.is_Integer:
            return int(expr)
        if not expr.free_symbols <= {coordinate}:
            raise ValueError('patch region also depends on the byte clock')
        if isinstance(expr, (sympy.Add, sympy.Mul)):
            op = operator.add if isinstance(expr, sympy.Add) else operator.mul
            return reduce(lambda a, b: graph.call_function(op, (a, b)), [expression(arg) for arg in expr.args])
        raise ValueError('patch coordinate expression has no scalar rule: ' + str(expr))
    def copy_node(node):
        if node not in env:
            value = node.meta.get('val')
            if isinstance(value, torch.SymInt):
                env[node] = expression(value.node.expr)
            elif node.op == 'placeholder':
                raise ValueError('patch region depends on byte values')
            else:
                env[node] = graph.node_copy(node, copy_node)
        return env[node]
    graph.output(graph.call_function(torch.ops.aten.squeeze.dim, (copy_node(output), 0)))
    return _math_module(root, graph)

def _logits(root, observed):
    if len(observed) != 1 or not isinstance(observed[0], torch.Tensor):
        raise ValueError('dynamic region needs one observed logits validation boundary')
    identity = lambda v: (v.untyped_storage()._cdata, v.dtype, tuple(map(str, v.shape)), tuple(map(str, v.stride())), str(v.storage_offset()))
    expected = identity(observed[0])
    candidates = [n for n in root.graph.nodes if isinstance(n.meta.get('val'), torch.Tensor) and identity(n.meta['val']) == expected]
    if len(candidates) != 1:
        raise ValueError('categorical validation input was eliminated or aliases multiple graph values')
    return candidates[0]

class CapturedPatchPlan:
    kind = 'dynamic_patch'
    def __init__(self, parts, program, max_length, validate_args):
        from infergen.compiler.region import MemoizedState
        self.parts, self.max_length, self.validate_args = parts, max_length, validate_args
        self.input_device, self.input_dtype, self.input_shape = program.input_device, torch.int64, ()
        self.region, self.tokens = AlignedRegion(program), None
        self.compiled_guard = MemoizedState(nn.ModuleDict({f'{k}_{n}': m for k, regions in parts.items() for n, m in regions.items()}).eval(), [])
    position = property(lambda self: 0 if self.tokens is None else self.tokens.numel())
    def append(self, tokens, *, allow_unverified_numerics=False):
        _require_opt_in(allow_unverified_numerics, 'dynamic derived execution requires explicit numerical opt-in')
        if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 1 or tokens.dtype != self.input_dtype or tokens.device != self.input_device
                or tokens.layout != torch.strided or tokens.numel() == 0 or self.position + tokens.numel() > self.max_length):
            raise ValueError('expected nonempty int64 bytes within the captured length interval')
        self.compiled_guard.check()
        before = self.snapshot()
        try:
            with torch.inference_mode(False), torch.no_grad():
                prefix = tokens.clone() if self.tokens is None else torch.cat((self.tokens, tokens))
                parts = self.parts[1 if prefix.numel() == 1 else 2]
                torch.distributions.Categorical(logits=parts['logits'](prefix), validate_args=self.validate_args[0 if prefix.numel() == 1 else 1])
                hidden = self.region.replace(parts['prefix'](prefix), allow_unverified_numerics=True)
                output = parts['suffix'](prefix, hidden)[-tokens.numel():]
                self.tokens = prefix
                return output
        except Exception:
            self.restore(before)
            raise
    def snapshot(self): return dict(owner=self, tokens=self.tokens, patch=self.region.program.snapshot(), inputs=self.region.inputs, outputs=list(self.region.outputs), short=dict(self.region.short), first_changed=self.region.first_changed)
    def restore(self, snapshot):
        if snapshot.get('owner') is not self:
            raise ValueError('dynamic snapshot belongs to another plan')
        self.region.program.restore(snapshot['patch'])
        self.tokens, self.region.inputs = snapshot['tokens'], snapshot['inputs']
        self.region.outputs, self.region.short, self.region.first_changed = list(snapshot['outputs']), dict(snapshot['short']), snapshot['first_changed']
    def reset(self):
        program = self.region.program
        program.reset()
        self.region, self.tokens = AlignedRegion(program), None
    def describe(self):
        return dict(kind=self.kind, mode='dynamic_regions', boundary='canonical', execution='native', engine_dependency=None,
                    byte_position=self.position, patch_position=self.region.program.position, byte_regions='current-prefix replay',
                    patch_region='derived row state', max_length=self.max_length, length_domain=dict(singleton=1, dynamic_min=2, dynamic_max=self.max_length))

def compile_dynamic_patch(source, example, *, max_length, compile_patch, external_libraries=()):
    from infergen.compiler.region import MemoizedState
    if (not isinstance(example, torch.Tensor) or example.ndim != 1 or example.dtype != torch.int64 or example.layout != torch.strided
            or not example.is_contiguous() or example.storage_offset() != 0 or not 2 <= example.numel() <= max_length):
        raise ValueError('dynamic patch capture needs at least two int64 example bytes')
    if any(module.training for module in source.modules()):
        raise ValueError('captured dynamic source modules must remain in eval mode')
    source_guard = MemoizedState(source, [], external_libraries)
    dynamic, dyn_flag, observed = _capture_with_categorical(source, example, 'categorical validation settings differ between dynamic regions', dynamic_shapes=({0: torch.export.Dim('bytes', min=2, max=max_length)},))
    root = dynamic.module(check_guards=False)
    byte_symbols = next(n for n in root.graph.nodes if n.op == 'placeholder').meta['val'].shape[0].node.expr.free_symbols
    patch_tensor = lambda n: isinstance(n.meta.get('val'), torch.Tensor) and n.meta['val'].ndim == 3 and isinstance(n.meta['val'].shape[1], torch.SymInt) and bool(n.meta['val'].shape[1].node.expr.free_symbols - byte_symbols)
    failures = []
    for path, module in source.named_modules():
        if not any(isinstance(child, nn.ModuleList) for child in module.children()):
            continue
        try:
            boundary, output = _boundaries(root, path, patch_tensor)
            program = compile_patch(_patch_math(root, boundary, output),
                                    torch.zeros(8, int(boundary.meta['val'].shape[-1]), dtype=boundary.meta['val'].dtype, device=example.device),
                                    max_length=2**31 - 1, derived_only=True)
        except (ValueError, RuntimeError) as error:
            failures.append(str(error))
            continue
        break
    else:
        raise ValueError('no independently derived causal patch region: ' + '; '.join(failures))
    singleton, single_flag, observed_single = _capture_with_categorical(source, example[:1], 'singleton categorical validation settings are ambiguous')
    parts = {}
    for key, body, obs in ((1, singleton.module(check_guards=False), observed_single), (2, root, observed)):
        is_tensor = patch_tensor if key == 2 else (lambda n: isinstance(n.meta.get('val'), torch.Tensor) and n.meta['val'].ndim == 3)
        boundary, output = _boundaries(body, path, is_tensor)
        raw, final = next(n for n in body.graph.nodes if n.op == 'placeholder'), next(n for n in body.graph.nodes if n.op == 'output').args[0][0]
        parts[key] = dict(prefix=_cut(body, boundary, [(raw, 'tokens', False)], squeeze=True),
                          suffix=_cut(body, final, [(raw, 'tokens', False), (output, 'patch_rows', True)]),
                          logits=_cut(body, _logits(body, obs), [(raw, 'tokens', False)]))
    source_guard.check()
    return CapturedPatchPlan(parts, program, max_length, (single_flag, dyn_flag))

def synthesize_forward(module: nn.Module, example: torch.Tensor, term_budget: int = 64, *, max_length: int | None = None, input_time_axis: int | None = None,
                       output_time_axis: int = 0, forward_args: tuple = (), forward_kwargs: dict | None = None, output_path: tuple = (),
                       derived_only: bool = False, external_libraries: tuple[str, ...] = (), causal_masks: tuple = (), pinned_axes: tuple = (),
                       prefix_inputs: tuple = (), probe_example: torch.Tensor | None = None, op_probe: bool = False,
                       allow_non_causal: bool = False) -> SequenceProgram:
    from infergen.compiler import program as compiler
    from infergen.runtime.replay import synthesize_replay
    replay = lambda reason, **kw: synthesize_replay(module, example, probe_example=probe_example, op_probe=op_probe, reason=reason, **kw)
    region = getattr(module, '_infergen_dynamic_region', None)
    if region is not None:
        if derived_only:
            raise Unsupported('Content-sized patch regions currently use outer prefix replay')
        if input_time_axis is not None or output_time_axis != 0 or forward_args or forward_kwargs is not None or output_path or pinned_axes or prefix_inputs:
            raise Unsupported('Content-sized patch regions require the canonical byte-stream boundary')
        return region.plan(example, max_length=max_length)
    if not pinned_axes and candidate(module) and isinstance(example, torch.Tensor):
        canonical = input_time_axis is None and example.ndim == 1 and output_time_axis == 0 and not forward_args and forward_kwargs is None and not output_path
        batched = input_time_axis == 1 and output_time_axis == 1 and example.ndim == 2
        if canonical or batched:
            try:
                return synthesize(module, example, max_length=max_length, batched=batched, args=forward_args, kwargs=forward_kwargs, output_path=output_path)
            except (compiler.ExportRejected + (ValueError, AttributeError, UserError)):
                pass
    if (input_time_axis is not None or type(output_time_axis) is not int or output_time_axis != 0
            or type(forward_args) is not tuple or forward_args or forward_kwargs is not None or type(output_path) is not tuple or output_path):
        return synthesize_native_with_fallback(
            module, example, term_budget, max_length, 0 if input_time_axis is None else input_time_axis,
            output_time_axis, forward_args, {} if forward_kwargs is None else forward_kwargs,
            output_path, derived_only=derived_only, external_libraries=external_libraries)
    pinned = tuple(pinned_axes)
    if pinned:
        if pinned != ('time',):
            raise Unsupported(f"Only ('time',) can be pinned, not {pinned!r}: an axis that is not declared stays symbolic, and naming one this capture cannot pin is a caller error")
        if not isinstance(example, torch.Tensor) or example.ndim != 1:
            raise Unsupported('A pinned time axis needs a one-dimensional token stream')
        return replay(f'declared pin: the capture is only claimed at T={example.shape[0]}, so the plan replays the prefix instead of deriving a plan over a symbolic axis',
                      max_length=example.shape[0] if max_length is None else max_length, pinned=example.shape[0])
    if any(hasattr(m, 'dt_proj') and hasattr(m, 'A') and hasattr(m, 'q_proj') for m in module.modules()):
        try:
            return synthesize_math_plan(module, example, max_length=max_length)
        except (Unsupported, ValueError):
            pass
    context = CompileContext(max_length=max_length, term_budget=term_budget, derived_only=derived_only,
                             external_libraries=external_libraries)
    return _compile_stream(module, example, context, causal_masks, prefix_inputs, replay, allow_non_causal=allow_non_causal)


def _compile_stream(module, example, context: CompileContext, causal_masks, prefix_inputs, replay, *, allow_non_causal=False):
    from infergen.compiler import program as compiler
    from infergen.acceleration import primitives as gated_delta
    max_length = context.max_length
    try:
        return compiler.synthesize_stream(module, example, context.term_budget, max_length=max_length, external_libraries=context.external_libraries,
                                          causal_masks=causal_masks, prefix_inputs=prefix_inputs, boundaries=gated_delta)
    except (Unsupported, PendingUnbackedSymbolNotFound) as declined:
        if (max_length is not None and not causal_masks and not prefix_inputs and isinstance(example, torch.Tensor)
                and example.ndim == 1 and example.dtype == torch.int64
                and (isinstance(declined, PendingUnbackedSymbolNotFound) or 'data-dependent' in str(declined))):
            try:
                return synthesize_dynamic_patch(module, example, max_length=max_length, external_libraries=context.external_libraries)
            except (ValueError, RuntimeError):
                pass
        if context.derived_only:
            raise
        law = time_axis_law_of(str(declined)) or ('length-exact' if 'carries no length interval' in str(declined) else None)
        if law is not None:
            return replay(f'time-axis law {law}: the forward has no graph valid across lengths, so this plan replays the prefix and claims only T={example.shape[0]}',
                          max_length=max_length, pinned=example.shape[0])
        return replay(f'derived synthesis declined: {declined}', max_length=max_length, verify_causal=not allow_non_causal)

def synthesize_static_export(module, example, *, max_length=None):
    if not isinstance(example, torch.Tensor) or example.requires_grad or not example.is_contiguous() or example.shape[0] < 2:
        raise ValueError('Static capture expects a contiguous prefix example with T >= 2')
    length = example.shape[0] if max_length is None else max_length
    if type(length) is not int or length < example.shape[0]:
        raise ValueError('max_length must be an integer covering the capture example')
    export_forward(module, (example.clone(),), strict=None)
    from infergen.runtime.replay import synthesize_replay
    return synthesize_replay(module, example, max_length=length,
                             reason='static capture: the forward steps over the time axis in Python, so no graph with a length constraint exists; this plan replays the prefix')

def synthesize_dynamic_region(module, examples, *, dynamic_shapes):
    from infergen.acceleration.structured_region import synthesize_region
    return synthesize_region(module, examples, dynamic_shapes=dynamic_shapes)

def synthesize_dynamic_patch(source, example, *, max_length, external_libraries=()):
    return compile_dynamic_patch(source, example, max_length=max_length, external_libraries=external_libraries, compile_patch=synthesize_forward)
