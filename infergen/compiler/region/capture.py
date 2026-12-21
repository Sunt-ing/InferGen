"""Forward capture, input contracts, tensor identity, and memoized state."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import copy, dataclasses, dis, enum, functools, inspect, operator, os, types, typing
from typing import Any

import sympy
import torch
from torch import fx
from torch.fx.experimental import _config
from torch.utils._pytree import tree_flatten

from infergen.compiler.analysis.index_domains import (
    _safe_op_cache,
    pure_pointwise as _pure_pointwise,  # noqa: F401
)
from infergen.compiler.analysis.ops import (
    PARTITION,  # noqa: F401
    PROJECTION,  # noqa: F401
    is_tensor_node as tensor,  # noqa: F401
)
from infergen.compiler.analysis.sparse_demand import cpu_precision_state
from infergen.compiler.analysis.stream_rules import _linear_coeff
from infergen.compiler.capture.contract import (
    _export_with_strict_fallback,
    metadata_assert_proven,
    normalize_segmented_mm,
)


class RegionError(ValueError): pass
class FiniteDomainError(RegionError): pass

_METADATA_OPS = frozenset(('aten.sym_size.int', 'aten.sym_numel.default', 'aten.sym_stride.int', 'aten.sym_storage_offset.default'))
_LOSS_OPS = frozenset(('aten.cross_entropy_loss.default', 'aten.nll_loss.default', 'aten.nll_loss2d.default',
                       'aten.nll_loss_forward.default', 'aten.nll_loss2d_forward.default'))
_SCALAR_PREDICATE_OPS = frozenset((operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge,
                                   operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod,
                                   operator.and_, operator.or_, operator.not_))

def _req(ok, msg, exc=RegionError):
    if not ok: raise exc(msg)
def _vreq(ok, msg):
    if not ok: raise ValueError(msg)
def _unsupported(msg):
    from infergen.compiler.capture.algebra_core import Unsupported
    raise Unsupported(msg)
def _free_sym_axes(shape): return tuple(i for i, d in enumerate(shape) if isinstance(d, torch.SymInt) and d.node.expr.free_symbols)
def _user_input_specs(program): return [s for s in program.graph_signature.input_specs if s.kind.name == "USER_INPUT"]
def _with_axis(box, axis, interval): return (*box[:axis], interval, *box[axis + 1:])
def _box_shape(box): return tuple(hi - lo for lo, hi in box)
def _broadcast_shape(shape, box):
    sel = box[-len(shape):] if shape else ()
    return tuple((0, 1) if d == 1 else pair for d, pair in zip(shape, sel))
def _same_mapping(actual, expected): return actual.keys() == expected.keys() and all(actual[k] is p for k, p in expected.items())
def _storage_bytes(caches):
    return sum({(str(c['value'].device), c['value'].untyped_storage().data_ptr()):
                c['value'].untyped_storage().nbytes() for c in caches}.values())

def copy_graph_module(module):
    result = copy.deepcopy(module)
    for original, copied in zip(module.graph.nodes, result.graph.nodes, strict=True):
        copied.name = original.name
    return result

@dataclass(frozen=True)
class InputBinding:
    name: str
    kind: str
    target: str | None
    user_index: int | None = None

@dataclass(frozen=True)
class TensorInputContract:
    name: str
    user_index: int
    python_type: type
    shape: tuple
    stride: tuple
    storage_offset: Any
    dtype: torch.dtype
    device: torch.device
    layout: torch.layout
    requires_grad: bool

@dataclass
class CapturedForward:
    exported_program: torch.export.ExportedProgram
    graph_module: fx.GraphModule
    input_specs: tuple[InputBinding, ...]
    state: dict[str, Any]
    logits_source: dict[str, Any]
    input_tree_spec: Any
    input_alias_signature: Any
    layout_normalization: dict[str, Any]
    guard_pruning: dict[str, Any]
    shape_canonicalization: dict[str, Any]
    input_contracts: tuple[TensorInputContract, ...]
    guard_module: Any = None

    @property
    def logits_graph(self): return self.graph_module
    @property
    def user_input_names(self): return tuple(s.name for s in self.input_specs if s.kind == "USER_INPUT")
    @property
    def range_constraints(self): return self.exported_program.range_constraints
    @property
    def time_symbol(self):
        names = set(self.user_input_names)
        syms = {sym for n in self.graph_module.graph.nodes
                if n.name in names and isinstance(val := n.meta.get("val"), torch.Tensor)
                for d in val.shape if isinstance(d, torch.SymInt) for sym in d.node.expr.free_symbols}
        return next(iter(syms)) if len(syms) == 1 else None

    def bind_inputs(self, args: tuple, kwargs: dict | None = None):
        flat, spec = self.exported_program._get_flat_args_with_check(tuple(args), kwargs or {})
        _vreq(spec == self.input_tree_spec, "Arguments must match the tree used for torch.export capture")
        _vreq(_input_alias_signature(flat) == self.input_alias_signature, "Tensor input identity/storage aliases differ from the captured Forward")
        _check_tensor_contracts(self.input_contracts, flat, self.range_constraints)
        if self.guard_module is not None: self.guard_module(*flat)
        for p in self.shape_canonicalization["replacements"]:
            src, car, sa, ca = flat[p["source_user_index"]], flat[p["carrier_user_index"]], p["source_axis"], p["carrier_axis"]
            _vreq(src.ndim > sa and car.ndim > ca and src.shape[sa] == car.shape[ca],
                  "Input dimensions violate an exported shared-symbol shape constraint")
        return {s.name: flat[s.user_index] if s.kind == "USER_INPUT" else self.state[s.name] for s in self.input_specs}

    def bind(self, *args, **kwargs):
        values = self.bind_inputs(args, kwargs)
        return tuple(values[s.name] for s in self.input_specs)

    def run(self, *args, **kwargs): return self.graph_module(*self.bind(*args, **kwargs))

    def check_prefix_guards(self, length):
        if self.guard_module is None: return
        flat, symbol = tree_flatten(self.exported_program.example_inputs)[0], self.time_symbol
        def concrete(expr):
            val = expr.subs({symbol: length}) if symbol is not None else expr
            _vreq(not val.free_symbols and val.is_Integer is True, 'Cannot evaluate exported prefix metadata')
            return int(val)
        for c in self.input_contracts:
            shape, stride = tuple(map(concrete, c.shape)), tuple(map(concrete, c.stride))
            flat[c.user_index] = torch.empty_strided(
                shape, stride, device='meta', dtype=c.dtype, requires_grad=c.requires_grad
            ).as_strided(shape, stride, concrete(c.storage_offset))
        self.guard_module(*flat)

def _tensor_output(node):
    val = node.meta.get("val") if isinstance(node, fx.Node) else None
    return isinstance(val, torch.Tensor) and val.is_floating_point() and val.ndim >= 2

def _input_alias_signature(flat):
    pos = tuple(i for i, v in enumerate(flat) if isinstance(v, torch.Tensor))
    return pos, tuple((i, j, flat[i] is flat[j], torch._C._is_alias_of(flat[i], flat[j]))
                      for off, i in enumerate(pos) for j in pos[off + 1:])

def _symbolic_expression(value):
    return value.node.expr if isinstance(value, torch.SymInt) else sympy.sympify(value)

def _input_contracts(program, flat):
    nodes = {n.name: n for n in program.graph.nodes if n.op == "placeholder"}
    contracts = []
    for idx, spec in enumerate(_user_input_specs(program)):
        if not isinstance(ex := flat[idx], torch.Tensor): continue
        val = nodes[spec.arg.name].meta.get("val")
        _vreq(isinstance(val, torch.Tensor) and val.layout == torch.strided, "Only strided tensor inputs have a validated layout contract")
        contracts.append(TensorInputContract(
            spec.arg.name, idx, type(ex), tuple(map(_symbolic_expression, val.shape)),
            tuple(map(_symbolic_expression, val.stride())), _symbolic_expression(val.storage_offset()),
            val.dtype, val.device, val.layout, val.requires_grad))
    return tuple(contracts)

def _check_tensor_contracts(contracts, flat, ranges):
    from torch.utils._sympy.solve import try_solve
    subs, pending = {}, []
    for c in contracts:
        v = flat[c.user_index]
        _vreq(type(v) is c.python_type and (v.dtype, v.device, v.layout, v.requires_grad) == (c.dtype, c.device, c.layout, c.requires_grad),
              f"{c.name}: input type/dtype/device/layout/gradient metadata changed")
        _vreq(v.ndim == len(c.shape), f"{c.name}: input rank differs from the captured contract")
        pending.extend(zip(c.shape, v.shape))
    while pending:
        rem = []
        for expr, dim in pending:
            expr = expr.subs(subs)
            syms = expr.free_symbols
            if not syms: _vreq(expr == dim, "Input shape violates an exported symbolic dimension equality")
            elif len(syms) == 1:
                sym = next(iter(syms))
                sol = try_solve(sympy.Eq(expr, int(dim)), sym)
                _vreq(sol is not None and sol[1].is_Integer, "Cannot validate an exported symbolic input dimension")
                subs[sym] = int(sol[1])
            else: rem.append((expr, dim))
        _vreq(len(rem) < len(pending), "Cannot bind all exported input dimension symbols")
        pending = rem
    for expr, iv in ranges.items():
        val = expr.subs(subs)
        _vreq(val.free_symbols or (iv.lower <= val <= iv.upper), f"Input dimension {expr}={val} violates exported range {iv}")
    for c in contracts:
        v = flat[c.user_index]
        exp = [d.subs(subs) for d in (*c.stride, c.storage_offset)]
        _vreq(not any(d.free_symbols or d.is_Integer is not True for d in exp), f"{c.name}: cannot validate symbolic input layout")
        _vreq(tuple(int(d) for d in exp) == (*v.stride(), v.storage_offset()),
              f"{c.name}: input stride/storage_offset violates the captured Forward contract")

def _ancestors(node, stop_ops=()):
    seen, pending = set(), [node]
    while pending:
        cur = pending.pop()
        if not isinstance(cur, fx.Node) or cur in seen: continue
        seen.add(cur)
        if not (stop_ops and cur.op == "call_function" and str(cur.target) in stop_ops):
            pending.extend(cur.all_input_nodes)
    return seen

def _shape_only_predicate(node):
    if not isinstance(node, fx.Node): return isinstance(node, (bool, int, float))
    return (node.op == "call_function" and (str(node.target) in _METADATA_OPS
            or (node.target in _SCALAR_PREDICATE_OPS and all(_shape_only_predicate(v) for v in tree_flatten((node.args, node.kwargs))[0]))))

def _canonicalize_shape_carriers(program, graph_module, logits):
    data_nodes = _ancestors(logits, _METADATA_OPS)
    user_idx = {s.arg.name: i for i, s in enumerate(_user_input_specs(program))}
    data_in = [n for n in graph_module.graph.nodes if n.op == "placeholder" and n.name in user_idx and n in data_nodes]
    report = {"data_inputs": [n.name for n in data_in], "replacements": []}
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or str(node.target) != "aten.sym_size.int": continue
        src, sa = node.args
        val = src.meta.get("val")
        if (src.op != "placeholder" or src.name not in user_idx or src in data_nodes
                or not isinstance(val, torch.Tensor) or not isinstance(sa, int)): continue
        sa %= val.ndim
        if not isinstance(dim := val.shape[sa], torch.SymInt): continue
        match = next(((car, ax) for car in data_in if isinstance(car.meta.get("val"), torch.Tensor)
                      for ax, d in enumerate(car.meta["val"].shape)
                      if isinstance(d, torch.SymInt) and d.node.expr == dim.node.expr), None)
        if match is not None:
            car, ca = match
            node.args = (car, ca)
            report["replacements"].append({
                "node": node.name, "source": src.name, "source_axis": sa, "source_user_index": user_idx[src.name],
                "carrier": car.name, "carrier_axis": ca, "carrier_user_index": user_idx[car.name],
                "exported_expression": str(dim.node.expr),
                "proof": "Identical symbolic dimension expressions in exported input metadata."})
    return report

def _prune_loss_only_guards(program, graph_module, logits):
    user_names = {s.arg.name for s in _user_input_specs(program)}
    live_nodes = _ancestors(logits)
    live_names = {n.name for n in live_nodes if n.op == "placeholder"}
    dead_loss = {p.name for n in program.graph.nodes
                 if n.op == "call_function" and str(n.target) in _LOSS_OPS and len(n.args) >= 2
                 for p in _ancestors(n.args[1]) if p.op == "placeholder"} & user_names - live_names
    report = {"live_value_inputs": sorted(live_names & user_names), "loss_only_user_inputs": sorted(dead_loss), "removed": [], "retained": []}
    for node in list(graph_module.graph.nodes):
        tgt = str(node.target)
        if node.op != "call_function" or tgt not in ("aten._assert_tensor_metadata.default", "aten._assert_scalar.default"): continue
        roots = {n.name for n in _ancestors(node) if n.op == "placeholder"}
        item = {"node": node.name, "target": tgt, "placeholder_dependencies": sorted(roots)}
        meta_chk, shape_chk = tgt == "aten._assert_tensor_metadata.default", tgt == "aten._assert_scalar.default" and _shape_only_predicate(node.args[0])
        proved = False
        if meta_chk and node.args[0] not in live_nodes:
            proved = (metadata_assert_proven(node)
                      and any(n.op == 'call_function' and str(n.target) in _LOSS_OPS for n in _ancestors(node.args[0])))
        if not node.users and ((roots and roots <= dead_loss and (meta_chk or shape_chk)) or proved):
            if proved: item['proof'] = 'Dead loss dtype/device/layout assertion equals exported Tensor metadata'
            graph_module.graph.erase_node(node)
            report["removed"].append(item)
        else:
            item["reason"] = "Used result, live/parameter/unknown dependency, or a non-shape predicate; preserved."
            report["retained"].append(item)
    graph_module.graph.eliminate_dead_code()
    return report

def _select_logits(program, output_index, extract_loss_logits):
    nodes = {n.name: n for n in program.graph.nodes}
    outputs = []
    for spec in program.graph_signature.output_specs:
        _vreq(spec.kind.name == "USER_OUTPUT", f"Forward has an observable state effect: {spec.kind.name}")
        outputs.append(nodes.get(spec.arg.name))
    if output_index is not None:
        node = outputs[output_index]
        _vreq(_tensor_output(node), "Selected output is not a floating tensor with at least two dimensions")
        return node, {"kind": "declared_output", "output_index": output_index, "node": node.name}
    cands = [(i, n) for i, n in enumerate(outputs) if _tensor_output(n)]
    if len(cands) == 1: return cands[0][1], {"kind": "returned_tensor", "output_index": cands[0][0], "node": cands[0][1].name}
    _vreq(not cands, "Multiple possible logits outputs; provide output_index")
    _vreq(extract_loss_logits, "Forward exposes no logits tensor")
    losses = [n for n in program.graph.nodes if n.op == "call_function" and n.target == torch.ops.aten.cross_entropy_loss.default]
    _vreq(len(losses) == 1, "Loss-only extraction requires exactly one aten.cross_entropy_loss")
    loss, ce_in = losses[0], losses[0].args[0]
    node = ce_in
    if node.target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default):
        sv, fv = node.args[0].meta.get("val"), node.meta.get("val")
        if isinstance(sv, torch.Tensor) and sv.ndim >= 2 and isinstance(fv, torch.Tensor) and fv.ndim == 2 and str(sv.shape[-1]) == str(fv.shape[1]):
            node = node.args[0]
    _vreq(_tensor_output(node), "Cross-entropy input is not a supported logits tensor")
    return node, {"kind": "cross_entropy_input", "node": node.name, "loss_node": loss.name, "loss_input_node": ce_in.name,
                  "disclosure": "The original Forward returns loss only; logits are an existing graph intermediate."}

@torch.inference_mode(False)
def capture(model, args: tuple, *, dynamic_shapes=None, kwargs=None, output_index=None,
            extract_loss_logits=True, decompositions=None, strict=None, size_oblivious=False):
    _vreq(not any(m.training for m in model.modules()), "Capture requires every module to be in eval mode")
    kwargs = kwargs or {}
    from infergen.compiler.capture.normalize import NormalizeForward, disabled_autocast_regions, integral_arange
    ctx = _config.patch(backed_size_oblivious=True) if size_oblivious else nullcontext()
    with torch.no_grad(), ctx, integral_arange(), NormalizeForward(), disabled_autocast_regions():
        program = _export_with_strict_fallback(
            (model, tuple(args), kwargs), {'dynamic_shapes': dynamic_shapes, 'strict': strict}
        )
        guard_module = None
        if hasattr(program, '_guards_code'):
            orig = program.module(check_guards=True)
            if (guard_module := getattr(orig, '_guards_fn', None)) is not None:
                gn = [n for n in orig.graph.nodes if n.op == 'call_module' and n.target == '_guards_fn']
                ph = tuple(n for n in orig.graph.nodes if n.op == 'placeholder')
                _vreq(len(gn) == 1 and gn[0].args == ph and not gn[0].kwargs, 'Official export guard calling convention changed')
        if effects := [s.kind.name for s in program.graph_signature.output_specs if s.kind.name != "USER_OUTPUT"]:
            raise ValueError(f"Forward has observable state effects: {effects}")
        layout_nodes = []
        if decompositions:
            lops = {torch.ops.aten.view.default: torch.ops.aten.reshape.default,
                    torch.ops.aten.view_as.default: torch.ops.aten.reshape_as.default}
            for node in program.graph.nodes:
                if node.op == "call_function" and node.target in lops:
                    layout_nodes.append(node.name)
                    node.target = lops[node.target]
            program.graph_module.recompile()
        program = program.run_decompositions(decomp_table=decompositions or {})
        normalize_segmented_mm(program)
    selected, source = _select_logits(program, output_index, extract_loss_logits)
    graph_module = copy_graph_module(program.graph_module)
    g = graph_module.graph
    nodes = {n.name: n for n in g.nodes}
    next(n for n in g.nodes if n.op == "output").args = (nodes[selected.name],)
    g.eliminate_dead_code()
    shape_canon = _canonicalize_shape_carriers(program, graph_module, nodes[selected.name])
    guard_prune = _prune_loss_only_guards(program, graph_module, nodes[selected.name])
    for node in list(g.nodes):
        if node.op == "placeholder" and not node.users: g.erase_node(node)
    g.lint()
    graph_module.recompile()
    live = {n.name for n in g.nodes if n.op == "placeholder"}
    bindings, state, uidx = [], {}, 0
    for spec in program.graph_signature.input_specs:
        name, kind = spec.arg.name, spec.kind.name
        sb = InputBinding(name, kind, spec.target, uidx if kind == "USER_INPUT" else None)
        uidx += kind == "USER_INPUT"
        if name not in live: continue
        if kind in ("PARAMETER", "BUFFER"):
            state[name] = (program.state_dict if spec.target in program.state_dict else program.constants)[spec.target]
        elif kind == "CONSTANT_TENSOR": state[name] = program.constants[spec.target]
        elif kind != "USER_INPUT": raise ValueError(f"Unsupported lifted input role: {kind}")
        bindings.append(sb)
    flat, tree_spec = tree_flatten((tuple(args), kwargs))
    captured = CapturedForward(
        program, graph_module, tuple(bindings), state, source, tree_spec, _input_alias_signature(flat),
        {"kind": "internal_view_to_reshape", "nodes": layout_nodes,
         "contract": "Tensor values; internal storage aliases and strides are not preserved."},
        guard_prune, shape_canon, _input_contracts(program, flat), guard_module)
    captured.bind_inputs(tuple(args), kwargs)
    return captured

_CUDA, _CUDNN = torch.backends.cuda, torch.backends.cudnn
_CUDA_MATMUL = _CUDA.matmul
_HAS_MATMUL_FP32, _HAS_FP16_RED, _HAS_BF16_RED, _HAS_FP16_ACC = (
    hasattr(_CUDA_MATMUL, k) for k in ('fp32_precision', 'allow_fp16_reduced_precision_reduction',
                                       'allow_bf16_reduced_precision_reduction', 'allow_fp16_accumulation'))
_HAS_CUDNN_FP32, _HAS_BENCH_LIMIT = hasattr(_CUDNN, 'fp32_precision'), hasattr(_CUDNN, 'benchmark_limit')
_HAS_CUDNN_CONV = hasattr(_CUDNN, 'conv') and hasattr(_CUDNN.conv, 'fp32_precision')
_HAS_CUDNN_RNN = hasattr(_CUDNN, 'rnn') and hasattr(_CUDNN.rnn, 'fp32_precision')
_SDP_FNS = tuple((n, getattr(_CUDA, n)) for n in (
    'flash_sdp_enabled', 'mem_efficient_sdp_enabled', 'math_sdp_enabled',
    'cudnn_sdp_enabled', 'fp16_bf16_reduction_math_sdp_allowed') if hasattr(_CUDA, n))
_ENV_KEYS = ('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'NVIDIA_TF32_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG')

def tensor_defaults(): return {'dtype': str(torch.get_default_dtype()), 'device': str(torch.get_default_device())}

def numerical_policy_stamp():
    mm_p, cd_p, env = (_CUDA_MATMUL.fp32_precision if _HAS_MATMUL_FP32 else None), (_CUDNN.fp32_precision if _HAS_CUDNN_FP32 else None), os.environ
    cpu_st = tuple(sorted(cpu_precision_state().items()))
    return (
        torch.get_default_dtype(), torch.get_default_device(), cpu_st,
        torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'),
        mm_p, None if mm_p is not None else _CUDA_MATMUL.allow_tf32,
        _CUDA_MATMUL.allow_fp16_reduced_precision_reduction if _HAS_FP16_RED else None,
        _CUDA_MATMUL.allow_bf16_reduced_precision_reduction if _HAS_BF16_RED else None,
        _CUDA_MATMUL.allow_fp16_accumulation if _HAS_FP16_ACC else None,
        _CUDA.preferred_blas_library(), _CUDA.preferred_linalg_library(),
        tuple(fn() for _, fn in _SDP_FNS),
        _CUDNN.enabled, cd_p, None if cd_p is not None else _CUDNN.allow_tf32,
        _CUDNN.conv.fp32_precision if _HAS_CUDNN_CONV else None,
        _CUDNN.rnn.fp32_precision if _HAS_CUDNN_RNN else None,
        _CUDNN.deterministic, _CUDNN.benchmark,
        _CUDNN.benchmark_limit if _HAS_BENCH_LIMIT else None,
        torch.is_autocast_cache_enabled(), torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(), torch.get_num_threads(), torch.get_num_interop_threads(),
        env.get(_ENV_KEYS[0]), env.get(_ENV_KEYS[1]), env.get(_ENV_KEYS[2]))

def numerical_policy():
    s = numerical_policy_stamp()
    return {
        'tensor_defaults': {'dtype': str(s[0]), 'device': str(s[1])}, 'cpu': dict(s[2]),
        'cuda': {
            'autocast_enabled': s[3], 'autocast_dtype': str(s[4]), 'matmul_precision': s[5], 'legacy_tf32': s[6],
            'fp16_reduced': s[7], 'bf16_reduced': s[8], 'fp16_accumulation': s[9],
            'blas_library': str(s[10]), 'linalg_library': str(s[11]),
            'sdp': {name: val for (name, _), val in zip(_SDP_FNS, s[12])}},
        'cudnn': {
            'enabled': s[13], 'precision': s[14], 'legacy_tf32': s[15],
            'conv_precision': s[16], 'rnn_precision': s[17],
            'deterministic': s[18], 'benchmark': s[19], 'benchmark_limit': s[20]},
        'autocast_cache_enabled': s[21], 'deterministic': s[22], 'deterministic_warn_only': s[23],
        'threads': s[24], 'interop_threads': s[25], 'environment': dict(zip(_ENV_KEYS, s[26:]))}

_MODULE_INTERNALS = set(vars(torch.nn.Module()))
_LOADER_BOOKKEEPING = frozenset({'_weight_conversions'})
_STATE_FREE_NAMESPACES = frozenset('torch numpy math operator builtins itertools functools collections typing'.split())
_GLOBAL_READ_OPS = frozenset({'LOAD_GLOBAL', 'LOAD_NAME', 'LOAD_FROM_DICT_OR_GLOBALS'})

def _trusted_namespace(name, external_libraries=()):
    root = (name or '').split('.')[0]
    if root in _STATE_FREE_NAMESPACES:
        return True
    if root in ('transformers_modules', 'kernels') and 'transformers' in external_libraries:
        return True
    return any(name == r or (name or '').startswith(r + '.') for r in external_libraries)

def _walk_code(code, extract, recur):
    names = set(extract(code))
    for v in code.co_consts:
        if isinstance(v, types.CodeType): names.update(recur(v))
    return frozenset(names)

@functools.lru_cache(maxsize=2048)
def _global_names(code): return _walk_code(code, lambda c: c.co_names, _global_names)
@functools.lru_cache(maxsize=2048)
def _global_reads(code):
    return _walk_code(code, lambda c: (i.argval for i in dis.get_instructions(c) if i.opname in _GLOBAL_READ_OPS), _global_reads)

class TensorIdentity:
    def __init__(self, value):
        try: ver = value._version
        except RuntimeError as err:
            raise ValueError('Source and retained state tensors need version tracking; construct model sources outside torch.inference_mode') from err
        self.storage = value.untyped_storage() if value.layout == torch.strided else None
        self.metadata = (id(value), ver, value.dtype, value.device, value.layout, tuple(value.shape), value.requires_grad,
                         (tuple(value.stride()), value.storage_offset()) if self.storage is not None else None)
    def __eq__(self, other):
        return isinstance(other, TensorIdentity) and self.storage is other.storage and self.metadata == other.metadata

def _field(config, name):
    read = getattr(type(config), '_getattr_without_heterogeneous_validation', None)
    return read(config, name) if callable(read) else getattr(config, name)

_TYPING_TYPES = tuple(
    cls for cls in (
        types.GenericAlias,
        types.UnionType,
        getattr(typing, '_SpecialForm', None),
        getattr(typing, '_BaseGenericAlias', None),
        getattr(typing, 'ForwardRef', None),
        typing.TypeVar,
        typing.ParamSpec,
        typing.TypeVarTuple,
    ) if isinstance(cls, type)
)


def _bind_module_value(val, visited, bind_fn, external_libraries=()):
    if id(val) in visited:
        return ('module_ref', id(val))
    inner = visited | {id(val)}
    extra = tuple((k, bind_fn(v, inner)) for k, v in sorted(vars(val).items()) if k not in _MODULE_INTERNALS)
    params = tuple((k, bind_fn(v, inner)) for k, v in sorted(val._parameters.items()) if v is not None)
    bufs = tuple((k, bind_fn(v, inner)) for k, v in sorted(val._buffers.items()) if v is not None)
    subs = tuple((k, bind_fn(v, inner)) for k, v in sorted(val._modules.items()) if v is not None)
    fwd = getattr(val.forward, '__func__', val.forward)
    fwd_mod = getattr(fwd, '__module__', '') or ''
    fwd_bind = (('function', id(fwd), id(getattr(fwd, '__code__', None)))
                if _trusted_namespace(fwd_mod, external_libraries) else bind_fn(fwd, inner))
    return ('module', type(val).__name__, id(val), fwd_bind, extra, params, bufs, subs)


def binding(value, seen=frozenset(), external_libraries=()):
    def _bind(val, visited):
        t = type(val)
        attrs = lambda o, vis: tuple((k, _bind(v, vis | {id(o)})) for k, v in sorted(vars(o).items()))
        if isinstance(val, torch.Tensor):
            _vreq(t in (torch.Tensor, torch.nn.Parameter), 'Tensor subclasses need an independent source-effect contract')
            return ('tensor', TensorIdentity(val))
        if isinstance(val, torch.SymInt): return ('symbol', str(val.node.expr))
        if t in (int, float, bool, str, type(None)): return (t.__name__, repr(val))
        if isinstance(val, (torch.dtype, torch.device)): return (t.__name__, str(val))
        if isinstance(val, _TYPING_TYPES): return ('typing', repr(val))
        if isinstance(val, torch.nn.Module): return _bind_module_value(val, visited, _bind, external_libraries)
        if t in (tuple, list): return (t.__name__, tuple(_bind(x, visited) for x in val))
        if isinstance(val, dict):
            return ('dict' if t is dict else f'dict:{t.__name__}', tuple((_bind(k, visited), _bind(v, visited)) for k, v in val.items()))
        if t in (set, frozenset): return (t.__name__, tuple(sorted((_bind(x, visited) for x in val), key=repr)))
        if t is types.SimpleNamespace and id(val) not in visited: return ('namespace', id(val), attrs(val, visited))
        if isinstance(val, types.MethodType): return ('method', _bind(val.__func__, visited), _bind(val.__self__, visited))
        if isinstance(val, types.FunctionType):
            fn, orig = getattr(val, '__func__', val), inspect.unwrap(getattr(val, '__func__', val))
            if id(orig) in visited or _trusted_namespace(orig.__module__, external_libraries):
                return ('function', id(fn), id(orig), id(orig.__code__))
            inner = visited | {id(orig)}
            ns = tuple((k, _bind(orig.__globals__[k], inner)) for k in sorted(_global_reads(orig.__code__)) if k in orig.__globals__)
            cl = tuple((k, _bind(c.cell_contents, inner)) for k, c in zip(orig.__code__.co_freevars, orig.__closure__ or ()))
            return ('function', id(fn), id(orig), id(orig.__code__), ns, cl, _bind(orig.__defaults__, inner), _bind(orig.__kwdefaults__, inner))
        if isinstance(val, (types.ModuleType, types.BuiltinFunctionType, type)):
            name = val.__name__ if isinstance(val, types.ModuleType) else val.__module__
            _vreq(_trusted_namespace(name, external_libraries), f'User module or class namespace {name} needs an explicit dependency contract')
            return (t.__name__, id(val))
        if isinstance(val, enum.Enum): return ('enum', t.__name__, id(val), val.name, str(val.value))
        if isinstance(val, functools.partial): return ('partial', _bind(val.func, visited), _bind(val.args, visited), _bind(val.keywords, visited))
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            ls = vars(val).get('_heterogeneity_spec') if hasattr(val, '__dict__') else None
            return (t.__name__, id(val), tuple((f.name, _bind(_field(val, f.name), visited)) for f in dataclasses.fields(val)),
                    ('_heterogeneity_spec', _bind(ls, visited)))
        intercepted = any('__slots__' in k.__dict__ or '__getattr__' in k.__dict__ or '__getattribute__' in k.__dict__
                          for k in t.__mro__ if k is not object)
        if id(val) not in visited and hasattr(val, '__dict__') and not intercepted: return ('object', t.__name__, id(val), attrs(val, visited))
        raise ValueError(f'No source binding contract for {t.__name__}')
    return _bind(value, seen)

def attributes(module, observing=False, external_libraries=(), skip=frozenset()):
    return {name: ('tensor', id(v), v._version) if observing and isinstance(v, torch.Tensor)
            else ('forward', binding(v.__func__, external_libraries=external_libraries))
            if name == 'forward' and isinstance(v, types.MethodType) and v.__self__ is module
            else binding(v, external_libraries=external_libraries)
            for name, v in vars(module).items() if name not in _MODULE_INTERNALS and name not in skip}

class MemoizedState:
    def __init__(self, model, effects, external_libraries=()):
        self.external_libraries, self.model, self.modules = tuple(external_libraries), model, dict(model.named_modules())
        self.schema = tuple((e['path'], e['key'], tuple(e['fields'])) for e in effects)
        self.excluded = {path: {key, *fields} for path, key, fields in self.schema}
        self.source_contract, self.cache_contract = self.source_bindings(), self.cache_bindings()

    def forward_bindings(self, module, missing, fn_cache=None):
        pending, methods, names = [getattr(module.forward, '__func__', module.forward)], {}, set()
        while pending:
            fn = pending.pop()
            if (fid := id(fn)) in methods: continue
            methods[fid] = (fn_cache[fid] if fn_cache is not None and fid in fn_cache
                            else binding(fn, external_libraries=self.external_libraries))
            if fn_cache is not None: fn_cache[fid] = methods[fid]
            if not isinstance(fn, types.FunctionType): continue
            gnames = _global_names(fn.__code__)
            names.update(gnames)
            if _trusted_namespace(fn.__module__, self.external_libraries): continue
            for name in gnames:
                member = inspect.getattr_static(module, name, missing)
                _vreq(not isinstance(member, classmethod), 'Class-method dependencies need an explicit source-state contract')
                if isinstance(member, staticmethod): member = member.__func__
                if isinstance(member, types.FunctionType): pending.append(member)
                elif name not in vars(module) and member is not missing:
                    methods[(fid, name)] = binding(member, external_libraries=self.external_libraries)
        return methods, names

    def source_bindings(self):
        modules, reg = dict(self.model.named_modules()), torch.nn.modules.module
        _vreq(not (reg._global_forward_hooks or reg._global_forward_pre_hooks), 'Global Forward hooks are outside the captured source contract')
        _vreq(not any(m._forward_hooks or m._forward_pre_hooks for m in modules.values()), 'Forward hooks changed after capture')
        missing, fn_cache, globals_used, reachable = object(), {}, {}, {}
        for path, m in modules.items():
            globals_used[path], reachable[path] = self.forward_bindings(m, missing, fn_cache)
        fields = {path: (id(m), id(type(m).forward), m.training,
                         {k: v for k, v in attributes(m, external_libraries=self.external_libraries,
                                                      skip=_LOADER_BOOKKEEPING - reachable[path]).items()
                          if k not in self.excluded.get(path, set())}) for path, m in modules.items()}
        tensors = {k: binding(v, external_libraries=self.external_libraries)
                   for src in (self.model.named_parameters(), self.model.named_buffers()) for k, v in src}
        return tuple(fields.items()), tensors, globals_used

    def cache_bindings(self):
        return {(path, f): binding(getattr(self.modules[path], f)) for path, key, flds in self.schema for f in (key, *flds)}
    def check(self):
        _vreq(self.source_bindings() == self.source_contract, 'Captured source configuration, parameter, buffer, or module binding changed')
        _vreq(self.cache_bindings() == self.cache_contract, 'Memoized source state changed outside this captured program')

def partition_arguments(group):
    from infergen.compiler.analysis.ops import partition_arguments as _partition_arguments
    return _partition_arguments(group, RegionError)


def projection_arguments(group):
    from infergen.compiler.analysis.ops import projection_arguments as _projection_arguments
    return _projection_arguments(group, RegionError)


@_safe_op_cache()
def _is_pure_source_op(target):
    schema = getattr(target, '_schema', None)
    return ((schema is None or not any(a.alias_info and a.alias_info.is_write for a in schema.arguments))
            and not any('nondeterministic' in str(t) for t in getattr(target, 'tags', ())))

_SYM_SELF = object()

def _compile_dim_expr(expr, symbol):
    if expr == symbol: return _SYM_SELF
    if not (free := expr.free_symbols): return int(expr)
    if free - {symbol}: return None
    if (lin := _linear_coeff(expr, symbol)) is not None: return lin
    fn = sympy.lambdify(symbol, expr, 'math')
    return lambda length, _fn=fn: int(_fn(length))

def _compile_shape_spec(dimensions, symbol):
    out, has_dyn = [], False
    for d in dimensions:
        if isinstance(d, torch.SymInt):
            if (c := _compile_dim_expr(d.node.expr, symbol)) is None: return ('meta', None)
            has_dyn |= type(c) is not int
            out.append(c)
        else: out.append(int(d))
    return ('dyn' if has_dyn else 'const', tuple(out))

def crop(value, box): return value[tuple(slice(a, b) for a, b in box)] if box else value
def source_identity(value):
    base = (value.dtype, value.device, value.layout, tuple(value.shape))
    return (value.untyped_storage(), *base, tuple(value.stride()), value.storage_offset()) if value.layout == torch.strided else (None, *base)
def source_matches(value, identity):
    cur = source_identity(value)
    return cur[0] is identity[0] and cur[1:] == identity[1:]
def _valid_tiling(sizes, total, width):
    return bool(sizes) and sizes[:-1] == [width] * (len(sizes) - 1) and sum(sizes) == total and 0 < sizes[-1] <= width

