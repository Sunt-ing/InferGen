"""T=1 equivalence proving and synthesize_stream entry point."""
from contextlib import nullcontext

import torch
from torch._dynamo.exc import UserError
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._python_dispatch import _disable_current_modes

from infergen.compiler.capture.contract import (
    _is_pure_aten_target, _noop_nested_no_grad, export_forward, export_rejection,
)
from infergen.compiler.decomp import normalize_exported
from infergen.compiler.capture.feature_bridge import _guards, last_selection, terminal_tail
from infergen.compiler.history import synthesize_history
from infergen.compiler.capture.loops import row_rule as recurrence_rule
from infergen.compiler.capture.normalize import disabled_autocast_regions, integral_arange
from infergen.compiler.region import _FeatureAnalysis, tensor_defaults
from infergen.compiler.history.state_regions import synthesize_solve
from infergen.compiler.analysis.stream_rules import (
    local_rule, step_scalar_rule, stream_axis, stream_layout,
)
from infergen.state import CanvasProgram

from infergen.compiler.program.context import (
    Unsupported,
    ExportRejected,
    FLOAT_DTYPES,
    _FLOAT_NAMES,
    materialize_weights,
    validate_defined_graph,
    row_tensor,
    scan_rule,
    position_rule,
    conv_row_rule,
    step_constant_rule,
    prefix_count_rule,
    source_row_rule,
    temporal_reduction,
    summary_graph,
)
from infergen.compiler.program.runner import _STRIDED, _LazyValues
from infergen.compiler.program.program_core import Program
from infergen.compiler.program.prelude import (
    capture_stream,
    prelude_rows,
    revisable_prelude,
    _diagnose_unscheduled,
    _T1_IDENTITY_OPS,
    _T1_SDPA_OPS,
    _ASSERT_META_OP,
    _PRIM_DEVICE_OP,
    _DROPOUT_OP,
    _SLICE_OP,
    _T1_PURE_FAST,
    _T1_INPLACE_CANON,
    _op_returns_alias,
)

_PLAIN_ENC_TYPES = (bool, type(None), str, torch.dtype, torch.device)
_FAKE_DISPATCH = FakeTensorMode.__torch_dispatch__

def _t1_const_key(tensor):
    if isinstance(tensor, FakeTensor):
        tensor = tensor.constant
        if tensor is None:
            return None
    if tensor.numel() <= 64:
        with _disable_current_modes():
            raw = b'' if tensor.numel() == 0 else tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            return ('K', tensor.dtype, tuple(tensor.shape), tensor.device, raw)
    return None

class _RecordingFakeMode(FakeTensorMode):
    def __init__(self, intern):
        super().__init__(allow_non_fake_inputs=True)
        self.intern, self.ids, self.keepalive = intern, {}, []
        self._stor_count = {}
        self.failed, self.recording, self._depth = None, False, 0

    def reset_trace(self, init_ids, init_tensors=()):
        self.ids, self.keepalive, self.failed = dict(init_ids), [], None
        self._stor_count = {}
        for t in init_tensors:
            if isinstance(t, torch.Tensor) and t.layout == _STRIDED:
                self._stor_count[t.untyped_storage()._cdata] = -1
        self.recording, self._depth = True, 0

    def _track_fresh(self, t, returns_alias):
        if t.layout == _STRIDED:
            sc = self._stor_count
            cd = t.untyped_storage()._cdata
            if returns_alias:
                sc[cd] = -1
            elif cd not in sc:
                sc[cd] = 1
            else:
                sc[cd] = -1

    def _id(self, key):
        intern = self.intern
        val = intern.get(key)
        if val is None:
            val = len(intern)
            intern[key] = val
        return val

    def _enc(self, value):
        t = type(value)
        if t is int:
            return ('i', value)
        if t is float:
            return ('f', value)
        if t in _PLAIN_ENC_TYPES:
            return value
        if isinstance(value, torch.Tensor):
            tid = self.ids.get(id(value))
            if tid is not None:
                return ('T', tid)
            ck = _t1_const_key(value)
            if ck is not None:
                return ('T', self._id(ck))
            self.failed = 'unknown tensor'
            return ('U', id(value))
        if t is tuple or t is list:
            return tuple(self._enc(item) for item in value)
        if t is dict:
            return tuple((k, self._enc(v)) for k, v in sorted(value.items()))
        return value

    def _validate_dispatch_op(self, func, args, kwargs):
        if func in _T1_PURE_FAST or _is_pure_aten_target(func):
            return func, False
        kw = kwargs or {}
        if (canon := _T1_INPLACE_CANON.get(func)) is not None:
            if (args and isinstance(args[0], torch.Tensor) and args[0].layout == _STRIDED
                    and self._stor_count.get(args[0].untyped_storage()._cdata, -1) == 1):
                return canon, True
            self.failed = f'impure {func}'
            return func, False
        if func is _DROPOUT_OP:
            p = args[1] if len(args) > 1 else kw.get('p', 0.5)
            train = args[2] if len(args) > 2 else kw.get('train', True)
            if not ((type(p) in (int, float) and p == 0) or train is False):
                self.failed = f'impure {func}'
            return func, False
        if func in _T1_SDPA_OPS:
            p = args[4] if len(args) > 4 else kw.get('dropout_p', 0.0)
            if not (type(p) in (int, float) and p == 0.0):
                self.failed = f'impure {func}'
            return func, False
        self.failed = f'impure {func}'
        return func, False

    def _try_identity_passthrough(self, func, args, kwargs, out):
        if not (isinstance(out, torch.Tensor) and args and isinstance(args[0], torch.Tensor)):
            return False
        inp = args[0]
        if inp.shape != out.shape or inp.dtype != out.dtype or inp.device != out.device:
            return False
        is_id = func in _T1_IDENTITY_OPS or func is _DROPOUT_OP
        if not is_id and func is _SLICE_OP:
            n_args = len(args)
            st = args[2] if n_args > 2 else (kwargs.get('start', 0) if kwargs else 0)
            step = args[4] if n_args > 4 else (kwargs.get('step', 1) if kwargs else 1)
            is_id = (st in (None, 0)) and (step in (None, 1))
        if not is_id:
            return False
        tid = self.ids.get(id(inp))
        if tid is None and (ck := _t1_const_key(inp)) is not None:
            tid = self._id(ck)
        if tid is None:
            return False
        self.ids[id(out)] = tid
        self.keepalive.append(out)
        return True

    def _encode_dispatch_args(self, func, args):
        ids = self.ids
        n_args = len(args)
        if func is _SLICE_OP:
            a = list(args)
            while len(a) < 5:
                a.append(None)
            if a[2] is None:
                a[2] = 0
            if a[3] is None:
                a[3] = 9223372036854775807
            if a[4] is None:
                a[4] = 1
            return self._enc(tuple(a))
        if n_args == 1:
            a0 = args[0]
            if isinstance(a0, torch.Tensor) and (t0 := ids.get(id(a0))) is not None:
                return (('T', t0),)
            return (self._enc(a0),)
        if n_args == 2:
            a0, a1 = args[0], args[1]
            e0 = ('T', t0) if isinstance(a0, torch.Tensor) and (t0 := ids.get(id(a0))) is not None else (
                ('i', a0) if type(a0) is int else (('f', a0) if type(a0) is float else self._enc(a0)))
            e1 = ('T', t1) if isinstance(a1, torch.Tensor) and (t1 := ids.get(id(a1))) is not None else (
                ('i', a1) if type(a1) is int else (('f', a1) if type(a1) is float else self._enc(a1)))
            return (e0, e1)
        return self._enc(args)

    def _record_dispatch_output(self, func, key_func, ca, ck, out):
        ids = self.ids
        intern = self.intern
        if isinstance(out, torch.Tensor):
            key = (key_func, ca, ck, tuple(out.shape), out.dtype, out.device)
            oid = intern.get(key)
            if oid is None:
                oid = len(intern)
                intern[key] = oid
            ids[id(out)] = oid
            self.keepalive.append(out)
        elif isinstance(out, (tuple, list)):
            base = self._id((key_func, ca, ck))
            ret_alias = _op_returns_alias(func)
            for i, item in enumerate(out):
                if isinstance(item, torch.Tensor):
                    self._track_fresh(item, ret_alias)
                    ids[id(item)] = self._id(('getitem', base, i, tuple(item.shape), item.dtype, item.device))
                    self.keepalive.append(item)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.recording or self._depth > 0:
            return _FAKE_DISPATCH(self, func, types, args, kwargs)
        if func is _ASSERT_META_OP or func is _PRIM_DEVICE_OP:
            self._depth += 1
            try:
                return _FAKE_DISPATCH(self, func, types, args, kwargs)
            finally:
                self._depth -= 1
        key_func, is_local_inplace = self._validate_dispatch_op(func, args, kwargs)
        self._depth += 1
        try:
            out = _FAKE_DISPATCH(self, func, types, args, kwargs)
        finally:
            self._depth -= 1
        if self.failed is not None:
            return out
        if isinstance(out, torch.Tensor) and not is_local_inplace:
            self._track_fresh(out, _op_returns_alias(func))
        if not is_local_inplace and self._try_identity_passthrough(func, args, kwargs, out):
            return out
        ca = self._encode_dispatch_args(func, args)
        ck = self._enc(kwargs) if kwargs else ()
        self._record_dispatch_output(func, key_func, ca, ck, out)
        return out

def _prove_t1_equivalence(module, dynamic, x1):
    """Prove via FakeTensor hash-consed ATen DAG equality that module(x1) == dynamic(x1)."""
    try:
        if (dynamic.graph_module.meta.get('recurrences')
                or len(dynamic.graph_signature.output_specs) != 1
                or dynamic.graph_signature.output_specs[0].kind.name != 'USER_OUTPUT'
                or sum(1 for s in dynamic.graph_signature.input_specs if s.kind.name == 'USER_INPUT') != 1
                or any(n.op == 'get_attr' for n in dynamic.graph.nodes)):
            return False
        d_out = next(n for n in dynamic.graph.nodes if n.op == 'output').args[0][0].meta.get('val')
        if (not isinstance(d_out, torch.Tensor) or d_out.ndim < 1
                or (not isinstance(d_out.shape[0], torch.SymInt) and int(d_out.shape[0]) != 1)):
            return False
        exp_shape = (1, *(int(s) for s in d_out.shape[1:]))
        intern = {}

        def _get_id(key):
            val = intern.get(key)
            if val is None:
                val = len(intern)
                intern[key] = val
            return val

        init1, init1_t = {}, []
        for _, p in (*module.named_parameters(), *module.named_buffers()):
            init1[id(p)] = _get_id(('P', id(p)))
            init1_t.append(p)
        for _, c in dynamic.constants.items():
            ck = _t1_const_key(c)
            init1.setdefault(id(c), _get_id(ck if ck is not None else ('C', id(c))))
            init1_t.append(c)
        with torch.no_grad(), integral_arange(), disabled_autocast_regions(), _noop_nested_no_grad():
            mode = _RecordingFakeMode(intern)
            with mode:
                in_id = _get_id(('IN', 0))
                fx1 = mode.from_tensor(x1, static_shapes=True)
                init1[id(fx1)] = in_id
                init1_t.append(fx1)
                mode.reset_trace(init1, init1_t)
                out1 = module(fx1)
                mode.recording = False
                if mode.failed is not None or not isinstance(out1, torch.Tensor):
                    return False
                id1 = mode.ids.get(id(out1))
                m1 = (tuple(out1.shape), out1.dtype, out1.device)
                if id1 is None or m1 != (exp_shape, d_out.dtype, d_out.device):
                    return False
                fx2 = mode.from_tensor(x1, static_shapes=True)
                init2, gm_args = {id(fx2): in_id}, []
                for spec in dynamic.graph_signature.input_specs:
                    kind = spec.kind.name
                    if kind == 'USER_INPUT':
                        gm_args.append(fx2)
                    elif kind in ('PARAMETER', 'BUFFER'):
                        t = (dynamic.state_dict if (spec.persistent if kind == 'BUFFER' else True) else dynamic.constants)[spec.target]
                        ft = mode.from_tensor(t, static_shapes=True)
                        init2[id(ft)] = _get_id(('P', id(t)))
                        gm_args.append(ft)
                    elif kind == 'CONSTANT_TENSOR':
                        t = dynamic.constants[spec.target]
                        ft = mode.from_tensor(t, static_shapes=True)
                        ck = _t1_const_key(t)
                        init2[id(ft)] = _get_id(ck if ck is not None else ('C', id(t)))
                        gm_args.append(ft)
                    else:
                        return False
                mode.reset_trace(init2, gm_args)
                out2 = dynamic.graph_module(*gm_args)
                mode.recording = False
                if isinstance(out2, tuple) and len(out2) == 1:
                    out2 = out2[0]
                if mode.failed is not None or not isinstance(out2, torch.Tensor):
                    return False
                id2 = mode.ids.get(id(out2))
                m2 = (tuple(out2.shape), out2.dtype, out2.device)
        return id2 == id1 and m2 == m1
    except Exception:
        return False

def _export_singleton(module, x1):
    try:
        return export_forward(module, (x1,), strict=None)
    except Unsupported:
        raise
    except (UserError, *ExportRejected) as exc:
        raise Unsupported(f'Export rejected this singleton source graph: {export_rejection(exc)}') from exc

def _validate_stream_example(example, native):
    valid_shape = (
        (native and example.ndim >= 1 and example.dtype in FLOAT_DTYPES and all(s >= 1 for s in example.shape[1:]))
        or (not native and ((example.dtype == torch.int64 and example.ndim == 1)
                            or (example.dtype in FLOAT_DTYPES and example.ndim == 2 and example.shape[1] >= 1)))
    ) if isinstance(example, torch.Tensor) else False
    if (not valid_shape or example.device.type not in ('cpu', 'cuda') or example.shape[0] < 3
            or example.requires_grad or not example.is_contiguous() or example.storage_offset() != 0):
        raise Unsupported(
            f'Expected contiguous CPU or CUDA int64 or {_FLOAT_NAMES} Tensor with leading T >= 3 and nonempty static dimensions'
            if native else f'Expected contiguous CPU or CUDA {_FLOAT_NAMES} (T,D) or int64 (T,) example with T >= 3')


def _export_real_singleton(module, x, x1):
    real = _export_singleton(module, x1)
    _guards(real, module, x, singleton=True)
    materialize_weights(real)
    real = normalize_exported(real, example=x1)
    _guards(real, module, x, singleton=True)
    validate_defined_graph(real)
    return real


def _capture_and_normalize_stream(module, x, max_length, boundaries):
    x1 = x[:1].clone()
    with (boundaries.capture_boundaries(module) if boundaries is not None else nullcontext()) as intercepted:
        dynamic, max_length = capture_stream(module, x, max_length)
        domain_min = _guards(dynamic, module, x, max_length=max_length)
        has_boundaries = bool(boundaries is not None and intercepted)
        unified = (domain_min <= 2 and _prove_t1_equivalence(module, dynamic, x1))
        if unified:
            singleton, domain_min = dynamic, 1
        else:
            singleton = _export_singleton(module, x1)
    if not unified:
        _guards(singleton, module, x, singleton=True)
    original_singleton = _export_real_singleton(module, x, x1) if (has_boundaries and not unified) else singleton
    materialize_weights(dynamic)
    if not unified:
        materialize_weights(singleton)
    dynamic = normalize_exported(dynamic, example=x)
    singleton = dynamic if unified else normalize_exported(singleton, example=x[:1].clone())
    post_min = _guards(dynamic, module, x, max_length=max_length)
    if unified and post_min > 2:
        unified, domain_min = False, post_min
        with (boundaries.capture_boundaries(module) if boundaries is not None else nullcontext()):
            singleton = _export_singleton(module, x1)
        _guards(singleton, module, x, singleton=True)
        original_singleton = _export_real_singleton(module, x, x1) if has_boundaries else singleton
        materialize_weights(singleton)
        singleton = normalize_exported(singleton, example=x[:1].clone())
    else:
        domain_min = 1 if unified else max(domain_min, post_min)
    if not unified:
        _guards(singleton, module, x, singleton=True)
    validate_defined_graph(dynamic)
    if not unified:
        validate_defined_graph(singleton)
    return dynamic, singleton, original_singleton, max_length, domain_min, unified, has_boundaries


def _schedule_local_or_history_node(
    region, node, available, step_dependent, row_available, rows, float_row_available, values, term_budget, schedule,
):
    if (rule := local_rule(region, node, available)) is not None:
        schedule.append(('local', node, None, rule))
        if any(p in step_dependent for p in node.all_input_nodes):
            step_dependent.add(node)
        elif ((axis := stream_axis(region, node)) is not None and node.meta['val'].shape[axis] == region.symbol
              and all(p in rows or not isinstance(p.meta.get('val'), torch.Tensor)
                      or p in getattr(region, 'constant_values', ()) or region.source_bound(p)
                      or (stream_layout(region, p) is None and p not in available) for p in node.all_input_nodes)):
            rows.add(node)
        return True
    if (pos := position_rule(region, node)) is not None:
        schedule.append(('position', node, None, pos))
        rows.add(node)
        return True
    if (crow := conv_row_rule(region, node, rows)) is not None:
        schedule.append(('source_row', node, None, crow))
        return True
    if (srow := source_row_rule(region, node, rows, available)) is not None:
        schedule.append(('source_row', node, None, srow))
        return True
    if (scan := scan_rule(region, node, row_available)) is not None:
        schedule.append(('scan', node, None, scan))
        return True
    if str(node.target) == 'aten.linalg_solve_triangular.default':
        prog, det = synthesize_solve(region, node, row_available, values, term_budget)
        schedule.append(('solve', node, prog, det))
        return True
    if temporal_reduction(region, node):
        try:
            prog, frontier, masks, src, lim = summary_graph(region, node, float_row_available, values, term_budget)
        except Unsupported as exc:
            prog, det = synthesize_history(region, node, row_available, str(exc))
            schedule.append(('history', node, prog, det))
        else:
            schedule.append(('summary', node, prog, {
                'frontier': frontier, 'masks': masks, 'source': src, 'prefix_limit': lim,
                'frontier_axes': tuple(stream_axis(region, f) for f in frontier),
                'output_axis': stream_axis(region, node),
            }))
        return True
    return False


def _build_stream_schedule(region, x, input_node, boundaries, delta_modules, term_budget):
    values = _LazyValues(region, x, input_node)
    available = {input_node}
    terminal = set()
    terminal_dependent = set()
    schedule = []
    step_dependent = set()
    row_available = {input_node}
    rows = {input_node}
    float_row_available = (
        {input_node}
        if stream_axis(region, input_node) is not None and input_node.meta['val'].is_floating_point()
        else set()
    )
    for node in region.graph.nodes:
        if node.op != 'call_function':
            continue
        if any(p in terminal_dependent for p in node.all_input_nodes):
            terminal_dependent.add(node)
        if (sel := last_selection(region, node, available, values)) is not None:
            terminal.add(node)
            terminal_dependent.add(node)
            schedule.append(('terminal_selection', node, None, sel))
            continue
        if node in terminal_dependent:
            if (tail := terminal_tail(region, node, terminal)) is not None:
                terminal.add(node)
                schedule.append(('terminal_tail', node, None, tail))
            continue
        if (const := step_constant_rule(region, node)) is not None:
            schedule.append(('constant', node, None, const))
            region.constant_values = getattr(region, 'constant_values', set())
            region.constant_values.add(node)
        elif (scalar := step_scalar_rule(region, node, available)) is not None:
            schedule.append(('step_scalar', node, None, scalar))
            step_dependent.add(node)
        elif boundaries is not None and (delta := boundaries.plan_boundary(region, node, delta_modules)) is not None:
            if delta[1]['source'] not in row_available:
                raise Unsupported('gated delta input must be a certified current row')
            schedule.append(('gated_delta', node, delta[0], delta[1]))
        elif (rec := recurrence_rule(region, node, row_available, values, step_constant_rule=step_constant_rule)) is not None:
            schedule.append(('recurrence', node, rec[0], rec[1]))
        elif (prefix := prefix_count_rule(region, node, rows)) is not None:
            schedule.append(('prefix_count', node, None, prefix))
            step_dependent.add(node)
        elif not _schedule_local_or_history_node(
            region, node, available, step_dependent, row_available, rows, float_row_available, values, term_budget, schedule,
        ):
            continue
        available.add(node)
        if node not in step_dependent:
            row_available.add(node)
            if (ax := stream_axis(region, node)) is not None:
                if node.meta['val'].shape[ax] == region.symbol and schedule[-1][0] != 'local':
                    rows.add(node)
                if node.meta['val'].is_floating_point():
                    float_row_available.add(node)
    return schedule, available, terminal


def synthesize_stream(module, example, term_budget=64, *, max_length=None, native=False,
                      external_libraries=(), causal_masks=(), prefix_inputs=(), boundaries=None):
    source_defaults = tensor_defaults()
    _validate_stream_example(example, native)
    with torch.inference_mode(False), torch.no_grad():
        x = example.clone(memory_format=torch.contiguous_format)
        dynamic, singleton, original_singleton, max_length, domain_min, unified, has_boundaries = (
            _capture_and_normalize_stream(module, x, max_length, boundaries)
        )
        delta_modules = dict(module.named_modules())
        region = _FeatureAnalysis(module, dynamic, singleton, 2**31 - 1,
                                  external_libraries=external_libraries, static_output_rank=bool(native))
        region.causal_mask_premises = frozenset({'buffers'}) if causal_masks == 'buffers' else frozenset(causal_masks)
        region.prefix_values = frozenset(prefix_inputs or ())
        input_node = region.nodes[region.input_name]
        canvas_output = getattr(region, 'output_canvas', None)
        if canvas_output is None and (revision := revisable_prelude(region)) is not None:
            return CanvasProgram(module, x, None, max_length=max_length, revision=revision)
        if canvas_output is not None:
            return CanvasProgram(module, x, int(canvas_output), max_length=max_length)
        if region.input_axis != 0 or not (row_tensor(region, region.output) or region.terminal_output):
            raise Unsupported('Only one leading time axis and row tensor output are supported')
        if not unified:
            s_out = next(n for n in singleton.graph.nodes if n.op == 'output').args[0][0]
            if (s_out.meta['val'].dtype != region.output.meta['val'].dtype
                    or tuple(s_out.meta['val'].shape) != (1, *region.output.meta['val'].shape[1:])):
                raise Unsupported('Singleton and dynamic output metadata differ')
        else:
            original_singleton = dynamic
        schedule, available, terminal = _build_stream_schedule(
            region, x, input_node, boundaries, delta_modules, term_budget,
        )
        if region.output not in (terminal if region.terminal_output else available):
            _diagnose_unscheduled(region, schedule, available, terminal)
        if tensor_defaults() != source_defaults:
            raise ValueError('Default tensor dtype/device changed during capture; synthesize the Forward again')
        if has_boundaries and unified:
            if any(k in ('summary', 'solve', 'recurrence') for k, *_ in schedule):
                original_singleton = _export_real_singleton(module, x, x[:1].clone())
            else:
                original_singleton = None
        prog = Program(region, schedule, region.output, original_singleton, max_length,
                       domain_min=domain_min, source_defaults=source_defaults,
                       canvas_rows=None, prelude=prelude_rows(region) or 0, unified=unified,
                       _warmup_x=example)
        prog._synth_args = dict(
            example=x, term_budget=term_budget, max_length=max_length, native=native,
            external_libraries=external_libraries, causal_masks=causal_masks,
            prefix_inputs=prefix_inputs, boundaries=boundaries,
        )
        return prog

_synthesize_stream = synthesize_stream
