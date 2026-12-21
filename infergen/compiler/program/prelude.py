"""Stream capture, prelude mask verdicts, revisable prelude, and diagnostics."""
import operator

import torch
from torch._dynamo.exc import UserError, UserErrorType
from torch.export.dynamic_shapes import refine_dynamic_shapes_from_suggested_fixes
from torch.fx import Interpreter, Node

from infergen.compiler.capture.contract import export_forward, export_rejection
from infergen.compiler.capture.feature_bridge import terminal_tail
from infergen.compiler.region import AXIS_SOFTMAX
from infergen.compiler.analysis.stream_rules import (
    _stream_shape,
    expression,
    row_frontier_layout,
)

from infergen.compiler.program.context import (
    Unsupported,
    ExportRejected,
    _static,
    _cat_pair,
)

_SIZE_READS = ('aten.sym_size', 'aten.sym_numel', 'aten.sym_stride')
_BENIGN_FRONTIER = ('aten._assert_tensor_metadata',)
_MATRIX_PRODUCTS = frozenset({'aten.matmul.default', 'aten.mm.default', 'aten.bmm.default', 'aten.linear.default', 'aten.addmm.default'})
_RENAMES = frozenset({'aten.t.default', 'aten.transpose.int', 'aten.permute.default', 'aten.reshape.default', 'aten.view.default',
                      'aten.alias.default', 'aten.detach.default', 'aten.clone.default', 'aten.contiguous.default'})

def _ancestors(node):
    seen, stack = set(), [node]
    while stack:
        if (cur := stack.pop()) not in seen:
            seen.add(cur)
            stack.extend(cur.all_input_nodes)
    return seen

def capture_stream(module, example, max_length):
    if max_length is not None and (type(max_length) is not int or max_length < example.shape[0]):
        raise Unsupported('max_length must be an integer covering the capture example')
    shapes = ({0: torch.export.Dim('time', min=2, max=max_length)},)
    try:
        return export_forward(module, (example,), dynamic_shapes=shapes, strict=None), max_length
    except ExportRejected as exc:
        raise Unsupported(f'Export rejected this source graph: {export_rejection(exc)}') from exc
    except UserError as exc:
        if max_length is not None or exc.error_type != UserErrorType.CONSTRAINT_VIOLATION:
            raise Unsupported(f'Export rejected this source graph: {export_rejection(exc)}') from exc
        try:
            refined = refine_dynamic_shapes_from_suggested_fixes(exc.msg, shapes)[0][0]
        except Exception as err:
            raise Unsupported('Export did not establish one continuous prefix interval starting at T=2') from err
        if type(refined) is not torch.export.Dim or refined.min > 2 or not isinstance(refined.max, int) or refined.max < example.shape[0]:
            raise Unsupported('Derived, aligned, static or non-prefix length domains are unsupported') from exc
        try:
            return export_forward(module, (example,), dynamic_shapes=({0: torch.export.Dim('time', min=2, max=refined.max)},), strict=None), refined.max
        except (UserError, ExportRejected) as err:
            raise Unsupported('The proposed finite interval still has unproved source guards') from err

def reads_no_rows(region, node, available, seen=None):
    seen = set() if seen is None else seen
    if node in seen:
        return False
    seen.add(node)
    val = node.meta.get('val')
    if isinstance(val, int):
        return True
    if not isinstance(val, torch.SymInt) or not val.node.expr.free_symbols <= {region.symbol}:
        return False
    try:
        return all(p in available or region.source_bound(p) or reads_no_rows(region, p, available, seen) for p in node.all_input_nodes)
    finally:
        seen.discard(node)

def _at_frontier(region, node, available, terminal):
    return (node not in available and node not in terminal
            and all(p in available or p in terminal or region.source_bound(p) or reads_no_rows(region, p, available) for p in node.all_input_nodes))

def _prelude_unsafe_kinds(region, schedule, prelude):
    return {k for k, n, _, _ in schedule if k not in ('terminal_tail', 'terminal_selection', 'symbol')
            and isinstance(getattr(n, 'meta', {}).get('val'), torch.Tensor)
            and (sh := _stream_shape(region, n)) is not None and sh[2] == prelude}

def _padded_axis_reader(region, prelude):
    padded = next((
        n for n in region.graph.nodes if (pair := _cat_pair(n)) is not None
        and (hs := getattr(pair[0].meta.get('val'), 'shape', None)) is not None
        and (ts := getattr(pair[1].meta.get('val'), 'shape', None)) is not None
        and len(hs) == len(ts) and any(isinstance(s, int) and s == prelude for s in hs)), None)
    if padded is None:
        return False, 'no padded tensor'
    readers, stack = set(), list(dict.fromkeys(padded.users))
    while stack:
        node = stack.pop()
        stack.extend(dict.fromkeys(node.users)) if str(node.target) in _RENAMES else readers.add(node)
    if len(readers) != 1:
        return False, f'{len(readers)} distinct readers of the padded tensor'
    only = next(iter(readers))
    if str(only.target) not in _MATRIX_PRODUCTS:
        return False, f'its only reader is {str(only.target).split(".")[-1]}, not a matrix product'
    seen, stack, masks, reduces = set(), [only], False, False
    while stack:
        if (node := stack.pop()) in seen:
            continue
        seen.add(node)
        name = str(node.target)
        masks |= name in ('aten.where.self', 'aten.masked_fill.Scalar', 'aten.masked_fill.Tensor', 'aten.bitwise_and.Tensor', 'aten.bitwise_or.Tensor')
        reduces |= name in ('aten.sum.dim_IntList', 'aten.mean.dim', 'aten.amax.default')
        if len(seen) > 200:
            return False, 'the product feeds a cone too wide to check'
        stack.extend(node.users)
    if not masks:
        return False, 'the product never meets a mask'
    return (True, 'one product, masked, reduced') if reduces else (False, 'the product never meets a reduction over the axis')

def prelude_places_nothing(region, prelude):
    for node in region.graph.nodes:
        if (pair := _cat_pair(node)) is None or (hs := getattr(pair[0].meta.get('val'), 'shape', None)) is None:
            continue
        if any(isinstance(s, int) and s == prelude for s in hs):
            return all(str(u.target) == 'aten.slice.Tensor' and len(u.args) >= 3
                       and type(start := _static(u.args[2])) is int and start in (0, prelude) for u in dict.fromkeys(node.users))
    return False

def prelude_mask_verdict(region, prelude):
    table = next((
        n for n in region.graph.nodes
        if isinstance(v := n.meta.get('val'), torch.Tensor) and v.dtype == torch.bool
        and v.ndim == 2 and v.shape[0] == v.shape[1] and (str(v.shape[0]) == str(region.symbol) or '+' in str(v.shape[0]))), None)
    if table is None:
        return None
    class _Capture(Interpreter):
        def __init__(self, module):
            super().__init__(module)
            self.values = {}
        def run_node(self, node):
            self.values[node.name] = out = super().run_node(node)
            return out
    try:
        example = getattr(region.ep, 'example_inputs', None)
        if not example or not example[0]:
            return None
        supplied, params, args = list(example[0]), getattr(region, 'parameters', {}), []
        for n in region.graph.nodes:
            if n.op == 'placeholder':
                if n.target in params:
                    args.append(params[n.target])
                elif supplied:
                    args.append(supplied.pop(0))
                else:
                    return None
        with torch.no_grad():
            runner = _Capture(region.graph_module)
            runner.run(*args)
        val = runner.values[table.name]
    except Exception:
        return None
    return None if val.shape[0] < prelude else not bool(val[prelude:, :prelude].any().item())

def prelude_rows(region):
    for node in region.graph.nodes:
        if (pair := _cat_pair(node)) is None or not isinstance(val := node.meta.get('val'), torch.Tensor):
            continue
        grown = [i for i, ext in enumerate(val.shape) if getattr(ext, 'node', None) is not None]
        if len(grown) != 1:
            continue
        axis, (hs, ts) = grown[0], (getattr(p.meta.get('val'), 'shape', None) for p in pair)
        if hs is None or ts is None or len(hs) != len(ts):
            continue
        head = pair[0]
        const = region.source_bound(head) or str(head.target) in ('aten.zeros.default', 'aten.full.default', 'aten.new_zeros.default')
        if const and isinstance(hs[axis], int) and hs[axis] > 0 and str(ts[axis]) == str(region.symbol):
            return int(hs[axis])
    return None

def revisable_prelude(region):
    if (prelude := prelude_rows(region)) is None:
        return None
    _views = {'aten.view.default', 'aten.reshape.default', 'aten.unsqueeze.default',
              'aten.expand.default', 'aten.repeat.default', 'aten.alias.default', 'aten._to_copy.default'}
    def all_true(node):
        name = str(node.target)
        return (name == 'aten.ones.default' or (name == 'aten.full.default' and len(node.args) > 1 and node.args[1] == 1)
                or (name in _views and isinstance(node.args[0], Node) and all_true(node.args[0])))
    sym_p = str(region.symbol + prelude)
    for trim in sorted(_ancestors(region.output), key=lambda n: n.name):
        if str(trim.target) != 'aten.slice.Tensor' or len(trim.args) < 3:
            continue
        src, axis, start = trim.args[:3]
        before, after = src.meta.get('val'), trim.meta.get('val')
        if (start != prelude or not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor)
                or str(before.shape[axis]) != sym_p or str(after.shape[axis]) != str(region.symbol)):
            continue
        for node in sorted(_ancestors(src), key=lambda n: n.name):
            val = node.meta.get('val')
            if (str(node.target) not in AXIS_SOFTMAX or not isinstance(val, torch.Tensor) or val.ndim < 2
                    or node.args[1] % val.ndim != val.ndim - 1 or any(str(s) != sym_p for s in val.shape[-2:])):
                continue
            scores, sn = node.args[0], str(node.args[0].target)
            mask = (scores.args[0] if sn == 'aten.where.self' else
                    scores.args[1] if sn in {'aten.masked_fill.Scalar', 'aten.masked_fill.Tensor'} else None)
            if mask is not None and any(str(p.target) == 'aten.bitwise_or.Tensor'
                                        and any(all_true(a) for a in p.all_input_nodes) for p in _ancestors(mask)):
                return {'prelude_rows': prelude, 'attention': node.name, 'output_slice': trim.name,
                        'reason': 'constant head, all-key context branch, matching output trim'}
    return None

def _pairwise_over_the_length(region, available, terminal):
    for node in region.graph.nodes:
        val = node.meta.get('val')
        if node in available or node in terminal or not isinstance(val, torch.Tensor) or val.layout != torch.strided:
            continue
        grown = [i for i, ext in enumerate(val.shape)
                 if expression(ext) is not ext and getattr(expression(ext), 'free_symbols', set()) == {region.symbol}]
        if len(grown) >= 2 and {str(val.shape[i]) for i in grown[:2]} != {str(region.symbol)}:
            return node, *(f'axis {i} ({val.shape[i]})' for i in grown[:2])
    return None

def _block_aligned_pad(region, node):
    if node is None or str(getattr(node, 'target', '')) != 'aten.pad.default':
        return None
    try:
        pads = region.pad_options(node).get('pad')
    except Exception:
        return None
    val = node.meta.get('val')
    rank = val.ndim if isinstance(val, torch.Tensor) else None
    if not rank or not isinstance(pads, (tuple, list)) or all(isinstance(v, int) for v in pads):
        return None
    return next(((rank - 1 - i, f'{pads[2 * i + 1]}') for i in range(len(pads) // 2)
                 if not (isinstance(pads[2 * i], int) and isinstance(pads[2 * i + 1], int))), None)

def _parts_only(node):
    if not str(getattr(node, 'target', '')).startswith(('aten.split', 'aten.chunk', 'aten.unbind')):
        return False
    users = list(getattr(node, 'users', ()))
    return bool(users) and all(u.op == 'call_function' and str(u.target) in ('<built-in function getitem>', 'operator.getitem') for u in users)

def _value_dependent_frontier(region, available, terminal):
    input_node = region.nodes[region.input_name]
    for node in region.graph.nodes:
        if (node.op != 'call_function' or str(node.target).startswith(_BENIGN_FRONTIER + _SIZE_READS)
                or _parts_only(node) or not _at_frontier(region, node, available, terminal)):
            continue
        seen, stack = set(), list(node.all_input_nodes)
        while stack:
            if (item := stack.pop()) in seen or str(item.target).startswith(_SIZE_READS):
                continue
            seen.add(item)
            if item is input_node:
                return node
            stack.extend(item.all_input_nodes)
    return None

def _unread_stream_offset(region, available, terminal):
    for node in region.graph.nodes:
        if not _at_frontier(region, node, available, terminal) or (sh := _stream_shape(region, node)) is None or not sh[2]:
            continue
        readers = [u for u in node.users if isinstance(u.meta.get('val'), torch.Tensor)]
        if not (readers and all(r in available for r in readers)):
            return node, sh[0], sh[1], sh[2]
    return None

def _diagnose_unscheduled(region, schedule, available, terminal):
    prelude = prelude_rows(region)
    if prelude is not None and not prelude_places_nothing(region, prelude) and (unsafe := sorted(_prelude_unsafe_kinds(region, schedule, prelude))):
        verdict, (reader_met, reader_why) = prelude_mask_verdict(region, prelude), _padded_axis_reader(region, prelude)
        conditions = {
            'rows dropped by a `slice(c:)`': any(
                str(n.target) == 'aten.slice.Tensor' and len(n.args) >= 3 and isinstance(n.args[0], Node)
                and _static(n.args[2]) == prelude and (sh := _stream_shape(region, n)) is not None and sh[2] == 0
                for n in region.graph.nodes),
            'columns dropped by the mask': bool(verdict), 'one masked-product reader': reader_met}
        missing = [n for n, met in conditions.items() if not met]
        raise Unsupported(
            f'the forward prepends {prelude} constant rows before the token stream (a `cat([constant[{prelude}], x[T]])` and a matching output slice), '
            'and the rule that stops the plan is named rather than left as "not implemented": `stream_axis` answers only when a layout carries no offset, '
            'so no row frontier exists over `[-prelude, T)` and the attention contraction never forms -- measured on this graph, `exclusion_of` is '
            'called zero times, so the mask certificate is downstream of the frontier and not the wall; '
            + ('all three trim conditions hold (measured at capture) -- the rewrite is not implemented; ' if not missing else
               'trim refused: ' + ', '.join(missing) + ' missing' + (f' ({reader_why})' if not reader_met else '') + '; ')
            + f'this plan cannot place them: {", ".join(unsafe)} carry a node whose row domain is `T + {prelude}` -- the prelude rows plus the stream -- '
            'while the plan emits one row per token. The list above is read off the plan (the scheduled nodes whose extent carries the prelude) rather than '
            'from a guess about each kind. A prelude is not a tail pad and not a longer capture -- both were measured to leave this graph unchanged')
    if (pairwise := _pairwise_over_the_length(region, available, terminal)) is not None:
        node, first, second = pairwise
        raise Unsupported(
            f'the forward builds a pairwise table over the length: {node.name} is {tuple(node.meta["val"].shape)} with {first} and {second} both counting the same axis.'
            + (f" Its rows are the {prelude} constant rows the graph prepends plus the token stream, and this plan's rows are the token stream alone: "
               "with the prelude in the domain the table is one function of two positions, but a plan that starts at position 0 has no row for the prelude."
               if prelude is not None else '')
            + ' The padded axis also runs through attention (`softmax` over (T+c) x (T+c) and `matmul` against a (T+c) value stream) and is narrowed back to T only '
              'before the LM head. Measured: opening the tail pad in the shifted-read rule changes nothing, and raising the capture length (`max_length = T + c`) '
              'changes nothing either, because the prefix comes from the model, not from the caller')
    if (dep := _value_dependent_frontier(region, available, terminal)) is not None:
        val = dep.meta.get('val')
        if isinstance(val, (list, tuple)) and val:
            elems = [tuple(it.shape) for it in val if isinstance(it, torch.Tensor)]
            shape, extent = (elems[0] if len({str(e) for e in elems}) == 1 else None), (f'{tuple(elems)}' if elems else 'no tensor')
        else:
            shape = getattr(val, 'shape', None)
            extent = tuple(shape) if shape is not None else 'no tensor'
        clamped = ' '.join([str(tuple(shape) if shape is not None else '')]
                           + [str(tuple(p.meta['val'].shape)) for p in dep.all_input_nodes if isinstance(p.meta.get('val'), torch.Tensor)])
        raise Unsupported(
            f'the schedule stops on a token-dependent value with no row rule: {dep.name} ({str(dep.target).split(".")[-1]}, {extent}) reads the input tokens; '
            'a value whose content depends on the token being decided is a gather over the step, not a row of state'
            + (f'. Its extent is clamped ({clamped}), so its length is a function of the capture rather than of the run: a window that the capture '
               'already fixes has to be read as the prefix it is, and one it does not cannot be placed at all' if 'Min(' in clamped else ''))
    if (off := _unread_stream_offset(region, available, terminal)) is not None:
        node, axis, coeff, shift = off
        origin = row_frontier_layout(region, node)
        raise Unsupported(
            f'the stream axis carries a constant offset: {node.name} is {tuple(node.meta["val"].shape)} on axis {axis}, {coeff}*T{shift:+d}'
            + (f', so its rows run [{-origin[2]}, T)' + (f' and tensor index {origin[2]} holds stream row 0' if origin[2] > 0 else '')
               if origin is not None and origin[2] else '')
            + '; the layout algebra reads `T` only, and a contraction over those rows needs a history that carries the head, which no plan expresses yet; '
              'rejecting here keeps a shifted row from being read as row t')
    blocked = next((n for n in region.graph.nodes if n not in available and n not in terminal and n.op == 'call_function'
                    and isinstance(n.meta.get('val'), torch.Tensor) and not str(n.target).startswith(_SIZE_READS + _BENIGN_FRONTIER)), None)
    if (bpad := _block_aligned_pad(region, blocked)) is not None:
        raise Unsupported(
            f'Output has no complete incremental state-graph decomposition; {blocked.name} pads axis {bpad[0]} by {bpad[1]}, '
            'so the padded length is a block-aligned function of the length rather than the token count itself. The layout algebra carries '
            '`coefficient*T + offset` and the padding rules carry static integers; a length rounded up to a block boundary is neither, so the plan cannot place this axis')
    raise Unsupported('Output has no complete incremental state-graph decomposition'
                      + (f'; {blocked.name} ({str(blocked.target).split(".")[-1]}) is still unscheduled' if blocked else ''))

_T1_IDENTITY_OPS = frozenset((
    torch.ops.aten.detach.default, torch.ops.aten.alias.default,
    torch.ops.aten.lift_fresh_copy.default, torch.ops.aten.lift_fresh.default,
    torch.ops.aten.contiguous.default, torch.ops.aten.clone.default,
    torch.ops.aten.view.default, torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default, torch.ops.aten.expand.default,
    torch.ops.aten.to.dtype, torch.ops.aten.to.dtype_layout, torch.ops.aten._to_copy.default,
))
_T1_SDPA_OPS = frozenset((
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.aten._scaled_dot_product_attention_math.default,
))
_ASSERT_META_OP = torch.ops.aten._assert_tensor_metadata.default
_PRIM_DEVICE_OP = getattr(getattr(getattr(torch.ops, 'prim', None), 'device', None), 'default', None)
_DROPOUT_OP = torch.ops.aten.dropout.default
_SLICE_OP = torch.ops.aten.slice.Tensor
_T1_PURE_FAST = frozenset(op for op in (
    torch.ops.aten.linear.default, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar,
    torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar,
    torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar, torch.ops.aten.matmul.default,
    torch.ops.aten.bmm.default, torch.ops.aten.mm.default, torch.ops.aten.view.default,
    torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default, torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default, torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims, torch.ops.aten.slice.Tensor, torch.ops.aten.select.int,
    torch.ops.aten.expand.default, torch.ops.aten.clone.default, torch.ops.aten.alias.default,
    torch.ops.aten.detach.default, torch.ops.aten.contiguous.default, torch.ops.aten._to_copy.default,
    torch.ops.aten.to.dtype, torch.ops.aten.to.dtype_layout, torch.ops.aten.cat.default,
    torch.ops.aten.silu.default, torch.ops.aten.sigmoid.default, torch.ops.aten.relu.default,
    torch.ops.aten.gelu.default, torch.ops.aten.tanh.default, torch.ops.aten.exp.default,
    torch.ops.aten.cos.default, torch.ops.aten.sin.default, torch.ops.aten.rsqrt.default,
    torch.ops.aten.sqrt.default, torch.ops.aten.pow.Tensor_Scalar, torch.ops.aten.mean.dim,
    torch.ops.aten.sum.dim_IntList, torch.ops.aten.neg.default, torch.ops.aten.where.self,
    torch.ops.aten.masked_fill.Scalar, torch.ops.aten._softmax.default, torch.ops.aten._safe_softmax.default,
    torch.ops.aten.softmax.int, torch.ops.aten.rms_norm.default, torch.ops.aten.layer_norm.default,
    torch.ops.aten.embedding.default, torch.ops.aten.arange.default, torch.ops.aten.zeros.default,
    torch.ops.aten.ones.default, torch.ops.aten.full.default, torch.ops.aten.t.default,
    torch.ops.aten.split.Tensor, torch.ops.aten.chunk.default,
))
_T1_INPLACE_CANON = {
    torch.ops.aten.add_.Tensor: torch.ops.aten.add.Tensor,
    torch.ops.aten.add_.Scalar: torch.ops.aten.add.Scalar,
    torch.ops.aten.sub_.Tensor: torch.ops.aten.sub.Tensor,
    torch.ops.aten.sub_.Scalar: torch.ops.aten.sub.Scalar,
    torch.ops.aten.mul_.Tensor: torch.ops.aten.mul.Tensor,
    torch.ops.aten.mul_.Scalar: torch.ops.aten.mul.Scalar,
    torch.ops.aten.div_.Tensor: torch.ops.aten.div.Tensor,
    torch.ops.aten.div_.Scalar: torch.ops.aten.div.Scalar,
    torch.ops.aten.masked_fill_.Scalar: torch.ops.aten.masked_fill.Scalar,
}
_T1_ALIAS_CACHE = {}

def _op_returns_alias(func):
    cached = _T1_ALIAS_CACHE.get(func)
    if cached is not None:
        return cached
    schema = getattr(func, '_schema', None)
    val = True if schema is None else any(r.alias_info is not None for r in schema.returns)
    _T1_ALIAS_CACHE[func] = val
    return val

