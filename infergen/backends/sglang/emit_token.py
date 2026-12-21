"""Token-stream emission, SglangTokenModel, prepare, and capture."""
from __future__ import annotations

import copy, importlib.util, json, math, operator, os, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn

from infergen.backends._fx_lower import tf32_enabled
from infergen.compiler.program import layer_of

from infergen.backends.sglang.modules import (
    logger,
    ARCH,
    _fail_if,
    _rope_config,
    _write_package,
)
from infergen.backends.sglang.emit_graph import (
    attention_features,
    emit_graph,
)

_aten = torch.ops.aten
_REPEAT = {_aten.expand.default, _aten.expand_as.default}
_UNSTRIPPABLE_REPEAT = {_aten.repeat.default, _aten.repeat_interleave.self_int, _aten.repeat_interleave.Tensor}
_TRANSPARENT = {_aten.clone.default, _aten._unsafe_view.default, _aten.view.default, _aten.reshape.default,
                _aten.unsqueeze.default, _aten.transpose.int, _aten.permute.default, _aten.contiguous.default, _aten.mul.Scalar}

class SpecRefused(Exception):
    def __init__(self, where, reason):
        self.where, self.reason = where, reason
        super().__init__(f'{where}: {reason}')

def _refuse_if(cond, where, reason):
    if cond: raise SpecRefused(where, reason)

def _shape_of(node):
    return None if (val := node.meta.get('val')) is None else tuple(val.shape)

def _time_dimension(shape, stream):
    if shape is None or stream is None: return None
    matches = [i for i, extent in enumerate(shape) if str(extent) == str(stream)]
    return matches[0] if len(matches) == 1 else None

def stored_row(node, limit=32):
    shape = _shape_of(node)
    current, repeat, candidate = node, False, (node if shape is not None and len(shape) == 4 else None)
    for _ in range(limit):
        if current.op != 'call_function' or not current.all_input_nodes: break
        target = current.target
        _refuse_if(target in _UNSTRIPPABLE_REPEAT, node.name,
                   f'{target} materializes the repeated heads, so the row a pool holds is not recoverable from this graph')
        if target in _REPEAT:
            repeat, current, candidate = True, current.all_input_nodes[0], None
        elif target in _TRANSPARENT:
            following = current.all_input_nodes[0]
            rank = None if (fshape := _shape_of(following)) is None else len(fshape)
            if candidate is not None and rank is not None and rank < 4: break
            current = following
            if rank == 4 and candidate is None: candidate = current
        else:
            break
    if not repeat:
        seen, frontier = {node}, list(node.users)
        for _ in range(4):
            nxt = []
            for user in frontier:
                if user in seen or user.op != 'call_function':
                    continue
                seen.add(user)
                if user.target in _REPEAT:
                    repeat = True
                    break
                if user.target in _TRANSPARENT:
                    nxt.extend(user.users)
            if repeat or not nxt:
                break
            frontier = nxt
    return candidate, repeat

def _operand(node, kind, rows, axis):
    stored, repeat = stored_row(node)
    _refuse_if(stored is None, node.name, 'no 4-D [batch, heads, tokens, width] tensor sits above this operand, so the row a pool would hold is not in the graph')
    shape = _shape_of(stored)
    _refuse_if(len(shape) != 4, node.name, f'the stored row has shape {shape}, which is not 4-D')
    stream = _shape_of(node)[axis]
    time_index = _time_dimension(shape, stream)
    _refuse_if(time_index is None, node.name, f'the stored row {shape} does not name the stream axis {stream} exactly once')
    _refuse_if(time_index == 0, node.name, f'the stream is axis 0 of the stored row {shape}; the walk reads [batch, heads, tokens, width] and will not guess a layout it cannot index')
    heads, width = [extent for i, extent in enumerate(shape) if i not in (0, time_index)]
    _refuse_if(any(getattr(e, 'free_symbols', None) for e in (heads, width)), node.name, f'the stored row {shape} leaves a width symbolic')
    return {'node': node.name, 'stored': stored.name, 'kind': kind,
            'rows': (None if kind == 'prefix' else rows), 'heads': int(heads), 'width': int(width), 'repeated': repeat}

def _ancestors(node, depth):
    seen, stack = {node.name}, [(node, 0)]
    while stack:
        current, level = stack.pop()
        yield current
        if level < depth:
            for arg in current.all_input_nodes:
                if arg.name not in seen:
                    seen.add(arg.name)
                    stack.append((arg, level + 1))

def _normalizing(node, width, depth=40):
    rsqrt = _aten.rsqrt.default
    for cand in _ancestors(node, depth):
        if cand.op != 'call_function' or cand.target is not _aten.mul.Tensor or len(cand.all_input_nodes) != 2: continue
        shape = _shape_of(cand)
        if shape is None or str(shape[-1]) != str(width) or len(shape) not in (3, 4) or (len(shape) == 3 and str(shape[1]) == str(width)): continue
        a, b = cand.all_input_nodes
        for w, other in ((a, b), (b, a)):
            ws = _shape_of(w)
            if (w.op in ('placeholder', 'get_attr') and ws is not None and len(ws) == 1
                    and str(ws[0]) == str(width) and any(n.target is rsqrt for n in _ancestors(other, depth))):
                return True
    return False

def rotary_style(node, depth=40):
    interleaved, half_split = [], []
    for cand in _ancestors(node, depth):
        if cand.op != 'call_function': continue
        inputs = cand.all_input_nodes
        if cand.target is _aten.stack.default and len(inputs) == 2: interleaved.append(cand.name)
        if cand.target is _aten.cat.default and inputs and inputs[0].target is _aten.neg.default: half_split.append(cand.name)
    if interleaved and half_split:
        raise SpecRefused(node.name, f'the graph carries both rotation spellings ({interleaved[0]}, {half_split[0]}); which one belongs to this row cannot be decided from the node names')
    if interleaved: return 'interleaved', interleaved[0]
    if half_split: return 'half_split', half_split[0]
    raise SpecRefused(node.name, 'no rotation recombination (stack of even/odd slices, or cat of a negated half) is reachable from this operand')

def _uniform(values, msg, suffix=''):
    _refuse_if(len(values) > 1, 'schedule', f'{msg}: {sorted(values)}{suffix}')
    return next(iter(values)) if values else None

def from_graph(program):
    layers = []
    for kind, node, sub, _detail in program.schedule:
        if kind != 'history': continue
        label = layer_of(node.meta.get('nn_module_stack'))
        _refuse_if(label is None, node.name, 'the attention step carries no layer label, so its rows cannot be attributed to a layer')
        blk = getattr(sub, 'block', None)
        _refuse_if(blk is not None, node.name, f'the contraction commits {blk}-row blocks, so the engine would have to commit blocks before they are final')
        frontier = list(sub.frontier)
        operands = [_operand(op, *sub.demand.get(op, ('prefix', 0)), axis) for op, axis in zip(frontier, sub.frontier_axes)]
        transient, stored = [e for e in operands if e['kind'] == 'newest'], [e for e in operands if e['kind'] != 'newest']
        _refuse_if(not stored, node.name, 'the contraction keeps no row across steps')
        _refuse_if(len(transient) > 1, node.name, f'{len(transient)} operands are read only at their newest row; at most the query can be')
        widths = {(e['heads'], e['width']) for e in stored}
        _refuse_if(len(widths) > 1, node.name, f'stored operands disagree on (heads, width): {sorted(widths)}')
        kv_h, width = sorted(widths)[0]
        q_node = frontier[operands.index(transient[0])] if transient else None
        layers.append({
            'layer': int(label), 'step': node.name, 'query_heads': (None if not transient else transient[0]['heads']),
            'kv': stored, 'retention': sorted({e['kind'] for e in stored}), 'kv_heads': kv_h, 'head_width': width,
            'qk_norm': ({'query': _normalizing(q_node, width), 'key': _normalizing(frontier[operands.index(stored[0])], width)} if transient else None),
            'rotary': (rotary_style(q_node) if transient else None),
        })
    _refuse_if(not layers, 'schedule', 'no attention step was contracted, so there is no KV layout')
    layers.sort(key=lambda e: e['layer'])
    labels = [e['layer'] for e in layers]
    _refuse_if(labels != list(range(len(labels))), 'schedule',
               f'layer labels {labels} are not 0..{len(labels) - 1}; a pipeline stage or a skipped layer is not expressible')
    kv_heads, head_width = _uniform({(e['kv_heads'], e['head_width']) for e in layers},
                                    'layers disagree on (kv heads, head width)', '; one pool cannot hold both')
    attention_heads = _uniform({e['query_heads'] for e in layers},
                               'layers disagree on the query head count', '; the emitted template builds one width for every layer')
    qk_norm = dict(_uniform({tuple(sorted((e['qk_norm'] or {}).items())) for e in layers}, 'layers disagree on where qk-norm sits') or ())
    _refuse_if(qk_norm and qk_norm.get('query') != qk_norm.get('key'), 'schedule',
               f'qk-norm is applied to one of query/key and not the other: {qk_norm}; an RMS norm on one side only is not a shape the template writes')
    style = _uniform({e['rotary'][0] for e in layers if e.get('rotary')}, 'layers disagree on the rotary convention')
    grouped = [(e['layer'], op['node']) for e in layers for op in e['kv']
               if (op['heads'] < (e['query_heads'] or op['heads'])) != op['repeated']]
    _refuse_if(grouped, 'schedule', f'operands {grouped} do not show the broadcast the head counts imply: the stored row and the query row disagree about whether heads were repeated')
    return {
        'layers': layers, 'num_layers': len(layers), 'kv_heads': kv_heads, 'head_width': head_width,
        'attention_heads': attention_heads, 'qk_norm': bool(qk_norm.get('query')), 'rotary_style': style,
        'rotary_evidence': {e['layer']: e['rotary'][1] for e in layers if e.get('rotary')},
        'retention': sorted({k for e in layers for k in e['retention']}),
        'position_limit': (None if program.position_limit >= 2 ** 53 else int(program.position_limit)),
    }

def check_config(graph, config):
    reported, checks = {}, []
    head_dim = getattr(config, 'head_dim', None)
    if head_dim is None and getattr(config, 'hidden_size', None) and getattr(config, 'num_attention_heads', None):
        head_dim = config.hidden_size // config.num_attention_heads
    for name, gv, cv in (('num_hidden_layers', graph['num_layers'], getattr(config, 'num_hidden_layers', None)),
                         ('num_key_value_heads', graph['kv_heads'], getattr(config, 'num_key_value_heads', None)),
                         ('num_attention_heads', graph['attention_heads'], getattr(config, 'num_attention_heads', None)),
                         ('head_dim', graph['head_width'], head_dim)):
        if cv is None or gv is None:
            checks.append({'field': name, 'graph': gv, 'config': cv, 'verdict': 'config-only'})
        else:
            same = int(gv) == int(cv)
            checks.append({'field': name, 'graph': int(gv), 'config': int(cv), 'verdict': 'agree' if same else 'contradict'})
            if not same: reported.setdefault('contradictions', []).append(name)
    _refuse_if(reported.get('contradictions'), 'config',
               f'the config contradicts the captured layout on {reported.get("contradictions")}: {checks}')
    reported.update(checks=checks, sliding_window=getattr(config, 'sliding_window', None))
    _refuse_if(reported['sliding_window'] and graph['retention'] == ['prefix']
               and not any(e.get('sliding_window') for e in graph.get('attention_features', [])),
               'config', 'the config declares a sliding window but every retained operand keeps its whole prefix')
    return reported

def numbers(derived, config):
    graph, (theta, scaling) = derived['graph'], _rope_config(config)
    return {
        'num_layers': graph['num_layers'], 'query_heads': graph['attention_heads'], 'qk_norm': graph['qk_norm'],
        'rope_neox': graph.get('rotary_style') != 'interleaved', 'kv_heads': graph['kv_heads'], 'head_width': graph['head_width'],
        'rope_theta': theta, 'rope_scaling': scaling, 'hidden_act': getattr(config, 'hidden_act', 'silu'),
        'tie_word_embeddings': bool(getattr(config, 'tie_word_embeddings', False)),
        'attention_bias': bool(getattr(config, 'attention_bias', False)), 'capture_position_limit': graph['position_limit'],
        **{k: getattr(config, k) for k in ('hidden_size', 'intermediate_size', 'vocab_size', 'rms_norm_eps', 'max_position_embeddings')},
        **{k: graph[k] for k in ('attention_features', 'dense_template') if k in graph},
    }

def derive(program, config, *, attention_features=None):
    graph = from_graph(program)
    if attention_features is not None:
        _refuse_if(len(attention_features) != graph['num_layers'], 'attention', 'feature count disagrees with the captured layers')
        for layer, feat in zip(graph['layers'], attention_features):
            _refuse_if((feat['heads'], feat['kv_heads'], feat['head_dim']) != (layer['query_heads'], layer['kv_heads'], layer['head_width']),
                       'attention', 'feature geometry disagrees with the captured layer')
        graph['attention_features'] = attention_features
        if (template := getattr(attention_features, 'template', None)) is not None: graph['dense_template'] = template
    checked, contours = check_config(graph, config), {}
    for entry in graph['layers']:
        for op in entry['kv']:
            contours[op['kind']] = contours.get(op['kind'], 0) + op['heads'] * op['width']
    return {'graph': graph, 'config': checked, 'contours': contours,
            'declared': 'hidden_size intermediate_size vocab_size rms_norm_eps rope_theta '
                        'rope_scaling hidden_act attention_bias tie_word_embeddings max_position_embeddings'.split()}

def emit_token_stream(directory: str | Path, model: nn.Module, example: torch.Tensor, *, name: str, max_length: int = 256,
                      allow_unverified_numerics: bool = False, summary_recenter: bool = False) -> tuple[Path, Path]:
    from infergen.backends._token_stream import adapt_token_stream, _TensorScan
    adapted = adapt_token_stream(model, example, max_length=max_length,
                                 allow_unverified_numerics=allow_unverified_numerics, summary_recenter=summary_recenter)
    graph = adapted.graph
    _fail_if(any(s['kind'] != 'recurrence' for s in adapted.specs),
             'SGLang token-stream emission currently requires tensor recurrence regions')
    _fail_if(not name.isidentifier(), 'architecture name must be a Python identifier')
    kernels = {k: dict(adapted.specs[int(k.removeprefix('kernels_'))], slot=m.slot)
               for k, m in graph.named_modules() if isinstance(m, _TensorScan)}
    for node in graph.graph.nodes:
        if node.op == 'call_module' and node.target in kernels:
            n_state = len(kernels[node.target]['state_shapes'])
            for user in node.users:
                _fail_if(user.op != 'call_function' or user.target is not operator.getitem
                         or len(user.args) < 2 or user.args[1] != n_state,
                         f'SGLang token-stream batch mode does not allow downstream reads of carried state from {node.target}')
    spec = dict(
        parameters={k: dict(shape=list(v.shape), dtype=str(v.dtype).removeprefix('torch.'))
                    for k, v in graph.named_parameters(remove_duplicate=False)},
        buffers={k: dict(value=v.tolist(), dtype=str(v.dtype).removeprefix('torch.'))
                 for k, v in graph.named_buffers(remove_duplicate=False)},
        kernels=kernels, max_length=max_length, vocab_size=adapted.config.vocab_size,
        state_bytes_per_request=sum(math.prod(s) * getattr(torch, d).itemsize
                                    for k in kernels.values() for s, d in zip(k['state_shapes'], k['state_dtypes'])),
    )
    code = graph.code.replace('def forward(', 'def run_graph(', 1)
    source = ('import torch\nfrom torch import device\nfrom math import inf, nan\n'
              'from infergen.backends.sglang import SglangTokenModel\n'
              f'SPEC = {spec!r}\nclass {name}(SglangTokenModel):\n    spec = SPEC\n'
              + '\n'.join('    ' + line for line in code.splitlines()) + f'\nEntryClass = {name}\n')
    return _write_package(directory, name, source, exist_ok=False, extra_files={'state-spec.json': json.dumps(spec, indent=2) + '\n'})

class SglangTokenModel(nn.Module):
    def __init__(self, config, quant_config=None, prefix=''):
        super().__init__()
        from sglang.srt.runtime_context import get_server_args, get_parallel
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from infergen.acceleration.recurrence import ScanReference, build_history_meta
        from infergen.backends._token_stream import _TensorScan
        args, parallel = get_server_args(), get_parallel()
        _fail_if(parallel.tp_size != 1 or args.pp_size != 1 or args.dp_size != 1
                 or not args.disable_cuda_graph or not args.disable_radix_cache
                 or args.speculative_algorithm is not None or args.enable_lora
                 or args.disaggregation_mode != 'null' or quant_config is not None,
                 'SGLang tensor state requires TP=PP=DP=1, eager, no radix cache, speculation, LoRA or disaggregation')
        _fail_if(not args.max_running_requests or args.max_running_requests < 1,
                 'SGLang tensor state requires an explicit max_running_requests budget')
        _fail_if(torch.get_default_dtype() == torch.float32 and tf32_enabled(),
                 'float32 tensor-state projections require TF32 disabled')
        self.capacity = args.max_running_requests + 1
        self.lengths, self.generations, self._state_buffers = [0] * self.capacity, [-1] * self.capacity, {}

        def owner(path):
            parts, mod = path.split('.'), self
            for part in parts[:-1]:
                if not hasattr(mod, part): mod.add_module(part, nn.Module())
                mod = getattr(mod, part)
            return mod, parts[-1]

        for key, item in self.spec['parameters'].items():
            dtype = getattr(torch, item['dtype'])
            _fail_if(dtype != torch.get_default_dtype(), 'SGLang tensor state serving dtype must equal the captured parameter dtype')
            mod, leaf = owner(key)
            mod.register_parameter(leaf, nn.Parameter(torch.empty(item['shape'], dtype=dtype), requires_grad=False))
        for key, item in self.spec['buffers'].items():
            mod, leaf = owner(key)
            mod.register_buffer(leaf, torch.tensor(item['value'], dtype=getattr(torch, item['dtype'])))
        for index, (key, item) in enumerate(self.spec['kernels'].items()):
            ns = dict(torch=torch, device=torch.device, inf=math.inf, nan=math.nan)
            exec(item['body'], ns)
            body = nn.Module()
            body.forward = ns['forward'].__get__(body, nn.Module)
            ref = ScanReference(body, len(item['state_shapes']), item.get('invalid_state_index'))
            if (item.get('history_dynamic_block') and '_contraction' in ns
                    and all(item.get(k) is not None for k in ('history_capacity', 'history_axes', 'history_output_axis'))):
                ref._history_meta = build_history_meta(
                    ns['_contraction'], item['history_capacity'], tuple(item['history_axes']),
                    item['history_output_axis'], retained=item.get('history_retained'),
                    window=item.get('history_window'), max_length=item.get('history_max_length'), sdpa=item.get('history_sdpa'))
            elif (cinfo := item.get('convolution')) is not None:
                ref._conv_meta = dict(history=int(item['state_shapes'][0][-1]), dilation=cinfo['dilation'],
                                      groups=cinfo['groups'], width=cinfo['width'])
            elif item.get('delay') is not None: ref._delay_lag = int(item['delay'])
            elif item.get('fold') is not None:
                ref._fold_meta = (item['fold'], getattr(torch, item.get('fold_out_dtype', item['state_dtypes'][0])),
                                  getattr(torch, item['state_dtypes'][0]))
            self.add_module(key, _TensorScan(ref, item['slot'], item['state_contract']))
            names = [f'_request_state_{index}_{i}' for i in range(len(item['state_shapes']))]
            for bname, shape, dtype in zip(names, item['state_shapes'], item['state_dtypes']):
                self.register_buffer(bname, torch.zeros((self.capacity, *shape), dtype=getattr(torch, dtype)), persistent=False)
            self._state_buffers[item['slot']] = names
        self._slot_buf_tensors = self._buffers_by_slot()

        class CapturedLogits(LogitsProcessor):
            def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None): return hidden_states.float()

        logits_config = copy.copy(config)
        logits_config.final_logit_softcapping = None
        self.logits_processor = CapturedLogits(logits_config, skip_all_gather=True)

    def _buffers_by_slot(self):
        return {s: [getattr(self, n) for n in ns_] for s, ns_ in self._state_buffers.items()}

    def load_weights(self, weights):
        targets = {**dict(self.named_buffers(remove_duplicate=False)), **dict(self.named_parameters(remove_duplicate=False))}
        required, loaded = set(self.spec['parameters']), set()
        for name, value in weights:
            if 'rotary_emb.inv_freq' in name: continue
            if (target := targets.get(name)) is None:
                raise ValueError(f'unexpected SGLang token-stream weight: {name}')
            _fail_if(target.shape != value.shape, f'checkpoint tensor shape differs: {name}')
            target.data.copy_(value)
            loaded.add(name)
        _fail_if(required - loaded, f'missing captured weights: {sorted(required - loaded)}')
        return loaded

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool
        _fail_if(kwargs or (input_ids.is_cuda and torch.cuda.is_current_stream_capturing()),
                 'SGLang tensor state supports eager token forward only')
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return self.logits_processor(input_ids, input_ids.new_empty((0, self.spec['vocab_size']), dtype=torch.float32), None, forward_batch)
        if mode.is_decode(): counts = [1] * forward_batch.batch_size
        elif mode.is_extend_without_speculative(): counts = forward_batch.extend_seq_lens_cpu
        else: raise ValueError('unsupported SGLang forward mode for tensor state')
        slots = forward_batch.req_pool_indices.tolist()
        _fail_if(len(slots) != len(counts) or sum(counts) != input_ids.numel(), 'SGLang request segments do not cover the input tokens')
        req_gen, starts, cur = get_req_to_token_pool().req_generation, [], 0
        for slot, count in zip(slots, counts):
            _fail_if(not 0 < slot < self.capacity or count <= 0, 'SGLang request slot exceeds the allocated tensor-state budget')
            starts.append(cur)
            cur += count
        firsts = positions.index_select(0, torch.tensor(starts, dtype=torch.long, device=positions.device)).tolist()
        updates = []
        for start, slot, count, first in zip(starts, slots, counts, firsts):
            gen = int(req_gen[slot])
            _fail_if(not torch.equal(positions[start:start + count], torch.arange(first, first + count, device=positions.device)),
                     'SGLang request positions must be consecutive within each segment')
            _fail_if(first and (self.lengths[slot] != first or self.generations[slot] != gen),
                     'SGLang request continuation has no matching tensor state')
            _fail_if(first + count > self.spec['max_length'], 'SGLang request exceeds the captured position domain')
            updates.append((slot, first + count, gen))
        from infergen.backends._token_stream import BatchStreamContext
        is_decode = mode.is_decode() and all(c == 1 for c in counts)
        ctx = BatchStreamContext('__batch__', self._buffers_by_slot(), slots, counts, firsts, None, is_decode, True)
        raw = self.run_graph(input_ids, positions, ctx)
        logits = raw[0] if isinstance(raw, (tuple, list)) else raw
        _fail_if(logits.shape != (input_ids.numel(), self.spec['vocab_size']), 'captured graph returned an invalid token-to-logits shape')
        result = self.logits_processor(input_ids, logits, None, forward_batch)
        for slot, following, gen in updates:
            self.lengths[slot], self.generations[slot] = following, gen
        return result

def _cache_dir():
    path = Path((os.environ.get('XDG_CACHE_HOME') or str(Path.home() / '.cache')).strip('\'"')) / 'infergen/sglang'
    path.mkdir(parents=True, exist_ok=True)
    return path

def prepare(server_args, *args, **kwargs):
    if os.environ.get('INFERGEN_SGLANG_ENABLE') != '1':
        return server_args
    status = dict(emitted=False, reason_code=None)
    try:
        _fail_if(server_args.pp_size != 1 or server_args.quantization is not None or server_args.revision is not None
                 or str(server_args.model_impl) not in ('auto', 'sglang') or json.loads(server_args.json_model_override_args or '{}'),
                 'pipeline parallel, quantized, revision, explicit backend or config override is unsupported')
        _fail_if(os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE'), 'explicit external model package takes precedence')
        directory = Path(tempfile.mkdtemp(prefix='sglang-', dir=_cache_dir()))
        result = subprocess.run([sys.executable, '-m', __name__, server_args.model_path, str(directory)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        (directory / 'capture.log').write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f'capture/emission failed (exit={result.returncode}); see local capture.log in cache directory')
        package = directory / f'infergen_{ARCH.lower()}'
        os.environ['PYTHONPATH'] = str(directory) + os.pathsep + os.environ.get('PYTHONPATH', '')
        os.environ['SGLANG_EXTERNAL_MODEL_PACKAGE'] = package.name
        sys.path.insert(0, str(directory))
        server_args.json_model_override_args = json.dumps({'architectures': [ARCH]})
        status.update(emitted=True, architecture=ARCH)
    except Exception as exc:
        status['reason_code'] = type(exc).__name__
        logger.warning('InferGen SGLang selection=%s', json.dumps(status, ensure_ascii=False))
        if path := os.environ.get('INFERGEN_SGLANG_STATUS'):
            try: Path(path).write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
            except OSError as err: logger.warning('Unable to write InferGen SGLang status file (%s)', type(err).__name__)
        if os.environ.get('INFERGEN_SGLANG_ALLOW_FALLBACK') != '1':
            raise
        return server_args
    logger.warning('InferGen SGLang selection=%s', json.dumps(status, ensure_ascii=False))
    if path := os.environ.get('INFERGEN_SGLANG_STATUS'):
        try: Path(path).write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
        except OSError as err: logger.warning('Unable to write InferGen SGLang status file (%s)', type(err).__name__)
    return server_args

def register():
    if os.environ.get('INFERGEN_SGLANG_ENABLE') != '1':
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register('sglang.srt.server_args.prepare_server_args', prepare, HookType.AFTER)

def capture(checkpoint, directory):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
    _fail_if(getattr(model.config, 'quantization_config', None), 'emitted SGLang model requires an unquantized checkpoint')
    example = torch.arange(8) % model.config.vocab_size
    _, source = emit_graph(directory, model, example, name=ARCH,
                           max_length=getattr(model.config, 'max_position_embeddings', 16384), fuse_residual_norm=True)
    with source.open('a') as handle:
        handle.write('''
_original_forward = EntryClass.forward
def _observed_forward(self, *args, **kwargs):
    if not getattr(self, '_infergen_observed', False):
        self._infergen_observed = True
        if marker := os.environ.get('INFERGEN_SGLANG_FORWARD_MARKER'):
            with open(marker, 'a') as handle: handle.write('emitted_forward\\n')
        print('InferGen SGLang execution_path=emitted_forward', flush=True)
        EntryClass.forward = _original_forward
    return _original_forward(self, *args, **kwargs)
EntryClass.forward = _observed_forward
''')
    module_spec = importlib.util.spec_from_file_location('_infergen_emission_check', source)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    assert module.EntryClass.__name__ == ARCH

if __name__ == '__main__':
    capture(sys.argv[1], sys.argv[2])
