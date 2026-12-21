import collections, copy, math
from contextlib import nullcontext
import torch
from infergen.compiler.capture.algebra_core import Unsupported
from infergen.state import CanvasProgram, SnapshotProgram  # noqa: F401

_NULLCONTEXT = nullcontext()
_MATMUL_ARGS = {'aten.mm.default': (0, 1), 'aten.bmm.default': (0, 1), 'aten.addmm.default': (1, 2),
                'aten.baddbmm.default': (1, 2), 'aten.matmul.default': (0, 1)}

def _require(cond, msg, exc=ValueError):
    if not cond: raise exc(msg)

class ReplayProgram(SnapshotProgram):
    EXACT_LEAVES = (torch.nn.Embedding, torch.nn.Linear, torch.nn.LayerNorm, torch.nn.Dropout,
                    torch.nn.Identity, torch.nn.GELU, torch.nn.SiLU, torch.nn.ReLU, torch.nn.Tanh)

    def __init__(self, module, example, max_length=None, reason='derived synthesis declined',
                 pinned=None, leaf_calls=None, measured_macs=None, per_op_elements=None, per_op_macs=None,
                 per_op_macs_by_owner=None, mac_model=None, mac_model_refusal=None, assume_causal=False, attention_shapes=()):
        self.module = module
        self.example = example.detach().clone(memory_format=torch.contiguous_format)
        self.input_shape, self.input_dtype, self.input_device = tuple(self.example.shape[1:]), self.example.dtype, self.example.device
        self.max_length, self.reason, self.pinned = max_length, reason, pinned
        self.position_limit = max_length if max_length is not None else 2**63 - 1
        self.attention_shapes = tuple(attention_shapes)
        self.leaf_calls, self.measured_macs = dict(leaf_calls or {}), measured_macs
        self.per_op_elements, self.per_op_macs = dict(per_op_elements or {}), dict(per_op_macs or {})
        self.per_op_macs_by_owner, self.mac_model = dict(per_op_macs_by_owner or {}), dict(mac_model or {})
        self.mac_model_refusal, self._assume_causal = mac_model_refusal, bool(assume_causal)
        self.reset()

    def to(self, device=None, dtype=None):
        if isinstance(device, torch.dtype) and dtype is None:
            device, dtype = None, device
        target_device = self.input_device if device is None else torch.device(device)
        if self.position > 0:
            raise ValueError('Move a ReplayProgram with .to() before committing tokens (call reset() first)')
        self.module.to(device=target_device, dtype=dtype)
        ex_dtype = dtype if (dtype is not None and self.example.is_floating_point()) else self.example.dtype
        self.example = self.example.to(device=target_device, dtype=ex_dtype).contiguous()
        self.input_dtype, self.input_device = self.example.dtype, self.example.device
        self.reset()
        return self

    def clone(self):
        forked = copy.copy(self)
        forked.restore(self.snapshot())
        return forked
    def reset(self):
        self.history, self.position = self.example[:0].clone(), 0
        self._reset_recovery()
    def _snapshot_state(self): return dict(position=self.position, history=self.history)
    def _load_recovery_state(self, state): self.position, self.history = state['position'], state['history']
    def retained_tensors(self): return [self.history]
    def _committed(self, committed): return (self.pinned or self.max_length or self.position or 1) if committed is None else committed
    def price_macs(self, length): return price_from_model(self.mac_model, int(length)) if self.mac_model else {}
    def truncate(self, length):
        _require(type(length) is int and 0 <= length <= self.position, 'Replay truncation requires an existing prefix')
        self.history, self.position = self.history[:length].clone(), length
        return self

    def append(self, tokens, *, allow_unverified_numerics=False):
        _require(isinstance(tokens, torch.Tensor) and tokens.dtype == self.input_dtype and tokens.device == self.input_device
                 and tokens.layout == torch.strided and tokens.ndim == len(self.input_shape) + 1
                 and tuple(tokens.shape[1:]) == self.input_shape and tokens.shape[0] >= 1 and not tokens.requires_grad,
                 'Expected nonempty raw input chunk with the captured device and dtype and without grad')
        _require(self.position + tokens.shape[0] <= self.position_limit, 'Prefix exceeds the declared length domain')
        with (torch.inference_mode(False) if torch.is_inference_mode_enabled() else _NULLCONTEXT), torch.no_grad():
            owned = tokens.detach().clone(memory_format=torch.contiguous_format)
            if owned.is_floating_point() or owned.is_complex():
                _require(torch.isfinite(owned).all().item(), 'Nonfinite input outside the research numerical domain')
            n_new, result, history = owned.shape[0], None, self.history
            if self._assume_causal and n_new > 1:
                candidate = torch.cat([history, owned], dim=0) if history.shape[0] else owned
                out = self.module(candidate)
                if out.shape[0] == candidate.shape[0]:
                    result, history = out[-n_new:].clone(), candidate
                    _require(torch.isfinite(result).all().item(), 'Nonfinite source output', ArithmeticError)
            if result is None:
                rows = []
                for token in owned.unbind(0):
                    history = torch.cat([history, token.unsqueeze(0)], dim=0)
                    out = self.module(history)
                    _require(out.shape[0] >= 1, 'Source Forward must return at least one row per prefix')
                    _require(torch.isfinite(out[-1:]).all().item(), 'Nonfinite source output', ArithmeticError)
                    rows.append(out[-1:].clone())
                result = torch.cat(rows, dim=0)
            self.history, self.position = history, self.position + n_new
            return result

    def retention(self, committed=None):
        committed = self._committed(committed)
        retained = committed * math.prod(self.input_shape) * self.input_dtype.itemsize
        item = {'item': 'input_prefix', 'kind': 'input_prefix', 'owner': 'this program',
                'producer': 'the caller: one committed token row per step', 'consumers': [],
                'last_use': 'every step reads the whole prefix', 'retention': f'{committed} row(s) of the raw input, never evicted',
                'bounded': False, 'truncatable': True, 'frontier_rows': None, 'rows': {'input': ('prefix', committed, retained)}, 'retained_bytes': retained}
        return {'items': [item], 'retained_bytes': retained, 'growth': 'linear', 'committed': committed, 'recoverability': 'truncatable',
                'truncatable': True, 'block_truncatable': False, 'block': None, 'length_bound_items': [], 'bounded': False,
                'demand_bound_bytes': retained, 'peak_bytes': retained}

    def module_elements(self, committed=None):
        rows, element = int(self._committed(committed)), math.prod(self.input_shape)
        total = 0
        quadratic = sum(h * (d + v) for h, d, v in self.attention_shapes) * rows * rows
        reductions = sum(h for h, _, _ in self.attention_shapes) * rows * rows
        for name, leaf in self.module.named_modules():
            if not name or next(leaf.children(), None) is not None:
                continue
            if (weight := getattr(leaf, 'weight', None)) is None: continue
            if not isinstance(leaf, self.EXACT_LEAVES):
                return None, (f'`{name or type(leaf).__name__}` is a {type(leaf).__name__} with weights, whose element count depends on shapes this static counter does not model '
                              '(attention is T^2, a routed block is data-dependent); no number is reported rather than a guessed one')
            total += rows * int(weight.shape[1] if isinstance(leaf, torch.nn.Embedding) else weight.numel()) * max(1, int(self.leaf_calls.get(name, 1)))
        parts = [f'{rows * element} input elements ({rows} rows x {element})', f'{total} weight elements (sum over leaves of rows x in x out)']
        if reductions: parts.append(f'{reductions} reduction elements (heads x T^2 per block: the softmax over the score matrix)')
        if quadratic:
            parts.append(f'{quadratic} attention elements across {len(self.attention_shapes)} observed self-attention calls')
        parts.append('excludes functional operations outside observed self-attention and weighted leaves')
        self.mac_like = total + quadratic
        return rows * element + total + quadratic + reductions, 'static total = ' + ' + '.join(parts)

    def describe(self):
        domain = ({'singleton': 1, 'pinned': self.pinned, 'capture_claim': f'the graph was captured at T={self.pinned}', 'admitted_max': self.position_limit,
                   'beyond_pin': 'a replay re-runs the source module, so longer prefixes are served even though the capture claims only the pin'}
                  if self.pinned is not None else {'singleton': 1, 'dynamic_min': 2, 'dynamic_max': self.max_length})
        return {'schedule': [], 'mode': 'replay', 'boundary': 'canonical', 'reason': self.reason, 'input_shape': self.input_shape,
                'input_dtype': str(self.input_dtype), 'output_semantics': 'one complete last-position output per committed prefix', 'length_domain': domain,
                'position_metadata': {'committed_tokens': self.position, 'limit': self.position_limit}, 'history_storage': 'the retained raw input prefix; no derived state',
                'cost_per_step': ('O(T) source Forward over the full prefix; no history reuse. The rows a step hands the module are 1, 2, ..., T, '
                                  'so a prefix of T steps costs T(T+1)/2 rows -- quadratic in the length (measured on `prophetnet`: 36/136/528 rows at T=8/16/32). '
                                  'Wall clock at tiny sizes is overhead-dominated and cannot separate this from linear; the row count can'),
                'numerics': 'the source Forward itself, executed unmodified', 'scope': 'any legal autoregressive prefix model the derived path declines'}

def op_price_model(module, example, *, lengths=None, holdouts=None):
    tokens_available = int(example.shape[0])
    lengths = tuple(lengths) if lengths else tuple(range(tokens_available - 3, tokens_available + 1))
    _require(len(lengths) == 4 and min(lengths) >= 2, 'op_price_model needs four lengths, all at least 2')
    _require(example.shape[0] >= max(lengths), f'op_price_model needs an example of at least {max(lengths)} tokens, got {example.shape[0]}')
    samples = []
    for length in lengths:
        per_op_macs = _leaf_calls(module, example[:length].clone(), ops=True)[3]
        _require(per_op_macs, f'the forward produced no priced operations at T={length}, so the price model cannot be fitted there; a shorter probe example is the fix, not another rule')
        samples.append(per_op_macs)
    model, step = {}, lengths[1] - lengths[0]
    for name in set().union(*samples):
        v = [s.get(name, 0) for s in samples]
        third = v[3] - 3 * v[2] + 3 * v[1] - v[0]
        if third != 0:
            model[name] = {'degree': None, 'values': dict(zip(lengths, v)),
                           'reason': f'{name} does not follow a quadratic in the token count (third difference {third} over {lengths}); the curve is not established by these probes, so it is refused rather than extrapolated'}
        elif v[2] - 2 * v[1] + v[0] == 0:
            slope = (v[1] - v[0]) // step if step else 0
            model[name] = {'degree': 1, 'slope': slope, 'intercept': v[0] - slope * lengths[0]}
        else:
            model[name] = {'degree': 2, 'points': {lengths[1]: v[1], lengths[2]: v[2], lengths[3]: v[3]}}
    refusal = next((fit['reason'] for fit in model.values() if fit['degree'] is None), None)
    _require(not refusal, refusal, Unsupported)
    top, checked = max(lengths), []
    for length in (holdouts if holdouts is not None else (top // 2, top - 6)):
        if min(lengths) <= length <= top or length > tokens_available or length < 2: continue
        predicted, actual = sum(price_from_model(model, length).values()), sum(_leaf_calls(module, example[:length].clone(), ops=True)[3].values())
        _require(predicted == actual, f'the fits pass the four probes but miss a length they never saw: at T={length} they predict {predicted} MACs and the forward spends {actual}; a curve that changes outside the probe window is not extrapolated here', Unsupported)
        checked.append(length)
    model.update(__fit_through=top, __verified_through=max(checked) if checked else None, __holdouts=checked)
    return model

def price_from_model(model, length):
    def eval_fit(fit):
        if fit['degree'] == 1: return fit['slope'] * length + fit['intercept']
        pts = sorted(fit['points'].items())
        return int(round(sum(float(y_i) * math.prod((length - x_j) / (x_i - x_j) for j, (x_j, _) in enumerate(pts) if j != i)
                             for i, (x_i, y_i) in enumerate(pts))))
    return {name: eval_fit(fit) for name, fit in model.items() if not name.startswith('__')}

def _leaf_calls(module, example, ops=False):
    calls, handles, recorder = {}, [], None
    if ops:
        from torch.utils._python_dispatch import TorchDispatchMode
        class _Recorder(TorchDispatchMode):
            def __init__(self):
                self.elements, self.macs, self.by_owner, self.stack = collections.Counter(), collections.Counter(), collections.Counter(), []
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out, name = func(*args, **(kwargs or {})), str(func)
                if isinstance(out, torch.Tensor): self.elements[name] += out.numel()
                if name in _MATMUL_ARGS:
                    left, right = (args[i] for i in _MATMUL_ARGS[name])
                    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
                        mac = math.prod(left.shape[:-1]) * int(left.shape[-1]) * int(right.shape[-1])
                        self.macs[name] += mac
                        self.by_owner[(self.stack[-1] if self.stack else '<outside any module>', name)] += mac
                return out
        recorder = _Recorder()
    for name, leaf in module.named_modules():
        if not name or getattr(leaf, 'weight', None) is None or next(leaf.children(), None) is not None: continue
        calls[name] = 0
        def hook(mod, args, kwargs, name=name):
            calls[name] += 1
            if ops: recorder.stack.append(name)
        handles.append(leaf.register_forward_pre_hook(hook, with_kwargs=True))
        if ops:
            def after(mod, args, output):
                recorder.stack.pop()
            handles.append(leaf.register_forward_hook(after, always_call=True))
    per_op, macs, per_op_macs, by_owner = None, None, {}, {}
    try:
        with torch.no_grad(), (recorder if ops else _NULLCONTEXT): module(example)
        per_op = dict(recorder.elements) if ops else {}
        if ops: per_op_macs, by_owner = dict(recorder.macs), {f'{o} | {op}': m for (o, op), m in recorder.by_owner.items()}
    except Exception: per_op = None
    finally:
        for h in handles: h.remove()
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as counter: module(example)
        macs = counter.get_total_flops() // 2
    except Exception: pass
    return calls, macs, per_op, per_op_macs, by_owner

class _AttentionShapes(torch.overrides.TorchFunctionMode):
    def __init__(self, length):
        self.length = length
        self.shapes = []
        self.scores = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is torch.nn.functional.scaled_dot_product_attention:
            q, k, v = (args[i] if i < len(args) else kwargs[key] for i, key in enumerate(('query', 'key', 'value')))
            if q.shape[-2] == k.shape[-2] == self.length:
                self.shapes.append((math.prod(result.shape[:-2]), q.shape[-1], v.shape[-1]))
        elif func in (torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.bmm) and len(args) >= 2:
            left, right = args[:2]
            if left.ndim >= 3 and right.ndim >= 3 and left.shape[-2] == self.length:
                batch = result.shape[:-2]
                if left.shape[-1] == self.length and batch in self.scores:
                    self.shapes.append((math.prod(batch), self.scores.pop(batch), right.shape[-1]))
                elif right.shape[-1] == self.length:
                    self.scores[batch] = left.shape[-1]
        return result


def _verify_prefix_causal(module, example, full_out):
    if not isinstance(full_out, torch.Tensor) or full_out.shape[0] != example.shape[0] or example.shape[0] < 2:
        return
    tol = 1e-2 if full_out.dtype in (torch.float16, torch.bfloat16) else 1e-4
    cuts = sorted({max(1, example.shape[0] // 2), example.shape[0] - 1})
    with torch.no_grad():
        for k in cuts:
            prefix_out = module(example[:k])
            if not isinstance(prefix_out, torch.Tensor) or prefix_out.shape != full_out[:k].shape:
                raise Unsupported(
                    f'Source module is not prefix-causal (output shape mismatch at prefix length {k}); '
                    'pass allow_non_causal=True to force prefix replay')
            if prefix_out.is_floating_point() or prefix_out.is_complex():
                if not torch.allclose(prefix_out, full_out[:k], rtol=tol, atol=tol):
                    diff = float((prefix_out.float() - full_out[:k].float()).abs().max())
                    raise Unsupported(
                        f'Source module is not causal (prefix output changes by max_abs={diff:.3e} '
                        'when future tokens are appended); pass allow_non_causal=True to force prefix replay')
            elif not torch.equal(prefix_out, full_out[:k]):
                raise Unsupported(
                    'Source module is not causal (prefix output changes when future tokens are appended); '
                    'pass allow_non_causal=True to force prefix replay')


def synthesize_replay(module, example, max_length=None, reason='derived synthesis declined',
                      pinned=None, op_probe=False, probe_example=None, verify_causal=False):
    _require(isinstance(example, torch.Tensor) and not example.requires_grad and example.is_contiguous() and example.shape[0] >= 2,
             'Recompute entry expects a contiguous prefix example with T >= 2')
    calls, macs, per_op, per_op_macs, by_owner = _leaf_calls(module, example, ops=op_probe)
    model, model_refusal = None, None
    if op_probe:
        try: model = op_price_model(module, probe_example if probe_example is not None else example)
        except (ValueError, Unsupported) as refusal: model_refusal = str(refusal)
    with torch.no_grad(), _AttentionShapes(example.shape[0]) as attention:
        probe = module(example)
    _require(isinstance(probe, torch.Tensor) and probe.shape[0] >= 1, 'Source Forward must return a tensor with at least one row')
    if verify_causal:
        _verify_prefix_causal(module, example, probe)
    return ReplayProgram(module, example, max_length=max_length, reason=reason, pinned=pinned, leaf_calls=calls, attention_shapes=attention.shapes,
                         measured_macs=macs, per_op_elements=per_op, per_op_macs=per_op_macs,
                         per_op_macs_by_owner=by_owner, mac_model=model, mac_model_refusal=model_refusal)
