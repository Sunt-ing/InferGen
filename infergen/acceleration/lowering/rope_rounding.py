"""RoPE dtype-rounding detection via fake-tensor eager dispatch or exported graph scan."""
from __future__ import annotations

import copy
from functools import partial
from itertools import product

import torch
from torch import nn
from torch.fx import Node

from infergen.compiler.capture.contract import export_forward
from infergen.compiler.capture.normalize import disabled_autocast_regions, unconditional_zero_padding


class _RoPEScanDone(Exception):
    pass


def _classify_rope_dtypes(dts):
    if all(d == torch.float16 for d in dts):
        return 'fp16_steps'
    if all(d == torch.float32 for d in dts[-3:]):
        return 'fp32'
    return 'mixed'


def _finalize_rope_facts(facts):
    return {p: rows[0] for p, rows in facts.items() if len(rows) == 2 and len(set(rows)) == 1}


def _scan_ep_rope_rounding(ep_obj):
    facts = {}
    skip_ops = ('aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten.type_as.default', 'aten.unsqueeze.default')

    def coordinate(node, target):
        while isinstance(node, Node) and (
            str(node.target) in skip_ops
            or (str(node.target) == 'aten.mul.Tensor' and len(node.args) == 2 and type(node.args[1]) in (int, float) and node.args[1] == 1)
        ):
            node = node.args[0]
        return node.args[0] if isinstance(node, Node) and str(node.target) == target else None

    for node in ep_obj.graph.nodes:
        if (str(node.target) != 'aten.add.Tensor' or len(node.args) != 2 or node.kwargs
                or not all(isinstance(a, Node) and str(a.target) == 'aten.mul.Tensor' and len(a.args) == 2 and not a.kwargs for a in node.args)):
            continue
        left, right = node.args
        for (q, cos), (rotated, sin) in product((left.args, left.args[::-1]), (right.args, right.args[::-1])):
            if not all(isinstance(a, Node) for a in (q, cos, rotated, sin)):
                continue
            angle = coordinate(cos, 'aten.cos.default')
            if angle is None or coordinate(sin, 'aten.sin.default') is not angle or str(rotated.target) != 'aten.cat.default' or rotated.args[1:] != (-1,):
                continue
            parts = rotated.args[0]
            if len(parts) != 2 or str(parts[0].target) != 'aten.neg.default':
                continue
            second = parts[0].args[0]
            first = parts[1]
            width = q.meta['val'].shape[-1]
            if (type(width) is not int or width % 2 or first.args[2:4] != (0, width // 2) or second.args[2:4] != (width // 2, 9223372036854775807)
                    or not all(str(a.target) == 'aten.slice.Tensor' and a.args[0] is q and a.args[1] % q.meta['val'].ndim == q.meta['val'].ndim - 1
                               and (len(a.args) == 4 or a.args[4] == 1) for a in (first, second))):
                continue
            rounding = _classify_rope_dtypes([a.meta['val'].dtype for a in (q, cos, sin, left, right, node)])
            for path, _ in node.meta.get('nn_module_stack', {}).values():
                facts.setdefault(path, []).append(rounding)
            break
    return _finalize_rope_facts(facts)


_ROPE_MISSING_FWD = object()


def _install_rope_probe_hooks(probe, target_paths, stub_paths):
    active = []
    hooks = []
    saved_stubs = []

    def _post(m, _i, _o, p=''):
        while active and active.pop() != (m, p):
            pass

    verified_passthrough_types = {}
    for path, mod in probe.named_modules():
        if target_paths is None or path in target_paths:
            hooks.extend((
                mod.register_forward_pre_hook(lambda m, _i, p=path: active.append((m, p))),
                mod.register_forward_hook(partial(_post, p=path)),
            ))
        if path in stub_paths and not getattr(mod, '_forward_hooks', None) and not getattr(mod, '_forward_pre_hooks', None):
            orig_attr = mod.__dict__.get('forward', _ROPE_MISSING_FWD)
            orig_bound = mod.forward
            saved_stubs.append((mod, orig_attr))

            def _make_stub(m, ob):
                cls = type(m)

                def _stub(*a, **kw):
                    if verified_passthrough_types.get(cls) is True and a and isinstance(a[0], torch.Tensor):
                        return a[0]
                    out = ob(*a, **kw)
                    if cls not in verified_passthrough_types:
                        verified_passthrough_types[cls] = (
                            bool(a) and isinstance(a[0], torch.Tensor) and isinstance(out, torch.Tensor)
                            and out.shape == a[0].shape and out.dtype == a[0].dtype
                        )
                    return out

                return _stub

            mod.forward = _make_stub(mod, orig_bound)
    return active, hooks, saved_stubs


def _scan_eager_fake_rope_rounding(probe, sample, target_paths, stub_paths):
    from torch.utils._python_dispatch import TorchDispatchMode

    active, hooks, saved_stubs = _install_rope_probe_hooks(probe, target_paths, stub_paths)
    cos_origin = {}
    sin_origin = {}
    slice_first = {}
    slice_second = {}
    neg_second = {}
    rotated_map = {}
    mul_map = {}
    alias_root = {}
    keepalive = []
    facts = {}
    done_targets = set()
    all_tables = (cos_origin, sin_origin, slice_first, slice_second, neg_second, rotated_map)
    prop_ops = frozenset({
        'aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten._to_copy.default', 'aten.type_as.default',
        'aten.unsqueeze.default', 'aten.clone.default', 'aten.contiguous.default', 'aten.alias.default', 'aten.detach.default',
    })
    root = lambda t: alias_root.get(id(t), id(t))

    def mark(tbl, oid, val, *keep):
        tbl[oid] = val
        keepalive.extend(keep)

    def prop(aid, oid, out, tables):
        for tbl in tables:
            if aid in tbl:
                mark(tbl, oid, tbl[aid], out)

    class _RoPEInspector(TorchDispatchMode):
        def _handle_slice(self, t0, args, oid, out):
            dim = args[1] if len(args) > 1 else 0
            start = args[2] if len(args) > 2 else None
            end = args[3] if len(args) > 3 else None
            step = args[4] if len(args) > 4 else 1
            width = t0.shape[-1] if t0.ndim >= 1 else None
            if not (t0.ndim >= 1 and (dim % t0.ndim) == t0.ndim - 1 and step == 1 and type(width) is int and width % 2 == 0):
                return
            info = (root(t0), t0.dtype, width)
            if start in (0, None) and end == width // 2:
                mark(slice_first, oid, info, t0, out)
            elif start == width // 2 and (end is None or end >= width):
                mark(slice_second, oid, info, t0, out)

        def _handle_cat(self, args, kwargs, oid, out):
            parts = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim', 0)
            if not (isinstance(parts, (list, tuple)) and len(parts) == 2 and dim in (-1, out.ndim - 1)):
                return
            p0, p1 = id(parts[0]), id(parts[1])
            if p0 in neg_second and p1 in slice_first and neg_second[p0] == slice_first[p1]:
                mark(rotated_map, oid, slice_first[p1][:2], out)

        def _handle_mul(self, args, oid, out):
            a, b = args
            if isinstance(a, torch.Tensor) and type(b) in (int, float) and b == 1:
                prop(id(a), oid, out, (cos_origin, sin_origin))
            elif isinstance(b, torch.Tensor) and type(a) in (int, float) and a == 1:
                prop(id(b), oid, out, (cos_origin, sin_origin))
            elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                mark(mul_map, oid, ((id(a), root(a), a.dtype), (id(b), root(b), b.dtype), out.dtype), a, b, out)

        def _match_add_hit(self, lm, rm, out_dtype):
            for (la, lb, ldt), (ra, rb, rdt) in ((lm, rm), (rm, lm)):
                hit = next((
                    _classify_rope_dtypes((q_p[2], c_p[2], s_p[2], ldt, rdt, out_dtype))
                    for (q_p, c_p), (r_p, s_p) in product(((la, lb), (lb, la)), ((ra, rb), (rb, ra)))
                    if (ang := cos_origin.get(c_p[0])) is not None and ang == sin_origin.get(s_p[0])
                    and (rot := rotated_map.get(r_p[0])) is not None and rot[0] == q_p[1]
                ), None)
                if hit is not None:
                    return hit
            return None

        def _handle_add(self, args, out):
            lm = mul_map.get(id(args[0])) if isinstance(args[0], torch.Tensor) else None
            rm = mul_map.get(id(args[1])) if isinstance(args[1], torch.Tensor) else None
            if lm is None or rm is None:
                return
            hit = self._match_add_hit(lm, rm, out.dtype)
            if hit is None:
                return
            for _, p in active:
                rows = facts.setdefault(p, [])
                rows.append(hit)
                if target_paths is not None and len(rows) >= 2:
                    done_targets.add(p)
            if target_paths is not None and len(done_targets) == len(target_paths):
                raise _RoPEScanDone

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op = str(func)
            if (op == 'aten._grouped_mm.default' and len(args) >= 2 and isinstance(args[0], torch.Tensor)
                    and isinstance(args[1], torch.Tensor) and args[0].dtype == torch.float16 and args[0].device.type == 'cpu'):
                extra = {k: v for k, v in kwargs.items() if k != 'out_dtype'}
                return func(args[0].bfloat16(), args[1].bfloat16(), *args[2:], **extra).to(kwargs.get('out_dtype') or args[0].dtype)
            out = func(*args, **kwargs)
            if not isinstance(out, torch.Tensor):
                return out
            oid = id(out)
            t0 = args[0] if args and isinstance(args[0], torch.Tensor) else None
            tid = id(t0) if t0 is not None else None
            if op in ('aten.cos.default', 'aten.sin.default') and t0 is not None:
                mark(cos_origin if op == 'aten.cos.default' else sin_origin, oid, tid, t0, out)
            elif op in prop_ops and t0 is not None:
                if op in ('aten.alias.default', 'aten.detach.default'):
                    mark(alias_root, oid, root(t0), t0, out)
                prop(tid, oid, out, all_tables)
            elif op == 'aten.slice.Tensor' and t0 is not None:
                self._handle_slice(t0, args, oid, out)
            elif op == 'aten.neg.default' and tid in slice_second:
                mark(neg_second, oid, slice_second[tid], out)
            elif op == 'aten.cat.default' and args:
                self._handle_cat(args, kwargs, oid, out)
            elif op in ('aten.mul.Tensor', 'aten.mul.Scalar') and len(args) == 2 and not kwargs:
                self._handle_mul(args, oid, out)
            elif op == 'aten.add.Tensor' and len(args) == 2 and (not kwargs or kwargs == {'alpha': 1}):
                self._handle_add(args, out)
            return out

    try:
        with torch.no_grad(), disabled_autocast_regions(), unconditional_zero_padding(probe), _RoPEInspector():
            try:
                probe(sample)
            except _RoPEScanDone:
                pass
    finally:
        for h in hooks:
            h.remove()
        for mod, orig_fwd in saved_stubs:
            if orig_fwd is _ROPE_MISSING_FWD:
                mod.__dict__.pop('forward', None)
            else:
                mod.__dict__['forward'] = orig_fwd
    return _finalize_rope_facts(facts)


def _swap_module_tensors_to_fake(source, to_fake):
    saved = []
    for m in source.modules():
        slots = (
            (m._parameters, True, lambda _k, v: v is not None),
            (m._buffers, False, lambda _k, v: v is not None),
            (m.__dict__, False, lambda k, v: isinstance(v, torch.Tensor) and k not in m._parameters and k not in m._buffers),
        )
        for mapping, as_param, pred in slots:
            for n, t in list(mapping.items()):
                if pred(n, t):
                    saved.append((mapping, n, t))
                    mapping[n] = to_fake(t, as_param=as_param)
    return saved


def _cast_probe_half(probe):
    converted_fb = {}
    for m in probe.modules():
        for mapping, as_param in ((m._parameters, True), (m._buffers, False)):
            for n, t in mapping.items():
                if t is not None and t.is_floating_point() and t.dtype != torch.float16:
                    mapping[n] = converted_fb.setdefault(id(t), nn.Parameter(t.half(), requires_grad=False) if as_param else t.half())


def _rope_rounding(source, example, time, *, ep=None, rope_paths=None, passthrough_paths=None):
    from torch._subclasses.fake_tensor import FakeCopyMode, FakeTensorMode

    if ep is not None:
        fp_tensors = [
            t for m in source.modules() for t in (*m._parameters.values(), *m._buffers.values())
            if isinstance(t, torch.Tensor) and t.is_floating_point()
        ]
        if fp_tensors and all(t.dtype == torch.float16 for t in fp_tensors):
            return _scan_ep_rope_rounding(ep)
    target_paths = set(rope_paths) if rope_paths else None
    stub_paths = set(passthrough_paths) if passthrough_paths else set()
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    saved = []
    converted = {}

    def to_fake(t, *, as_param=False):
        fake_t = converted.get(id(t))
        if fake_t is None:
            ft = mode.from_tensor(t)
            ft = ft.half() if ft.is_floating_point() else ft
            fake_t = nn.Parameter(ft, requires_grad=False) if as_param else ft
            converted[id(t)] = fake_t
        return fake_t

    def _run_probe(mod):
        sample = mode.from_tensor(example)
        try:
            return _scan_eager_fake_rope_rounding(mod, sample, target_paths, stub_paths)
        except Exception:
            pass
        with torch.no_grad(), unconditional_zero_padding(mod):
            ep_fb = export_forward(mod, (sample,), dynamic_shapes=None, strict=False, _preserve_moe=True)
        return _scan_ep_rope_rounding(ep_fb)

    try:
        with mode:
            saved = _swap_module_tensors_to_fake(source, to_fake)
            return _run_probe(source)
    except Exception:
        pass
    finally:
        for mapping, n, orig in reversed(saved):
            mapping[n] = orig
    with FakeCopyMode(mode):
        probe = copy.deepcopy(source, dict(converted))
    with mode:
        _cast_probe_half(probe)
        return _run_probe(probe)
