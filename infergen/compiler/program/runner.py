"""Compiled step runner, state matching, ring stamping, and static B=1 source row."""

import torch

from infergen.compiler.history import FiniteDomainError
from infergen.compiler.capture.loops import scan_body
from infergen.compiler.region import map_tree

from infergen.compiler.program.context import _ORIG_BINDING
from infergen.compiler.program.fast_codegen import _compile_pure_step

class _CompiledStepRunner:
    def __init__(self, decode_fn, prefill_fn, fallback, meta):
        self.decode_fn, self.prefill_fn, self.fallback = decode_fn, prefill_fn, fallback
        (self.hist_names, self.prefix_specs, self.window_specs,
         self.newest_names, self.ring_in_specs, self.ring_out_specs, self.bound_checks) = meta

    def _prepare_prefix_args(self, owner, bank, bufs, pos, new_len):
        p_args = []
        for fname, faxis, shape_tmpl, dtype, device in self.prefix_specs:
            buf = bufs.get(fname)
            prev = bank.get(fname)
            if not (buf is not None and buf.shape[faxis] >= new_len and buf.dtype == dtype and buf.device == device
                    and (pos == 0 or (prev is not None and prev._base is buf and prev.shape[faxis] == pos))):
                cap = max(64, 1 << new_len.bit_length())
                if owner.max_length is not None and owner.max_length >= new_len:
                    cap = min(cap, owner.max_length)
                sh = [cap if i == faxis else s for i, s in enumerate(shape_tmpl)]
                buf = torch.empty(sh, dtype=dtype, device=device)
                if pos > 0 and prev is not None:
                    buf.narrow(faxis, 0, pos).copy_(prev)
                    if owner.bank.get(fname) is prev:
                        owner.bank[fname] = buf.narrow(faxis, 0, pos)
                torch._dynamo.mark_dynamic(buf, faxis)
                bufs[fname] = buf
            p_args.append(buf)
        return p_args

    def _prepare_window_args(self, owner, bank, bufs, B, new_len):
        w_args = []
        w_offs = []
        w_keeps = []
        for fname, faxis, wlim, shape_tmpl, dtype, device in self.window_specs:
            keep = new_len if new_len <= wlim + B - 1 else wlim + B - 1
            buf = bufs.get(fname)
            prev = bank.get(fname)
            old_n = 0 if prev is None else prev.shape[faxis]
            write_off = None
            if (buf is not None and prev is not None and prev._base is buf and buf.dtype == dtype
                    and buf.device == device and prev.stride() == buf.stride() and (st_ax := buf.stride(faxis)) > 0):
                old_head = prev.storage_offset() // st_ax
                old_end = old_head + old_n
                if old_end + B <= buf.shape[faxis]:
                    write_off = old_end
                elif buf.shape[faxis] >= max(2 * (wlim + B), keep) and old_head >= keep:
                    live = keep - B
                    if live > 0:
                        buf.narrow(faxis, 0, live).copy_(prev.narrow(faxis, old_n - live, live))
                    write_off = live
            if write_off is None:
                cap = max(2 * (wlim + B), 256)
                if owner.max_length is not None and owner.max_length >= keep:
                    cap = min(cap, max(owner.max_length, keep))
                sh = [cap if i == faxis else s for i, s in enumerate(shape_tmpl)]
                buf = torch.empty(sh, dtype=dtype, device=device)
                live = max(0, min(old_n, keep - B))
                if live > 0 and prev is not None:
                    buf.narrow(faxis, 0, live).copy_(prev.narrow(faxis, old_n - live, live))
                torch._dynamo.mark_dynamic(buf, faxis)
                bufs[fname] = buf
                write_off = live
            w_args.append(buf)
            w_offs.append(write_off)
            w_keeps.append((fname, faxis, wlim, buf, write_off, keep))
        return w_args, w_offs, w_keeps

    def _prepare_ring_args(self, owner):
        r_args = []
        for base_name, b_axis, max_off, shape_tmpl, dtype, device, fill in self.ring_in_specs:
            ring = owner.row_rings[base_name]
            have = len(ring)
            if have >= max_off:
                r_t = ring[-1] if max_off == 1 else torch.cat(ring[-max_off:], dim=b_axis)
            else:
                need = max_off - have
                if fill is not None:
                    f = fill.to(device=device, dtype=dtype)
                    pad = f.expand(*[need if i == b_axis else s for i, s in enumerate(f.shape)]) if need > 1 else f
                else:
                    pad = torch.zeros([need if i == b_axis else s for i, s in enumerate(shape_tmpl)], dtype=dtype, device=device)
                r_t = pad if have == 0 else torch.cat((pad, *ring), dim=b_axis)
            r_args.append(r_t)
        return r_args

    def _commit_step_outputs(self, owner, states, bank, res, B, new_len, p_args, w_keeps):
        hist_ok = res[1]
        if hist_ok is not None:
            if hist_ok.is_cuda:
                torch._assert_async(hist_ok, 'history contraction result is outside the finite inference domain')
            elif not bool(hist_ok):
                raise FiniteDomainError('history contraction result is outside the finite inference domain')
        for hn in self.hist_names:
            states[hn] = {'length': new_len}
        for (fname, faxis, *_), buf in zip(self.prefix_specs, p_args):
            bank[fname] = buf.narrow(faxis, 0, new_len)
        for fname, faxis, wlim, buf, write_off, keep in w_keeps:
            if B > 1 and new_len > wlim:
                bank[fname] = buf.narrow(faxis, write_off + B - wlim, wlim)
            else:
                bank[fname] = buf.narrow(faxis, write_off + B - keep, keep)
        idx = 2
        for fname in self.newest_names:
            bank[fname] = res[idx]
            idx += 1
        for base_name, b_axis, span in self.ring_out_specs:
            tail = res[idx]
            idx += 1
            ring = owner.row_rings[base_name]
            take = tail.shape[b_axis]
            if take >= span:
                ring.clear()
            elif len(ring) + take > span:
                del ring[:len(ring) + take - span]
            for r_i in range(take):
                ring.append(tail.narrow(b_axis, r_i, 1).detach().clone() if take > 1 else tail)

    def __call__(self, owner, x_chunk, pos, states, bank):
        B = x_chunk.shape[0]
        fn = self.decode_fn if B == 1 else self.prefill_fn
        if fn is None:
            return self.fallback(owner, x_chunk, pos, states, bank)
        for hn in self.hist_names:
            st = states.get(hn)
            if not (type(st) is dict and st.get('length') == pos):
                return self.fallback(owner, x_chunk, pos, states, bank)
        for lim, off in self.bound_checks:
            s = pos + off
            if s < 0 or s + B > lim:
                return self.fallback(owner, x_chunk, pos, states, bank)
        bufs = owner._bank_bufs
        if bufs is None:
            bufs = owner._bank_bufs = {}
        new_len = pos + B
        p_args = self._prepare_prefix_args(owner, bank, bufs, pos, new_len)
        w_args, w_offs, w_keeps = self._prepare_window_args(owner, bank, bufs, B, new_len)
        r_args = self._prepare_ring_args(owner)
        res = fn(x_chunk, pos, *p_args, *w_args, *w_offs, *r_args)
        self._commit_step_outputs(owner, states, bank, res, B, new_len, p_args, w_keeps)
        return res[0]


def _build_compiled_runner(program, fast_fn, supports_chunk, *, dynamic=True, backend='inductor', options=None):
    dec = _compile_pure_step(program, for_decode=True)
    if dec is None:
        return None
    dec_raw, *meta = dec
    compile_kw = dict(dynamic=dynamic, backend=backend)
    if options:
        compile_kw['options'] = options
    dec_compiled = torch.compile(dec_raw, **compile_kw)
    pref_compiled = None
    if supports_chunk:
        pref = _compile_pure_step(program, for_decode=False)
        if pref is not None:
            pref_compiled = torch.compile(pref[0], **compile_kw)
    return _CompiledStepRunner(dec_compiled, pref_compiled, fast_fn, tuple(meta))

_VERSION_ERR = 'Source and retained state tensors need version tracking; construct model sources outside torch.inference_mode'
_EMPTY_FROZENSET = frozenset()

def _tensor_ver(val):
    try:
        return val._version
    except RuntimeError as error:
        raise ValueError(_VERSION_ERR) from error

def _encode_states(states, pos=None, state_keys=None):
    if pos is not None and state_keys is not None and len(states) == len(state_keys):
        for n in state_keys:
            v = states.get(n)
            if not (type(v) is dict and len(v) == 1 and v.get('length') == pos):
                break
        else:
            return ('_all_len', state_keys, pos)
    return tuple((n, ('len', v['length']) if type(v) is dict and len(v) == 1 and 'length' in v else _ORIG_BINDING(v))
                 for n, v in states.items())

def _match_states(states, st_items):
    if type(st_items) is tuple and len(st_items) == 3 and st_items[0] == '_all_len':
        _, state_keys, pos = st_items
        if len(states) != len(state_keys):
            return False
        for n in state_keys:
            v = states.get(n)
            if not (type(v) is dict and len(v) == 1 and v.get('length') == pos):
                return False
        return True
    if len(states) != len(st_items):
        return False
    for name, expected in st_items:
        val = states.get(name)
        if val is None and name not in states:
            return False
        if type(expected) is tuple and len(expected) == 2 and expected[0] == 'len':
            if not (type(val) is dict and len(val) == 1 and val.get('length') == expected[1]):
                return False
        elif _ORIG_BINDING(val) != expected:
            return False
    return True

_STRIDED = torch.strided

def _tensor_stamp(val):
    s = val.layout == _STRIDED
    return (id(val), _tensor_ver(val), val.untyped_storage() if s else None, val.dtype, val.device,
            val.layout, val.shape, val.requires_grad, val.stride() if s else None, val.storage_offset() if s else None)

def _match_tensor_stamp(val, stamp):
    tid, ver, stor, dt, dev, lay, sh, rg, stride, off = stamp
    if (id(val) != tid or _tensor_ver(val) != ver or val.dtype != dt or val.device != dev
            or val.layout != lay or val.shape != sh or val.requires_grad != rg):
        return False
    return lay != _STRIDED or (val.untyped_storage() is stor and val.stride() == stride and val.storage_offset() == off)

def _stamp_bank_list(bank_items):
    return tuple((n, _tensor_stamp(val)) for n, val in bank_items)

def _match_bank_list(bank, bk_items):
    if len(bank) != len(bk_items):
        return False
    bank_get = bank.get
    return all((val := bank_get(n)) is not None and _match_tensor_stamp(val, st) for n, st in bk_items)

def _stamp_row_rings(row_rings):
    return tuple((b, tuple(_tensor_stamp(val) for val in r)) for b, r in row_rings.items()) if row_rings else ()

def _match_row_rings(row_rings, rr_items):
    if len(row_rings) != len(rr_items):
        return False
    rr_get = row_rings.get
    for b, stamps in rr_items:
        ring = rr_get(b)
        if ring is None or len(ring) != len(stamps) or not all(_match_tensor_stamp(val, st) for val, st in zip(ring, stamps)):
            return False
    return True

def _match_view_stamp(val, stamp):
    tid, stor, dt, dev, sh, stride, off = stamp
    return (id(val) == tid and val.untyped_storage() is stor and val.dtype == dt
            and val.device == dev and val.shape == sh and val.stride() == stride and val.storage_offset() == off)

class _LazyValues:
    __slots__ = ('_region', '_x', '_input_node', '_cache')

    def __init__(self, region, x, input_node):
        self._region, self._x, self._input_node, self._cache = region, x, input_node, {}

    def __getitem__(self, node):
        cache = self._cache
        if node in cache:
            return cache[node]
        stack = [(node, False)]
        while stack:
            cur, ready = stack.pop()
            if cur in cache:
                continue
            if cur.op == 'placeholder':
                cache[cur] = self._x if cur is self._input_node else self._region.parameters[cur.name]
            elif cur.op == 'get_attr' and any(scan_body(u) is not None for u in cur.users):
                cache[cur] = self._region.graph_module.get_submodule(cur.target)
            elif cur.op == 'call_function':
                if not ready:
                    stack.append((cur, True))
                    for parent in cur.all_input_nodes:
                        if parent not in cache:
                            stack.append((parent, False))
                else:
                    cache[cur] = cur.target(*map_tree(cur.args, cache.__getitem__), **map_tree(cur.kwargs, cache.__getitem__))
            else:
                raise KeyError(cur)
        return cache[node]


def _static_source_row_b1(base_val, ring_in, detail, span):
    from infergen.compiler.program.banks import _eval_padded_source_row
    axis, offsets = detail['axis'], detail.get('offsets')
    max_off = max(offsets) if offsets else detail['offset']
    padded = base_val if max_off == 0 else torch.cat((ring_in.narrow(axis, span - max_off, max_off), base_val), dim=axis)
    return _eval_padded_source_row(padded, detail, axis, 1, check_channel_axis=False)


