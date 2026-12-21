"""Program CUDA decode graph capture, init, materialization, and execution delegate."""
from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from typing import Any

import torch

from infergen.compiler.program.banks import _LazyStaticBank, _LazyStaticStates
from infergen.compiler.program.cuda_codegen import _compile_cuda_decode_executor
from infergen.compiler.program.fusions import _sync_parallel_linears


@dataclass(frozen=True)
class CudaGraphCaptureSpec:
    spec: dict[str, Any]
    run_fn: Any
    compiled_active: bool
    key: Any
    owned: torch.Tensor
    position: int
    write_idxs: list[int] | tuple[int, ...]
    kv_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...]
    rings_in: list[torch.Tensor] | tuple[torch.Tensor, ...]
    gd_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...]
    gd_fast_entries: list[Any] | tuple[Any, ...]
    fixed_in: list[torch.Tensor] | tuple[torch.Tensor, ...] = ()
    dkv_bufs: list[torch.Tensor] | tuple[torch.Tensor, ...] = ()
    static_x: torch.Tensor | None = None
    static_pos: torch.Tensor | None = None
    static_rings_in: list[torch.Tensor] | None = None
    static_fixed_in: list[torch.Tensor] | None = None
    warmup: bool = True
    restore_gd: bool = False


class ProgramCudaDecoder:
    """Composed static-shape B=1 CUDA-graph decode manager for Program."""

    def __init__(self, program: Any) -> None:
        self.p = program

    def disable(self) -> None:
        p = self.p
        self.materialize_cg_fast()
        p._cuda_decode_enabled = False
        p._cuda_decode_graph = None

    def materialize_cg_fast(self) -> None:
        p = self.p
        fast = p._cg_fast
        if fast is None:
            return
        p._cg_fast = None
        lbank, lstates = fast['bank'], fast['states']
        lbank._cg_active = False
        lstates._cg_active = False
        steps, cg, spec, base_wis = fast['steps'], fast['cg'], fast['spec'], fast['base_wis']
        for i, (fname, faxis, wlim, buf, _ax_s, _off, _cap) in enumerate(cg['kv_fast']):
            buf_len = base_wis[i] + steps + 1
            if wlim is None:
                dict.__setitem__(lbank, fname, buf.narrow(faxis, 0, buf_len))
            else:
                kept = wlim if buf_len > wlim else buf_len
                dict.__setitem__(lbank, fname, buf.narrow(faxis, buf_len - kept, kept))
        res_tuple = cg['out']
        n_rings, n_fixed = len(spec['ring_specs']), len(spec['fixed_state_meta'])
        for (fname, _faxis), n_val in zip(spec['newest_specs'], res_tuple[3 + n_rings + n_fixed:]):
            dict.__setitem__(lbank, fname, n_val.clone(memory_format=torch.contiguous_format))
        for h_name, base_len in zip(spec['history_nodes'], fast['base_hist_lens']):
            dict.__setitem__(lstates, h_name, {'length': base_len + steps + 1})
        for gd_name, gd_expected, _gd_ptrs in cg['gd_fast']:
            dict.__setitem__(lstates, gd_name, gd_expected)
        fixed_in = cg['fixed_in']
        for skey, is_tuple, s_start, s_cnt in spec['fixed_state_groups']:
            dict.__setitem__(lstates, skey, tuple(fixed_in[s_start + k].clone() for k in range(s_cnt)) if is_tuple else fixed_in[s_start].clone())
        last_pos = cg['last_pos']
        last_pos[0] = fast['pos'] - 1
        for i, bwi in enumerate(base_wis):
            last_pos[1 + i] = bwi + steps
        rings_ok = all(p.row_rings.get(b) is rv and r_in._version == rver for (b, rv, r_in, rver) in fast['ring_checks'])
        gd_ok = all(t._version == ver for t, ver in fast['gd_checks'])
        if (p.bank is lbank and p.states is lstates and p.position == fast['pos']
                and p.started and p.open_block is None and p._pool is None and rings_ok and gd_ok):
            p._state_binding = p._current_state_binding()
        else:
            p._state_binding = ('_cg_tampered',)

    @staticmethod
    def _cg_graph_key(kv_bufs, dkv_bufs, gd_bufs, x_tensor, compiled_active):
        shapes_sig = (tuple(b.shape for b in kv_bufs), tuple(b.shape for b in dkv_bufs),
                      tuple((t.shape, t.dtype) for t in gd_bufs), x_tensor.dtype, tuple(x_tensor.shape))
        return (tuple(b.data_ptr() for b in kv_bufs), tuple(b.data_ptr() for b in dkv_bufs),
                tuple(t.data_ptr() for t in gd_bufs), shapes_sig, compiled_active)

    @staticmethod
    def _assert_cg_finite(res_tuple):
        out_t, hist_ok_t, out_ok_t = res_tuple[0], res_tuple[1], res_tuple[2]
        torch._assert_async(hist_ok_t, 'history contraction result is outside the finite inference domain')
        if out_ok_t is not hist_ok_t:
            torch._assert_async(out_ok_t, 'Nonfinite original singleton output')
        return out_t

    def capture_cuda_graph(self, req: CudaGraphCaptureSpec):
        static_x = req.owned.detach().clone() if req.static_x is None else req.static_x
        last_pos = [req.position, *req.write_idxs]
        static_pos = torch.tensor(last_pos, dtype=torch.int64, device=req.owned.device) if req.static_pos is None else req.static_pos
        static_rings_in = [r.detach().clone().contiguous() for r in req.rings_in] if req.static_rings_in is None else req.static_rings_in
        static_fixed_in = [t.detach().clone().contiguous() for t in req.fixed_in] if req.static_fixed_in is None else req.static_fixed_in
        gd_backup = [t.clone() for t in req.gd_bufs] if (req.restore_gd and req.gd_bufs) else None

        def _restore_gd():
            if gd_backup is not None:
                for t, bak in zip(req.gd_bufs, gd_backup):
                    t.copy_(bak)

        try:
            s = torch.cuda.Stream(device=req.owned.device)
            if req.warmup:
                s.wait_stream(torch.cuda.current_stream(req.owned.device))
                with torch.cuda.stream(s):
                    req.run_fn(static_x, static_pos, *req.kv_bufs, *req.dkv_bufs, *static_rings_in, *req.gd_bufs, *static_fixed_in)
                torch.cuda.current_stream(req.owned.device).wait_stream(s)
                _restore_gd()
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize(req.owned.device)
            with torch.cuda.graph(g, stream=s):
                static_out = req.run_fn(static_x, static_pos, *req.kv_bufs, *req.dkv_bufs, *static_rings_in, *req.gd_bufs, *static_fixed_in)
        finally:
            _restore_gd()
        return {
            'key': req.key, 'compiled': req.compiled_active, 'x_dtype': req.owned.dtype, 'x_shape': req.owned.shape,
            'graph': g, 'x': static_x, 'last_pos': last_pos, 'pos': static_pos, 'write_idxs': list(req.write_idxs),
            'kv_fast': tuple((fn, ax, wl, b, b.stride(ax), b.storage_offset(), b.shape[ax]) for (fn, ax, wl), b in zip(req.spec['kv_specs'], req.kv_bufs)),
            'dkv_bufs': list(req.dkv_bufs), 'gd_fast': tuple(req.gd_fast_entries), 'rings_in': static_rings_in,
            'ring_views': [[r_in.narrow(b_ax, i, 1) for i in range(span)] for (_, b_ax, span), r_in in zip(req.spec['ring_specs'], static_rings_in)],
            'fixed_in': static_fixed_in, 'out': static_out,
        }

    def init_cuda_decode(self, warmup_x=None) -> None:
        """Eagerly compile the static CUDA decode executor, Inductor graph, and initial CUDAGraph at synthesis time."""
        p = self.p
        if len(p.schedule) > 2000:
            sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
        p._cuda_decode_init_error = None
        spec = _compile_cuda_decode_executor(p)
        p._cuda_decode_box[0] = spec
        if (spec is None
                or (not spec['kv_specs'] and not spec['ring_specs'] and not spec['gd_specs'] and not spec['fixed_state_meta'])
                or os.environ.get('INFERGEN_DISABLE_CUDA_DECODE_GRAPH') == '1'):
            return
        _sync_parallel_linears(p._parallel_linear_sync)
        kv_specs, derived_kv_specs = spec['kv_specs'], spec['derived_kv_specs']
        p._bank_bufs, p._dkv_bufs = {}, {}
        kv_bufs, dkv_bufs, gd_bufs, gd_fast_entries = [], [], [], []
        with torch.inference_mode(False), torch.no_grad():
            for (fname, faxis, wlim), (base_sh, dt, dev) in zip(kv_specs, spec['kv_meta']):
                cap = p._deposit_mgr.initial_kv_cap(wlim, kv_meta=spec['kv_meta'])
                buf = torch.zeros([cap if i == faxis else s for i, s in enumerate(base_sh)], dtype=dt, device=dev)
                p._bank_bufs[fname] = buf
                kv_bufs.append(buf)
            for dkey, ref_ki, _ak, _dk, _lk, subpos, _wl, _ifn, _sfn, bsh, dt, dev in derived_kv_specs:
                ref_cap, dkv_ax = kv_bufs[ref_ki].shape[kv_specs[ref_ki][1]], len(bsh) - 2
                dbuf = torch.zeros([ref_cap * subpos if i == dkv_ax else s for i, s in enumerate(bsh)], dtype=dt, device=dev)
                p._dkv_bufs[dkey] = dbuf
                dkv_bufs.append(dbuf)
            static_rings_in = [torch.zeros(sh, dtype=dt, device=dev).contiguous() for sh, dt, dev in spec['ring_meta']]
            for gd_name, st_metas in spec['gd_meta']:
                st_tup = tuple(torch.zeros(sh, dtype=dt, device=dev).contiguous() for sh, dt, dev in st_metas)
                gd_bufs.extend(st_tup)
                gd_fast_entries.append((gd_name, st_tup, tuple(t.data_ptr() for t in st_tup)))
            static_fixed_in = [torch.zeros(sh, dtype=dt, device=dev).contiguous() for sh, dt, dev in spec['fixed_state_meta']]
            if warmup_x is not None and isinstance(warmup_x, torch.Tensor) and warmup_x.device == p.input_device and warmup_x.dtype == p.input_dtype:
                static_x = warmup_x.detach()[:1].contiguous().clone()
            else:
                static_x = torch.zeros((1, *p.input_shape), dtype=p.input_dtype, device=p.input_device)
            init_pos = max(0, max((-off for _, off in spec['bound_checks']), default=0))
            static_pos = torch.tensor([init_pos, *([0] * len(kv_specs))], dtype=torch.int64, device=p.input_device)
            run_fn, compiled_active = spec['fn'], False
            if not torch.are_deterministic_algorithms_enabled():
                try:
                    c_fn = torch.compile(spec['fn'], dynamic=None, options={'triton.cudagraphs': False})
                    for buf, (_, faxis, _) in zip(kv_bufs, kv_specs):
                        if buf.shape[faxis] >= 2:
                            torch._dynamo.mark_dynamic(buf, faxis)
                    for dbuf, dspec in zip(dkv_bufs, derived_kv_specs):
                        dkv_ax = len(dspec[9]) - 2
                        if dbuf.shape[dkv_ax] >= 2:
                            torch._dynamo.mark_dynamic(dbuf, dkv_ax)
                    c_fn(static_x, static_pos, *kv_bufs, *dkv_bufs, *static_rings_in, *gd_bufs, *static_fixed_in)
                    p._cuda_decode_box[1], run_fn, compiled_active = c_fn, c_fn, True
                except Exception as exc:
                    p._cuda_decode_init_error = ('compile', repr(exc))
                    p._cuda_decode_box[1] = False
                    spec['fn'](static_x, static_pos, *kv_bufs, *dkv_bufs, *static_rings_in, *gd_bufs, *static_fixed_in)
            else:
                spec['fn'](static_x, static_pos, *kv_bufs, *dkv_bufs, *static_rings_in, *gd_bufs, *static_fixed_in)
            key = self._cg_graph_key(kv_bufs, dkv_bufs, gd_bufs, static_x, compiled_active)
            try:
                cg = self.capture_cuda_graph(CudaGraphCaptureSpec(
                    spec=spec, run_fn=run_fn, compiled_active=compiled_active, key=key, owned=static_x,
                    position=init_pos, write_idxs=[0] * len(kv_specs), kv_bufs=kv_bufs,
                    rings_in=static_rings_in, gd_bufs=gd_bufs, gd_fast_entries=gd_fast_entries,
                    fixed_in=static_fixed_in, dkv_bufs=dkv_bufs, static_x=static_x, static_pos=static_pos,
                    static_rings_in=static_rings_in, static_fixed_in=static_fixed_in, warmup=True, restore_gd=False,
                ))
                cg['last_pos'][0] = -999
                p._cuda_decode_graph = cg
            except Exception as exc:
                p._cuda_decode_init_error = ('capture', repr(exc))
                p._cuda_decode_graph = None
            torch.cuda.synchronize(p.input_device)

    @staticmethod
    def _sync_derived_kv(spec, bank, dkv_bufs, write_idxs) -> bool:
        kv_specs = spec['kv_specs']
        for (_dk, ref_ki, all_kis, _di, _li, subpos, _wl, init_fn, _sfn, bsh, _dt, _dev), dbuf in zip(spec['derived_kv_specs'], dkv_bufs):
            src_prevs = [bank.get(kv_specs[ki][0]) for ki in all_kis]
            if any(prev is None for prev in src_prevs):
                return False
            old_n = src_prevs[0].shape[kv_specs[all_kis[0]][1]]
            if any(prev.shape[kv_specs[ki][1]] != old_n for prev, ki in zip(src_prevs, all_kis)):
                return False
            start_s, dkv_ax = write_idxs[ref_ki] - old_n, len(bsh) - 2
            if start_s < 0 or (start_s + old_n) * subpos > dbuf.shape[dkv_ax]:
                return False
            init_val = init_fn(*src_prevs)
            if init_val.shape[dkv_ax] != old_n * subpos:
                return False
            dbuf.narrow(dkv_ax, start_s * subpos, old_n * subpos).copy_(init_val)
        return True

    def _make_cg_pending(self, spec, cg_cur, write_idxs_cur, ring_outs_cur, fixed_outs_cur, position, states, bank) -> None:
        p = self.p
        ring_specs, kv_specs, fixed_groups = spec['ring_specs'], spec['kv_specs'], spec['fixed_state_groups']
        ring_checks = []
        for ridx, ((base_name, _b_axis, _span), r_out) in enumerate(zip(ring_specs, ring_outs_cur)):
            r_in = cg_cur['rings_in'][ridx]
            r_in.copy_(r_out)
            rv = cg_cur['ring_views'][ridx]
            p.row_rings[base_name] = rv
            ring_checks.append((base_name, rv, r_in, r_in._version))
        for f_in, f_out in zip(cg_cur['fixed_in'], fixed_outs_cur):
            f_in.copy_(f_out)
        gd_checks = [(t, t._version) for (_nm, tup, _ptrs) in cg_cur['gd_fast'] for t in tup]
        managed_bank = {fname for fname, *_ in kv_specs} | {fname for fname, _ in spec['newest_specs']}
        managed_states = set(spec['history_nodes']) | {skey for skey, *_ in fixed_groups} | {gd_name for gd_name, _ in spec['gd_specs']}
        lbank = _LazyStaticBank(p, ((k, v) for k, v in bank.items() if k not in managed_bank))
        lstates = _LazyStaticStates(p, ((k, v) for k, v in states.items() if k not in managed_states))
        min_rem = min((buf_cap - (wi + 1) for (_, _, _, _, _, _, buf_cap), wi in zip(cg_cur['kv_fast'], write_idxs_cur)), default=10**9)
        bound_max = min((lim - off for lim, off in spec['bound_checks']), default=p.position_limit)
        p._cg_pending = {
            'cg': cg_cur, 'spec': spec, 'bank': lbank, 'states': lstates, 'pos': position + 1,
            'limit': min(p.position_limit, bound_max, position + 1 + max(0, min_rem)), 'steps': 0,
            'base_wis': list(write_idxs_cur), 'base_hist_lens': [states[h]['length'] for h in spec['history_nodes']],
            'ring_checks': ring_checks, 'gd_checks': gd_checks,
            'n_rings': len(ring_specs), 'n_fixed': len(spec['fixed_state_meta']),
        }

    def _replay_cg_inputs(self, cg, owned, position, write_idxs, ring_specs, cur_fixed_vals, *, ptr_check: bool = False):
        cg['x'].copy_(owned)
        last_pos = cg['last_pos']
        if position == last_pos[0] + 1 and all(wi == last_pos[1 + i] + 1 for i, wi in enumerate(write_idxs)):
            cg['pos'].add_(1)
            last_pos[0] = position
            for i, wi in enumerate(write_idxs):
                last_pos[1 + i] = wi
        else:
            last_pos[0] = position
            for i, wi in enumerate(write_idxs):
                last_pos[1 + i] = wi
            cg['pos'].copy_(torch.tensor(last_pos, dtype=torch.int64))
        for ridx, (base_name, b_axis, _span) in enumerate(ring_specs):
            ring, r_in = self.p.row_rings[base_name], cg['rings_in'][ridx]
            needs_copy = (ring[0].untyped_storage().data_ptr() != r_in.untyped_storage().data_ptr() if ptr_check else ring[0]._base is not r_in)
            if needs_copy:
                r_in.copy_(torch.cat(ring, dim=b_axis))
        for f_in, f_val in zip(cg['fixed_in'], cur_fixed_vals):
            if f_val.data_ptr() != f_in.data_ptr():
                f_in.copy_(f_val)
        cg['graph'].replay()
        return cg['out']

    def _try_steady_state_replay(self, spec, cg, owned, position, states, bank, cur_fixed_vals):
        write_idxs = cg['write_idxs']
        for i, (fname, faxis, wlim, buf, ax_stride, buf_off, buf_cap) in enumerate(cg['kv_fast']):
            previous = bank.get(fname)
            if previous is None or previous._base is not buf:
                return None
            old_n = previous.shape[faxis]
            s = (previous.storage_offset() - buf_off) // ax_stride
            wi = s + old_n
            if wi >= buf_cap or (s != 0 and (wlim is None or old_n < wlim)):
                return None
            write_idxs[i] = wi
        if any(write_idxs[ki] != write_idxs[vi] for ki, vi in spec['kv_pairs']):
            return None
        if spec['derived_kv_specs'] and not self._sync_derived_kv(spec, bank, cg['dkv_bufs'], write_idxs):
            return None
        if cg['gd_fast']:
            gd_rebind = []
            for gd_name, gd_expected, gd_ptrs in cg['gd_fast']:
                cur_st = states.get(gd_name)
                if type(cur_st) is not tuple or len(cur_st) != len(gd_expected):
                    return None
                if any(a is not b or a.data_ptr() != ptr for a, b, ptr in zip(cur_st, gd_expected, gd_ptrs)):
                    if all(isinstance(a, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                           for a, b in zip(cur_st, gd_expected)):
                        gd_rebind.append((gd_name, cur_st, gd_expected))
                    else:
                        return None
            for gd_name, cur_st, gd_expected in gd_rebind:
                for a, b in zip(cur_st, gd_expected):
                    b.copy_(a)
                states[gd_name] = gd_expected
        res_tuple = self._replay_cg_inputs(cg, owned, position, write_idxs, spec['ring_specs'], cur_fixed_vals, ptr_check=False)
        out_t = self._assert_cg_finite(res_tuple)
        n_rings, n_fixed = len(spec['ring_specs']), len(spec['fixed_state_meta'])
        self._make_cg_pending(spec, cg, write_idxs, res_tuple[3:3 + n_rings], res_tuple[3 + n_rings:3 + n_rings + n_fixed], position, states, bank)
        return out_t.clone()

    def _prepare_kv_and_state_bufs(self, spec, states, bank):
        p = self.p
        if p._bank_bufs is None:
            p._bank_bufs = {}
        if p._dkv_bufs is None:
            p._dkv_bufs = {}
        kv_specs = spec['kv_specs']
        kv_bufs, write_idxs = [], []
        compat = p._deposit_mgr.compat_kv_buf
        for fname, faxis, wlim in kv_specs:
            previous = bank.get(fname)
            if previous is None:
                return None
            old_n, buf, start_idx = previous.shape[faxis], p._bank_bufs.get(fname), -1
            if (compat(buf, previous, faxis)
                    and previous.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr() and previous.stride() == buf.stride()):
                ax_stride, off_diff = buf.stride(faxis), previous.storage_offset() - buf.storage_offset()
                if ax_stride > 0 and off_diff >= 0 and off_diff % ax_stride == 0:
                    s = off_diff // ax_stride
                    if s + old_n <= buf.shape[faxis] and (s == 0 or (wlim is not None and old_n >= wlim)):
                        start_idx = s
            write_idx = start_idx + old_n if start_idx >= 0 else -1
            if start_idx < 0 or write_idx >= buf.shape[faxis]:
                if wlim is not None and compat(buf, previous, faxis, old_n + 1):
                    buf.narrow(faxis, 0, old_n).copy_(previous.clone(memory_format=torch.contiguous_format))
                else:
                    if wlim is not None:
                        cap = max(wlim + 512, wlim * 2, 4096)
                        if p.max_length is not None and p.max_length >= old_n + 1:
                            cap = min(cap, max(p.max_length, old_n + 1))
                    else:
                        cap = p._deposit_mgr.cuda_kv_bucket(old_n + 256, old_n + 1, p.max_length)
                    shape = list(previous.shape)
                    shape[faxis] = cap
                    buf = torch.empty(shape, dtype=previous.dtype, device=previous.device)
                    buf.narrow(faxis, 0, old_n).copy_(previous)
                    p._bank_bufs[fname] = buf
                new_prev = buf.narrow(faxis, 0, old_n)
                if p.bank.get(fname) is previous:
                    p.bank[fname] = new_prev
                bank[fname] = new_prev
                write_idx = old_n
            kv_bufs.append(buf)
            write_idxs.append(write_idx)

        for ki, vi in spec['kv_pairs']:
            if write_idxs[ki] != write_idxs[vi]:
                for idx in (ki, vi):
                    fname, faxis, _ = kv_specs[idx]
                    previous = bank[fname]
                    old_n, buf = previous.shape[faxis], kv_bufs[idx]
                    buf.narrow(faxis, 0, old_n).copy_(previous.clone(memory_format=torch.contiguous_format))
                    new_prev = buf.narrow(faxis, 0, old_n)
                    if p.bank.get(fname) is previous:
                        p.bank[fname] = new_prev
                    bank[fname] = new_prev
                    write_idxs[idx] = old_n
                if write_idxs[ki] != write_idxs[vi]:
                    return None

        gd_bufs, gd_fast_entries = [], []
        for gd_name, n_st in spec['gd_specs']:
            st_val = states.get(gd_name)
            if not (isinstance(st_val, tuple) and len(st_val) == n_st and all(isinstance(t, torch.Tensor) and t.is_cuda for t in st_val)):
                return None
            if not all(t.is_contiguous() for t in st_val):
                st_val = tuple(t if t.is_contiguous() else t.contiguous() for t in st_val)
                states[gd_name] = st_val
            gd_bufs.extend(st_val)
            gd_fast_entries.append((gd_name, st_val, tuple(t.data_ptr() for t in st_val)))

        dkv_bufs = []
        for dkey, ref_ki, _ak, _dk, _lk, subpos, _wl, _ifn, _sfn, bsh, dt, dev in spec['derived_kv_specs']:
            ref_cap, dkv_ax = kv_bufs[ref_ki].shape[kv_specs[ref_ki][1]], len(bsh) - 2
            want_sh = tuple(ref_cap * subpos if i == dkv_ax else s for i, s in enumerate(bsh))
            dbuf = p._dkv_bufs.get(dkey)
            if dbuf is None or not dbuf.is_contiguous() or tuple(dbuf.shape) != want_sh or dbuf.dtype != dt or dbuf.device != dev:
                dbuf = torch.empty(want_sh, dtype=dt, device=dev)
                p._dkv_bufs[dkey] = dbuf
            dkv_bufs.append(dbuf)
        if spec['derived_kv_specs'] and not self._sync_derived_kv(spec, bank, dkv_bufs, write_idxs):
            return None
        return kv_bufs, write_idxs, gd_bufs, gd_fast_entries, dkv_bufs

    def run_cuda_decode_graph(self, owned, position, states, bank):
        p = self.p
        if not p._cuda_decode_enabled or p._pool is not None or not owned.is_cuda or not p.started or p.region.terminal_output:
            return None
        spec = p._cuda_decode_box[0] if p._cuda_decode_box is not None else None
        if spec is None or (not spec['kv_specs'] and not spec['ring_specs'] and not spec['gd_specs'] and not spec['fixed_state_meta']):
            return None
        if any(position + off < 0 or position + off >= lim for lim, off in spec['bound_checks']):
            return None
        if any(len(p.row_rings.get(base_name, ())) < span for base_name, _, span in spec['ring_specs']):
            return None
        cur_fixed_vals = []
        for skey, is_tuple, s_start, s_cnt in spec['fixed_state_groups']:
            sv = states.get(skey)
            if sv is None:
                return None
            parts = sv if is_tuple else (sv,)
            if len(parts) != s_cnt:
                return None
            for k_i, t in enumerate(parts):
                sh, dt, dev = spec['fixed_state_meta'][s_start + k_i]
                if not isinstance(t, torch.Tensor) or tuple(t.shape) != sh or t.dtype != dt or t.device != dev:
                    return None
                cur_fixed_vals.append(t)

        p._cuda_decode_hits += 1
        compiled_fn = p._cuda_decode_box[1]
        compiled_active = callable(compiled_fn) and not torch.are_deterministic_algorithms_enabled()
        cg = p._cuda_decode_graph
        if (cg is not None and cg['compiled'] == compiled_active
                and cg['x_dtype'] == owned.dtype and cg['x_shape'] == owned.shape
                and len(cg.get('dkv_bufs', ())) == len(spec['derived_kv_specs'])):
            if (fast_out := self._try_steady_state_replay(spec, cg, owned, position, states, bank, cur_fixed_vals)) is not None:
                return fast_out

        if (prepared := self._prepare_kv_and_state_bufs(spec, states, bank)) is None:
            return None
        kv_bufs, write_idxs, gd_bufs, gd_fast_entries, dkv_bufs = prepared
        key = self._cg_graph_key(kv_bufs, dkv_bufs, gd_bufs, owned, compiled_active)
        run_fn = compiled_fn if compiled_active else spec['fn']

        if cg is not None and cg['key'] == key:
            res_tuple = self._replay_cg_inputs(cg, owned, position, write_idxs, spec['ring_specs'], cur_fixed_vals, ptr_check=True)
            used_graph = True
        else:
            p._cuda_decode_graph = None
            rings_in = [torch.cat(p.row_rings[base_name], dim=b_axis).contiguous() for base_name, b_axis, _ in spec['ring_specs']]
            try:
                cg = self.capture_cuda_graph(CudaGraphCaptureSpec(
                    spec=spec, run_fn=run_fn, compiled_active=compiled_active, key=key, owned=owned,
                    position=position, write_idxs=write_idxs, kv_bufs=kv_bufs, rings_in=rings_in,
                    gd_bufs=gd_bufs, gd_fast_entries=gd_fast_entries, fixed_in=cur_fixed_vals,
                    dkv_bufs=dkv_bufs, warmup=True, restore_gd=True,
                ))
                cg['graph'].replay()
                p._cuda_decode_graph = cg
                res_tuple, used_graph = cg['out'], True
            except Exception:
                pos_t = torch.tensor([position, *write_idxs], dtype=torch.int64, device=owned.device)
                res_tuple = run_fn(owned, pos_t, *kv_bufs, *dkv_bufs, *rings_in, *gd_bufs, *cur_fixed_vals)
                used_graph = False

        out_t = self._assert_cg_finite(res_tuple)
        n_rings, n_fixed = len(spec['ring_specs']), len(spec['fixed_state_meta'])
        ring_outs, fixed_outs, newest_outs = res_tuple[3:3 + n_rings], res_tuple[3 + n_rings:3 + n_rings + n_fixed], res_tuple[3 + n_rings + n_fixed:]
        if used_graph:
            self._make_cg_pending(spec, p._cuda_decode_graph, write_idxs, ring_outs, fixed_outs, position, states, bank)
            return out_t.clone()

        for (fname, faxis, wlim), buf, wi in zip(spec['kv_specs'], kv_bufs, write_idxs):
            buf_len = wi + 1
            bank[fname] = buf.narrow(faxis, 0, buf_len) if wlim is None else buf.narrow(faxis, buf_len - min(wlim, buf_len), min(wlim, buf_len))
        for h_name in spec['history_nodes']:
            states[h_name] = {'length': states[h_name]['length'] + 1}
        for (base_name, b_axis, span), r_out in zip(spec['ring_specs'], ring_outs):
            p.row_rings[base_name] = [r_out.narrow(b_axis, i, 1).clone() for i in range(span)]
        for skey, is_tuple, s_start, s_cnt in spec['fixed_state_groups']:
            states[skey] = tuple(fixed_outs[s_start + k].clone() for k in range(s_cnt)) if is_tuple else fixed_outs[s_start].clone()
        for (fname, _faxis), n_val in zip(spec['newest_specs'], newest_outs):
            bank[fname] = n_val.clone(memory_format=torch.contiguous_format)
        return out_t
