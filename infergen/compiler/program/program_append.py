"""Program executor compilation, token stepping, append, and pool attach delegate."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import sys
from time import perf_counter as _perf_counter
from typing import Any

import torch

from infergen.compiler.program.banks import _LazyPoolBank
from infergen.compiler.program.context import (
    DEFERRED,
    STEP_SYNC,
    StepContext,
    Unsupported,
    _CHUNK_PREFILL_SIZE,
    _CHUNK_PREFILL_SIZE_CUDA,
    _ORIG_BINDING,
    _ORIG_NUMERICAL_POLICY,
    _replay_layout,
)
from infergen.compiler.program.fast_codegen import _compile_fast_executor
from infergen.compiler.program.fusions import _sync_parallel_linears
from infergen.compiler.program.runner import _build_compiled_runner
from infergen.compiler.region import PARTITION, PROJECTION, binding, map_tree, numerical_policy, numerical_policy_stamp
from infergen.ir import state_rule


class ProgramAppendExecutor:
    """Composed token-stepping, compiled-executor, and pool-attachment delegate for Program."""

    def __init__(self, program: Any) -> None:
        self.p = program

    def get_fast_executor(self):
        p = self.p
        if not p._fast_exec_checked:
            p._fast_exec_checked = True
            p._fast_exec = _compile_fast_executor(p)
        return p._fast_exec

    def compile_executor(self, example=None, *, dynamic: bool = True, backend: str = 'inductor', options=None) -> bool:
        """Compile pure-tensor decode and chunked-prefill steps with torch.compile."""
        p = self.p
        if len(p.schedule) > 2000:
            sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
        fast_fn, supports_chunk = self.get_fast_executor()
        if fast_fn is None or p.block is not None or p._pool is not None:
            return False
        runner = _build_compiled_runner(p, fast_fn, supports_chunk, dynamic=dynamic, backend=backend, options=options)
        if runner is None:
            return False
        p._compiled_exec = runner
        if example is not None:
            tmp = p.clone()
            tmp.disable_cuda_decode_graph()
            tmp.reset()
            limit = p.position_limit
            with torch.inference_mode(False), torch.no_grad():
                n = example.shape[0]
                if supports_chunk and n >= 5 and limit >= 7:
                    tmp.append(example[:2], allow_unverified_numerics=True)
                    tmp.append(example[2:5], allow_unverified_numerics=True)
                    tmp.append(example[0:1], allow_unverified_numerics=True)
                    tmp.append(example[1:2], allow_unverified_numerics=True)
                elif supports_chunk and n >= 3 and limit >= 4:
                    tmp.append(example[:2], allow_unverified_numerics=True)
                    tmp.append(example[2:3], allow_unverified_numerics=True)
                    tmp.append(example[0:1], allow_unverified_numerics=True)
                elif limit >= 2:
                    tmp.append(example[:1], allow_unverified_numerics=True)
                    tmp.append(example[0:1], allow_unverified_numerics=True)
        return True

    def run_fast_tokens(self, fast_fn, supports_chunk, owned, position, states, bank, started, *, direct_single: bool = True):
        p = self.p
        _sync_parallel_linears(p._parallel_linear_sync)
        use_sgl, n_tokens = p._needs_singleton_step, owned.shape[0]
        exec_fn = (p._compiled_exec if (p._compiled_exec is not None and p._pool is None
                                        and type(p)._rollback_on_failure is type(p)._ORIG_ROLLBACK) else fast_fn)

        def _check_finite(t):
            if t.is_cuda:
                torch._assert_async(torch.isfinite(t).all(), 'Nonfinite original singleton output')
            elif not torch.isfinite(t).all().item():
                raise ArithmeticError('Nonfinite original singleton output')
            return t

        if direct_single and n_tokens == 1 and not p.region.terminal_output:
            if started and p._pool is None and owned.is_cuda:
                cg_out = p._cuda_decoder.run_cuda_decode_graph(owned, position, states, bank)
                if cg_out is not None:
                    return cg_out, True, position + 1
            res = exec_fn(p, owned, position, states, bank)
            return _check_finite(p.singleton(owned) if not started and use_sgl else res), True, position + 1
        if supports_chunk and n_tokens > 1:
            chunk_sz = _CHUNK_PREFILL_SIZE_CUDA if owned.is_cuda else _CHUNK_PREFILL_SIZE
            prev_target = getattr(p, '_prefill_target_len', None)
            p._prefill_target_len = position + n_tokens if owned.is_cuda and p._pool is None else None
            out_buf = None
            try:
                for start in range(0, n_tokens, chunk_sz):
                    sub = owned[start:start + chunk_sz]
                    res = exec_fn(p, sub, position, states, bank)
                    if not started and use_sgl:
                        res = torch.cat((p.singleton(sub[:1]), res[1:]), dim=0)
                    started, position = True, position + sub.shape[0]
                    if n_tokens <= chunk_sz:
                        return _check_finite(res), started, position
                    if out_buf is None:
                        out_buf = torch.empty((n_tokens, *res.shape[1:]), dtype=res.dtype, device=res.device)
                    out_buf[start:start + sub.shape[0]].copy_(res)
                    del res
            finally:
                p._prefill_target_len = prev_target
            return _check_finite(out_buf), started, position
        outputs = []
        for idx in range(n_tokens):
            tok = owned[idx:idx + 1]
            res = exec_fn(p, tok, position, states, bank)
            outputs.append(_check_finite(p.singleton(tok) if not started and use_sgl else res).squeeze(0).clone())
            started, position = True, position + 1
        return torch.stack(outputs), started, position

    def commit_append(self, states, started, policy, bank, position) -> None:
        p = self.p
        p.states, p.started, p.policy, p.bank, p.position = states, started, policy, bank, position
        p._state_binding = p._current_state_binding()

    def _try_cg_fast_step(self, fast, tokens, allow_unverified_numerics, timings, _np, _bind):
        p = self.p
        if not (allow_unverified_numerics and isinstance(tokens, torch.Tensor)
                and tokens.ndim == len(p.input_shape) + 1 and tokens.shape[0] == 1
                and tokens.dtype == p.input_dtype and tokens.device == p.input_device
                and tokens.layout == torch.strided and tuple(tokens.shape[1:]) == p.input_shape
                and not tokens.requires_grad
                and p.bank is fast['bank'] and fast['bank']._cg_active
                and p.states is fast['states'] and fast['states']._cg_active
                and p.position == fast['pos'] and p.position < fast['limit']
                and p._cuda_decode_graph is fast['cg'] and p._cuda_decode_enabled
                and p.started and p.open_block is None and p._pool is None
                and timings is None and p.canvas_rows is None and p.block is None
                and type(p)._rollback_on_failure is type(p)._ORIG_ROLLBACK and _bind is _ORIG_BINDING
                and _np is _ORIG_NUMERICAL_POLICY
                and p._policy_stamp is not None and numerical_policy_stamp() == p._policy_stamp
                and not torch.are_deterministic_algorithms_enabled()):
            return None
        if (tokens.is_floating_point() or tokens.is_complex()) and not torch.isfinite(tokens).all().item():
            raise ValueError('Nonfinite input outside the research numerical domain')
        ring_checks, gd_checks = fast['ring_checks'], fast['gd_checks']
        if not ((not ring_checks or all(p.row_rings.get(b) is rv and r_in._version == rver for (b, rv, r_in, rver) in ring_checks))
                and (not gd_checks or all(t._version == ver for t, ver in gd_checks))):
            return None
        _sync_parallel_linears(p._parallel_linear_sync)
        _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
        _cm_grad = torch.no_grad() if torch.is_grad_enabled() else nullcontext()
        with _cm_inf, _cm_grad:
            cg = fast['cg']
            cg['x'].copy_(tokens.detach() if tokens.is_contiguous() else tokens.detach().contiguous())
            cg['pos'].add_(1)
            cg['graph'].replay()
            res_tuple = cg['out']
            out_t, hist_ok_t, out_ok_t = res_tuple[0], res_tuple[1], res_tuple[2]
            torch._assert_async(hist_ok_t, 'history contraction result is outside the finite inference domain')
            if out_ok_t is not hist_ok_t:
                torch._assert_async(out_ok_t, 'Nonfinite original singleton output')
            n_rings, n_fixed = fast['n_rings'], fast['n_fixed']
            if n_rings:
                new_rc = []
                for (b, rv, r_in, _rver), r_out in zip(ring_checks, res_tuple[3:3 + n_rings]):
                    r_in.copy_(r_out)
                    new_rc.append((b, rv, r_in, r_in._version))
                fast['ring_checks'] = new_rc
            if n_fixed:
                for f_in, f_out in zip(cg['fixed_in'], res_tuple[3 + n_rings:3 + n_rings + n_fixed]):
                    f_in.copy_(f_out)
            fast['pos'] += 1
            fast['steps'] += 1
            p.position += 1
            p._cuda_decode_hits += 1
            if STEP_SYNC:
                torch.cuda.synchronize()
            return out_t.clone()

    def _run_fast_direct_append(self, tokens, fast_fn, supports_chunk, policy, fast_policy_ok, _np, _bind):
        p = self.p
        _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
        _cm_grad = torch.no_grad() if torch.is_grad_enabled() else nullcontext()
        is_pooled, saved_pos = p._pool is not None, p.position
        saved_rings = {b: list(r) for b, r in p.row_rings.items()} if p.row_rings else None
        uniform_pool = (is_pooled and type(p._state_binding) is tuple
                        and len(p._state_binding) == 11 and p._state_binding[0] == '_fast_pool_u')
        saved_written = None if (not is_pooled or uniform_pool) else dict(p._pool_written)
        saved_slots = None if (not is_pooled or uniform_pool) else {n: (g['rows'], p._pool_written[n] - g['rows']) for n, g in p._pool_slots.items()}
        _cm_tx = p._pool.transaction(p._pool_request, append_only=True) if is_pooled else nullcontext()
        try:
            with _cm_tx, _cm_inf, _cm_grad:
                p._state_binding, p._cg_pending = None, None
                owned = tokens.detach() if tokens.is_contiguous() else tokens.detach().contiguous()
                states = dict(p.states)
                bank = p.bank.copy() if isinstance(p.bank, _LazyPoolBank) else dict(p.bank)
                output, started, position = self.run_fast_tokens(
                    fast_fn, supports_chunk, owned, saved_pos, states, bank, p.started, direct_single=True)
                if not fast_policy_ok and policy != _np():
                    raise ValueError('Numerical execution context changed during append')
                pending, p._cg_pending = p._cg_pending, None
                if pending is not None and not is_pooled and _bind is _ORIG_BINDING:
                    p.started, p.policy, p.position = started, policy, position
                    p.bank, p.states, p._cg_fast = pending['bank'], pending['states'], pending
                else:
                    self.commit_append(states, started, policy, bank, position)
                if STEP_SYNC:
                    torch.cuda.synchronize()
                return output
        except BaseException:
            p._state_mgr.clear_caches()
            if saved_rings is not None:
                p.row_rings = saved_rings
            if is_pooled:
                p._state_mgr.restore_pool_rollback(uniform_pool, saved_pos, saved_written, saved_slots, copy_pages=True)
            p._state_binding = p._current_state_binding()
            raise

    def _run_interpreted_append(self, tokens, policy, _np, timings):
        p = self.p
        block = p.block
        _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
        _cm_grad = torch.no_grad() if torch.is_grad_enabled() else nullcontext()
        if p._pool is not None:
            p._state_mgr.ensure_pooled_bank()
        p.open_block = None
        with _cm_inf, _cm_grad:
            owned = tokens.detach().clone(memory_format=torch.contiguous_format)
            states, started, outputs, bank, position = dict(p.states), p.started, [], dict(p.bank), p.position

            def run(token, pos):
                nonlocal started
                env = {p.region.nodes[p.region.input_name]: token.unsqueeze(0)}

                def get(node):
                    if node in env:
                        return env[node]
                    if node in p.row_reads:
                        detail = p.row_reads[node]
                        return p._state_mgr.tapped_row(node, get, pos) if detail.get('offsets') else _replay_layout(p._row_at(detail, detail['offset'], get, pos), detail['layout'])[0]
                    expected, target_str = node.meta.get('val'), str(node.target)
                    if node.op == 'placeholder' and node.name in p.region.parameters:
                        result = p.region.parameters[node.name]
                    elif node.op == 'call_function' and (p.region.source_bound(node) or target_str in PARTITION or target_str in PROJECTION):
                        result = node.target(*map_tree(node.args, get), **map_tree(node.kwargs, get))
                        if target_str in PARTITION or target_str in PROJECTION:
                            if not isinstance(result, (tuple, list)) or len(result) != len(expected):
                                raise ArithmeticError(f'Partition cardinality differs from the captured static tuple at {node.name}')
                            if any(v.dtype != r.dtype or v.device != r.device for v, r in zip(result, expected)):
                                raise ArithmeticError(f'Source partition dtype/device differs from the captured node at {node.name}')
                    elif not isinstance(expected, torch.Tensor):
                        result = node.target(*map_tree(node.args, get), **map_tree(node.kwargs, get))
                    else:
                        raise Unsupported(f'No bounded execution plan for {node.name}')
                    if isinstance(result, torch.Tensor) and isinstance(expected, torch.Tensor) and (result.dtype != expected.dtype or result.device != expected.device):
                        raise ArithmeticError(f'Source value dtype/device differs from the captured node at {node.name}')
                    env[node] = result
                    return result

                context = StepContext(p, get, states, bank, set(), pos, block is not None)
                for kind, node, prog, detail in p.schedule:
                    t0 = _perf_counter() if timings is not None else 0.0
                    value = state_rule(kind).step(context, node, prog, detail)
                    if value is DEFERRED:
                        if timings is not None:
                            timings[kind] = timings.get(kind, 0.0) + (_perf_counter() - t0)
                        value = yield node
                        t0 = _perf_counter() if timings is not None else 0.0
                    if value.dtype != node.meta['val'].dtype:
                        raise ArithmeticError(f'Generated value dtype differs from the captured node at {node.name}')
                    if not isinstance(value, torch.Tensor):
                        raise ArithmeticError(f'Generated value is not a tensor at {node.name}: {type(value)}')
                    env[node] = value
                    if timings is not None:
                        timings[kind] = timings.get(kind, 0.0) + (_perf_counter() - t0)
                result = get(p.output)
                if not started and block is None and p._needs_singleton_step:
                    result = p.singleton(token.unsqueeze(0))
                if not torch.isfinite(result).all().item():
                    raise ArithmeticError('Nonfinite original singleton output')
                outputs.append(result.squeeze(0).clone())
                started = True
                t0 = _perf_counter() if timings is not None else 0.0
                for base, ring in p.row_rings.items():
                    ring.append(env[p.region.nodes[base]].detach().clone())
                    if len(ring) > p.row_span[base]:
                        del ring[0]
                if timings is not None:
                    timings['row_rings'] = timings.get('row_rings', 0.0) + (_perf_counter() - t0)
                yield None

            if block is None:
                fast_fn, supports_chunk = self.get_fast_executor() if (timings is None and type(p)._row_at is type(p)._ORIG_ROW_AT) else (None, False)
                if fast_fn is not None:
                    output, started, position = self.run_fast_tokens(fast_fn, supports_chunk, owned, position, states, bank, started, direct_single=False)
                else:
                    for token in owned.unbind(0):
                        next(run(token, position))
                        position += 1
                    output = torch.stack(outputs)
            else:
                streams = [run(token, position + offset) for offset, token in enumerate(owned.unbind(0))]
                waiting = [next(stream) for stream in streams]
                for node, prog, detail in p.block_contractions:
                    if any(request is not node for request in waiting):
                        raise ArithmeticError('Block rows reached different history contractions')
                    t0 = _perf_counter() if timings is not None else 0.0
                    rows, states[node.name] = prog.step(states[node.name], {f.name: bank[f.name] for f in detail['frontier']},
                                                        allow_unverified_numerics=True, block=block, advance=False)
                    if timings is not None:
                        timings['history'] = timings.get('history', 0.0) + (_perf_counter() - t0)
                    waiting = [stream.send(row) for stream, row in zip(streams, rows.split(1, prog.output_axis), strict=True)]
                if any(request is not None for request in waiting):
                    raise ArithmeticError('Incomplete block schedule')
                position += block
                output = torch.stack(outputs)
            t0 = _perf_counter() if timings is not None else 0.0
            if policy != _np():
                raise ValueError('Numerical execution context changed during append')
            self.commit_append(states, started, policy, bank, position)
            if timings is not None:
                timings['commit'] = timings.get('commit', 0.0) + (_perf_counter() - t0)
            if STEP_SYNC:
                torch.cuda.synchronize()
            return output

    def append(self, tokens, *, allow_unverified_numerics: bool = False, _from_revise: bool = False, timings=None):
        p = self.p
        in_inf = torch.is_inference_mode_enabled()
        if in_inf and isinstance(tokens, torch.Tensor) and tokens.requires_grad:
            raise ValueError('Expected nonempty raw input chunk with the captured device and dtype and without grad')
        with ExitStack() as stack:
            if in_inf:
                stack.enter_context(torch.inference_mode(False))
            stack.enter_context(torch.no_grad())
            if in_inf and isinstance(tokens, torch.Tensor):
                tokens = tokens.detach().clone()
            _sp_mod = sys.modules.get('infergen.compiler.program')
            _np = _sp_mod.numerical_policy if _sp_mod is not None else numerical_policy
            _bind = _sp_mod.binding if _sp_mod is not None else binding
            if (fast := p._cg_fast) is not None:
                if (cg_res := self._try_cg_fast_step(fast, tokens, allow_unverified_numerics, timings, _np, _bind)) is not None:
                    return cg_res
                p._cuda_decoder.materialize_cg_fast()
            entry_started = _perf_counter() if timings is not None else 0.0
            if not allow_unverified_numerics:
                raise ArithmeticError('Unverified floating-point regrouping; research execution requires explicit opt-in')
            if p.canvas_rows is not None and not _from_revise:
                raise ValueError(f'A canvas plan advances one canvas of {p.canvas_rows} rows at a time: use revise(); append would claim one row is a step')
            if not p._state_mgr.state_binding_matches():
                raise ValueError('Generated state was modified outside append/reset')
            fast_policy_ok = (_np is _ORIG_NUMERICAL_POLICY and p.policy is not None and p._policy_stamp is not None
                              and numerical_policy_stamp() == p._policy_stamp)
            if fast_policy_ok:
                policy = p.policy
            else:
                policy = _np()
                if policy['tensor_defaults'] != p.source_defaults:
                    raise ValueError('Default tensor dtype/device changed since capture; synthesize the Forward again')
                if p.policy is not None and p.policy != policy:
                    raise ValueError('Numerical execution context changed while state was retained')
                if _np is _ORIG_NUMERICAL_POLICY:
                    p._policy_stamp = numerical_policy_stamp()
            p._state_mgr.validate_input_tensor(tokens, msg='Expected nonempty raw input chunk with the captured device and dtype and without grad')
            if p.position + tokens.shape[0] > p.position_limit:
                raise ValueError('Prefix exceeds the captured length domain or numerical coordinate certificate')
            if p.block is not None and tokens.shape[0] != p.block:
                raise ValueError(f'This plan commits one block of {p.block} token(s) at a time, got a chunk of {tokens.shape[0]}')
            if (tokens.is_floating_point() or tokens.is_complex()) and not torch.isfinite(tokens).all().item():
                raise ValueError('Nonfinite input outside the research numerical domain')
            if timings is not None:
                timings['checks'] = timings.get('checks', 0.0) + (_perf_counter() - entry_started)
            use_fast_direct = (p.block is None and timings is None and p.open_block is None
                               and p._fast_functional_states and type(p)._row_at is type(p)._ORIG_ROW_AT
                               and type(p)._rollback_on_failure is type(p)._ORIG_ROLLBACK)
            if use_fast_direct:
                fast_fn, supports_chunk = self.get_fast_executor()
                if fast_fn is not None:
                    return self._run_fast_direct_append(tokens, fast_fn, supports_chunk, policy, fast_policy_ok, _np, _bind)
            with p._rollback_on_failure():
                return self._run_interpreted_append(tokens, policy, _np, timings)

    def attach_pool(self, allocator, block_rows: int, request=None) -> dict[str, list[str]]:
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        if p._pool is not None:
            raise ValueError('Detach or clone the plan before attaching another pool')
        if block_rows != allocator.block_rows:
            raise ValueError('Pool block size does not match attachment')
        req = request or 'bank'
        if allocator.page_table(req):
            raise ValueError('Pool request already owns blocks')
        limit = p.max_length if p.max_length is not None else max(p.position + 1, 1 << 30)
        pooled, skipped, to_claim = {}, [], {}
        for name, axis in sorted(p.bank_axes.items()):
            if p._deposit_mgr.bank_rows(name, limit) < limit:
                skipped.append(name)
                continue
            allocator._operand(name)
            held, count = p.bank.get(name), 0
            if held is not None:
                pool_t = allocator.pools[name]
                if (held.dtype != pool_t.dtype or held.device != pool_t.device
                        or tuple(int(s) for i, s in enumerate(held.shape) if i != axis) != tuple(pool_t.shape[2:])):
                    raise ValueError(f'{name}: pool layout differs from the retained rows')
                count = int(held.shape[axis])
            blocks = -(-count // block_rows)
            if blocks > 0:
                run = allocator.free_run(name, blocks)
                if run is None:
                    if allocator.free_blocks(name) < blocks:
                        raise ValueError(
                            f'{name}: a pooled slot needs {blocks} block(s) of {block_rows} rows '
                            f'({count} rows); the pool has only {allocator.free_blocks(name)} free')
                    run = list(allocator._free[name][:blocks])
                to_claim[name] = run
            else:
                run = []
            pooled[name] = {'slots': run, 'block_rows': block_rows, 'rows': 0, 'axis': axis, 'operand': name, 'start': 0}
        if to_claim:
            allocator.claim(req, to_claim)
            for name in to_claim:
                pooled[name]['slots'] = allocator._pages[name][req]
        p._pool, p._pool_request, p._pool_written, p._pool_bt_cache = allocator, req, {}, {}
        lazy_bank = _LazyPoolBank(p, p.bank)
        for name, g in pooled.items():
            held = p.bank.get(name)
            count = 0 if held is None else int(held.shape[g['axis']])
            if count > 0:
                allocator.write_contiguous_init(req, name, torch.movedim(held, g['axis'], 0))
                lazy_bank.mark_lazy(name)
            else:
                lazy_bank.drop_key(name)
            p._pool_written[name], g['rows'], g['start'] = count, count, 0
        p._pool_slots, p._pool_skipped, p.bank = pooled, skipped, lazy_bank
        p._pool_key_set, p._pool_meta = frozenset(pooled), None
        if p._bank_bufs:
            p._bank_bufs.clear()
        if p._dkv_bufs:
            p._dkv_bufs.clear()
        p._cuda_decode_graph, p._bufs_owned = None, False
        p._state_binding = p._current_state_binding()
        return {'pooled': sorted(pooled), 'cat': sorted(skipped)}
