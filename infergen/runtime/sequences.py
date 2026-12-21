from infergen.ir import SequenceProgram

class UnknownSequence(KeyError): pass

class Sequences:
    def __init__(self, program):
        if not isinstance(program, SequenceProgram): raise TypeError('Sequences needs a synthesized Program')
        self.program, self.open = program, {}

    def __len__(self): return len(self.open)
    def __contains__(self, name): return name in self.open
    def step(self, name, tokens, *, allow_unverified_numerics=False):
        return self._require(name).append(tokens, allow_unverified_numerics=allow_unverified_numerics)
    def mark(self, name): return self._require(name).snapshot()
    def rollback(self, name, snapshot): self._require(name).restore(snapshot)
    def state_bytes(self): return sum(self._tensor_sizes()[1].values())

    def _require(self, name):
        try:
            return self.open[name]
        except KeyError:
            raise UnknownSequence(f'No open sequence {name!r}') from None

    def create(self, name):
        if name in self.open: raise ValueError(f'Sequence {name!r} is already open')
        program = self.program.clone()
        program.reset()
        self.open[name] = program
        return program

    def fork(self, source, name):
        if name in self.open: raise ValueError(f'Sequence {name!r} is already open')
        parent = self._require(source)
        pool = getattr(parent, '_pool', None)
        copy = parent.clone(share_pool=True, _skip_binding=True) if pool is not None else parent.clone()
        if pool is not None:
            to_claim = {op: g['slots'] for op, g in copy._pool_slots.items() if g['slots']}
            if to_claim:
                pool.claim(name, to_claim)
                for op in to_claim:
                    copy._pool_slots[op]['slots'] = pool._pages[op][name]
            copy._pool_request = name
            copy._pool_meta = None
            copy._state_binding = copy._current_state_binding()
        self.open[name] = copy
        return copy

    def release(self, name):
        program = self._require(name)
        if (pool := getattr(program, '_pool', None)) is not None:
            detached = program.clone()
            pool.reclaim(program._pool_request)
            program.__dict__.update(detached.__dict__)
        del self.open[name]
        return program

    def reorder(self, order):
        if sorted(order) != sorted(self.open): raise ValueError('reorder must permute exactly the open sequences')
        self.open = {name: self.open[name] for name in order}

    def _tensor_sizes(self):
        counts, sizes = {}, {}
        for program in self.open.values():
            for t in program.retained_tensors():
                key = (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape))
                counts[key] = counts.get(key, 0) + 1
                sizes.setdefault(key, t.numel() * t.element_size())
        return counts, sizes

    def shared_bytes(self):
        pooled = [(p, p._pool) for p in self.open.values() if getattr(p, '_pool', None) is not None]
        if pooled and len(pooled) == len(self.open):
            return int(sum({(op, slot, pool.pools[op].data_ptr()): pool.pools[op][0].numel() * pool.pools[op].element_size()
                            for p, pool in pooled for op, g in p._pool_slots.items()
                            for slot in g['slots'] if pool.refcount(op, slot) > 1}.values()))
        counts, sizes = self._tensor_sizes()
        return sum(sizes[k] for k, c in counts.items() if c > 1)
