use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotSlotState {
    Free,
    Writing { owner_slot: usize },
    Sealed { node_id: usize, prefix_len: usize, pin_count: u32 },
}

#[derive(Debug, Clone)]
pub struct RadixNode {
    pub parent: usize,
    pub key: Arc<[i64]>,
    pub prefix_len: usize,
    pub phys_block: Option<i32>,
    pub snapshot_slot: Option<usize>,
    pub children: HashMap<Arc<[i64]>, usize>,
    pub lru_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    pub node_id: usize,
    pub matched_len: usize,
    pub snapshot_slot: Option<usize>,
    pub shared_blocks: Vec<i32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub requests: u64,
    pub hits: u64,
    pub cached_prompt_tokens: u64,
    pub total_prompt_tokens: u64,
    pub savepoints_sealed: u64,
    pub cow_restores: u64,
    pub evictions_blocks: u64,
    pub evictions_snapshots: u64,
}

pub struct HeterogeneousPrefixPool {
    pub block_size: usize,
    pub use_paged: bool,
    pub requires_snapshot: bool,
    pub num_snapshot_slots: usize,
    nodes: Vec<Option<RadixNode>>,
    free_nodes: Vec<usize>,
    snapshot_states: Vec<SnapshotSlotState>,
    snapshot_free: Vec<usize>,
    lru_clock: u64,
    pub stats: PrefixCacheStats,
}

impl HeterogeneousPrefixPool {
    pub fn new(
        block_size: usize,
        use_paged: bool,
        requires_snapshot: bool,
        num_snapshot_slots: usize,
    ) -> Result<Self, String> {
        if block_size == 0 {
            return Err("prefix pool block_size must be positive".to_string());
        }
        if requires_snapshot && num_snapshot_slots == 0 {
            return Err("requires_snapshot=true requires at least 1 snapshot slot".to_string());
        }
        let eff_snaps = if requires_snapshot { num_snapshot_slots } else { 0 };
        let snapshot_free = (0..eff_snaps).rev().collect();
        let root = RadixNode {
            parent: 0,
            key: Arc::from([] as [i64; 0]),
            prefix_len: 0,
            phys_block: None,
            snapshot_slot: None,
            children: HashMap::new(),
            lru_tick: 0,
        };
        Ok(Self {
            block_size,
            use_paged,
            requires_snapshot,
            num_snapshot_slots: eff_snaps,
            nodes: vec![Some(root)],
            free_nodes: Vec::new(),
            snapshot_states: vec![SnapshotSlotState::Free; eff_snaps],
            snapshot_free,
            lru_clock: 1,
            stats: PrefixCacheStats::default(),
        })
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        let t = self.lru_clock;
        self.lru_clock = self.lru_clock.wrapping_add(1).max(1);
        t
    }

    pub fn num_free_snapshots(&self) -> usize {
        self.snapshot_free.len()
    }

    pub fn cached_block_count(&self) -> usize {
        self.nodes.iter().skip(1).filter_map(|o| o.as_ref()).filter(|n| n.phys_block.is_some()).count()
    }

    pub fn cached_snapshot_count(&self) -> usize {
        self.snapshot_states.iter().filter(|st| matches!(st, SnapshotSlotState::Sealed { .. })).count()
    }

    pub fn reclaimable_block_count(&self, block_refcount: &[u32]) -> usize {
        self.reclaimable_block_count_excluding(block_refcount, 0)
    }

    pub fn reclaimable_block_count_excluding(&self, block_refcount: &[u32], protected_node: usize) -> usize {
        if !self.use_paged {
            return 0;
        }
        let Some(root) = self.nodes.first().and_then(|o| o.as_ref()) else {
            return 0;
        };
        let mut protected = Vec::new();
        let mut cur = protected_node;
        while cur != 0 {
            protected.push(cur);
            cur = self.nodes.get(cur).and_then(|o| o.as_ref()).map(|n| n.parent).unwrap_or(0);
        }
        root.children.values().map(|&cid| self.count_reclaimable_subtree(cid, block_refcount, &protected).0).sum()
    }

    fn count_reclaimable_subtree(&self, nid: usize, block_refcount: &[u32], protected: &[usize]) -> (usize, bool) {
        let Some(node) = self.nodes.get(nid).and_then(|o| o.as_ref()) else {
            return (0, true);
        };
        let mut total = 0usize;
        let mut all_children = true;
        for &cid in node.children.values() {
            let (c_cnt, c_rem) = self.count_reclaimable_subtree(cid, block_refcount, protected);
            total += c_cnt;
            all_children &= c_rem;
        }
        let snap_blocked = node.snapshot_slot.map_or(false, |s| {
            !matches!(self.snapshot_states[s], SnapshotSlotState::Sealed { pin_count: 0, .. })
        });
        let self_rc_ok = node.phys_block.map_or(true, |pb| block_refcount.get(pb as usize).copied().unwrap_or(0) == 1);
        let self_rem = all_children && !snap_blocked && self_rc_ok && !protected.contains(&nid);
        if self_rem && node.phys_block.is_some() {
            total += 1;
        }
        (total, self_rem)
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx] = Some(node);
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(node));
            idx
        }
    }

    pub fn acquire_snapshot_for_write(&mut self, owner_slot: usize) -> Result<Option<usize>, String> {
        if !self.requires_snapshot {
            return Ok(None);
        }
        if self.snapshot_free.is_empty() {
            self.evict_one_snapshot_lru();
        }
        let Some(snap_id) = self.snapshot_free.pop() else {
            return Ok(None);
        };
        if self.snapshot_states[snap_id] != SnapshotSlotState::Free {
            return Err(format!("invariant violation: snapshot slot {snap_id} on free list is not Free"));
        }
        self.snapshot_states[snap_id] = SnapshotSlotState::Writing { owner_slot };
        Ok(Some(snap_id))
    }

    pub fn assert_snapshot_writable(&self, snap_id: usize, owner_slot: usize) -> Result<(), String> {
        if snap_id >= self.snapshot_states.len() {
            return Err(format!("snapshot slot {snap_id} out of range"));
        }
        match self.snapshot_states[snap_id] {
            SnapshotSlotState::Writing { owner_slot: o } if o == owner_slot => Ok(()),
            SnapshotSlotState::Writing { owner_slot: o } => Err(format!(
                "invariant violation: snapshot slot {snap_id} is owned by active slot {o}, not {owner_slot}"
            )),
            SnapshotSlotState::Sealed { .. } => Err(format!(
                "invariant violation: snapshot slot {snap_id} is sealed and read-only"
            )),
            SnapshotSlotState::Free => Err(format!(
                "invariant violation: snapshot slot {snap_id} is free (use-after-free)"
            )),
        }
    }

    pub fn abort_snapshot_write(&mut self, snap_id: usize, owner_slot: usize) -> Result<(), String> {
        self.assert_snapshot_writable(snap_id, owner_slot)?;
        self.snapshot_states[snap_id] = SnapshotSlotState::Free;
        self.snapshot_free.push(snap_id);
        Ok(())
    }

    pub fn pin_snapshot_for_cow(&mut self, snap_id: usize) -> Result<(), String> {
        if snap_id >= self.snapshot_states.len() {
            return Err(format!("snapshot slot {snap_id} out of range"));
        }
        match &mut self.snapshot_states[snap_id] {
            SnapshotSlotState::Sealed { pin_count, .. } => {
                *pin_count += 1;
                self.stats.cow_restores += 1;
                Ok(())
            }
            SnapshotSlotState::Writing { .. } => Err(format!(
                "invariant violation: cannot COW-read unsealed writing snapshot slot {snap_id}"
            )),
            SnapshotSlotState::Free => Err(format!(
                "invariant violation: cannot COW-read free snapshot slot {snap_id} (use-after-free)"
            )),
        }
    }

    pub fn unpin_snapshot(&mut self, snap_id: usize) -> Result<(), String> {
        if snap_id >= self.snapshot_states.len() {
            return Err(format!("snapshot slot {snap_id} out of range"));
        }
        match &mut self.snapshot_states[snap_id] {
            SnapshotSlotState::Sealed { pin_count, .. } if *pin_count > 0 => {
                *pin_count -= 1;
                Ok(())
            }
            SnapshotSlotState::Sealed { .. } => Err(format!(
                "invariant violation: double-unpin on snapshot slot {snap_id} with pin_count == 0"
            )),
            _ => Err(format!("invariant violation: unpin on non-sealed snapshot slot {snap_id}")),
        }
    }

    pub fn snapshot_is_sealed(&self, snap_id: usize) -> bool {
        matches!(self.snapshot_states.get(snap_id), Some(SnapshotSlotState::Sealed { .. }))
    }

    pub fn peek_prefix(&self, tokens: &[i64]) -> PrefixMatch {
        let max_match = if tokens.len() <= 1 { 0 } else { ((tokens.len() - 1) / self.block_size) * self.block_size };
        if max_match == 0 {
            return PrefixMatch { node_id: 0, matched_len: 0, snapshot_slot: None, shared_blocks: Vec::new() };
        }
        let (mut cur, mut best_node, mut best_len, mut best_n_blocks) = (0usize, 0usize, 0usize, 0usize);
        let mut best_snap: Option<usize> = None;
        let mut path_blocks = Vec::new();

        let mut off = 0usize;
        while off + self.block_size <= max_match {
            let chunk = &tokens[off..off + self.block_size];
            let Some(&next_id) = self.nodes[cur].as_ref().and_then(|n| n.children.get(chunk)) else {
                break;
            };
            let child = self.nodes[next_id].as_ref().unwrap();
            if self.use_paged {
                let Some(pb) = child.phys_block else { break };
                path_blocks.push(pb);
            }
            if !self.requires_snapshot {
                best_node = next_id;
                best_len = child.prefix_len;
                best_snap = None;
                best_n_blocks = path_blocks.len();
            } else if let Some(snap_id) = child.snapshot_slot {
                if self.snapshot_is_sealed(snap_id) {
                    best_node = next_id;
                    best_len = child.prefix_len;
                    best_snap = Some(snap_id);
                    best_n_blocks = path_blocks.len();
                }
            }
            cur = next_id;
            off += self.block_size;
        }
        path_blocks.truncate(best_n_blocks);
        PrefixMatch { node_id: best_node, matched_len: best_len, snapshot_slot: best_snap, shared_blocks: path_blocks }
    }

    pub fn commit_prefix_match(&mut self, matched: &PrefixMatch, prompt_len: usize) {
        self.stats.requests += 1;
        self.stats.total_prompt_tokens += prompt_len as u64;
        if matched.matched_len == 0 {
            return;
        }
        self.stats.hits += 1;
        self.stats.cached_prompt_tokens += matched.matched_len as u64;
        let tick = self.next_tick();
        let mut cur = matched.node_id;
        while cur != 0 {
            if let Some(node) = self.nodes[cur].as_mut() {
                node.lru_tick = tick;
                cur = node.parent;
            } else {
                break;
            }
        }
    }

    pub fn match_prefix(&mut self, tokens: &[i64]) -> PrefixMatch {
        let m = self.peek_prefix(tokens);
        self.commit_prefix_match(&m, tokens.len());
        m
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_and_seal(
        &mut self,
        owner_slot: usize,
        tokens: &[i64],
        prefix_len: usize,
        phys_blocks: &[i32],
        snap_slot: Option<usize>,
        block_refcount: &mut [u32],
    ) -> Result<Option<usize>, String> {
        let fail_abort = |pool: &mut Self, msg: String| -> Result<Option<usize>, String> {
            if let Some(s) = snap_slot {
                pool.abort_snapshot_write(s, owner_slot)?;
            }
            Err(msg)
        };
        if prefix_len == 0 || prefix_len % self.block_size != 0 || prefix_len > tokens.len() {
            return fail_abort(
                self,
                format!("savepoint prefix_len {prefix_len} must be a positive multiple of block_size {} <= {}", self.block_size, tokens.len()),
            );
        }
        let n_blks = prefix_len / self.block_size;
        if self.use_paged && phys_blocks.len() < n_blks {
            return fail_abort(self, format!("phys_blocks len {} < required {n_blks}", phys_blocks.len()));
        }
        if self.requires_snapshot && snap_slot.is_none() {
            return Err("invariant violation: requires_snapshot=true savepoint requires a snapshot slot".to_string());
        }
        if let Some(s) = snap_slot {
            self.assert_snapshot_writable(s, owner_slot)?;
        }
        if self.use_paged {
            for &b in &phys_blocks[..n_blks] {
                if b < 0 || (b as usize) >= block_refcount.len() || block_refcount[b as usize] == 0 {
                    return fail_abort(self, format!("invariant violation: attempting to cache unowned physical block {b}"));
                }
            }
        }

        let tick = self.next_tick();
        let mut cur = 0usize;
        for blk_idx in 0..n_blks {
            let chunk = &tokens[blk_idx * self.block_size..(blk_idx + 1) * self.block_size];
            cur = if let Some(cid) = self.nodes[cur].as_ref().and_then(|n| n.children.get(chunk).copied()) {
                self.nodes[cid].as_mut().unwrap().lru_tick = tick;
                cid
            } else {
                let pb = if self.use_paged {
                    let b = phys_blocks[blk_idx];
                    block_refcount[b as usize] += 1;
                    Some(b)
                } else {
                    None
                };
                let key: Arc<[i64]> = Arc::from(chunk);
                let cid = self.alloc_node(RadixNode {
                    parent: cur,
                    key: Arc::clone(&key),
                    prefix_len: (blk_idx + 1) * self.block_size,
                    phys_block: pb,
                    snapshot_slot: None,
                    children: HashMap::new(),
                    lru_tick: tick,
                });
                self.nodes[cur].as_mut().unwrap().children.insert(key, cid);
                cid
            };
        }

        if let Some(s) = snap_slot {
            if let Some(prev_s) = self.nodes[cur].as_ref().unwrap().snapshot_slot {
                self.abort_snapshot_write(s, owner_slot)?;
                return Ok(Some(prev_s));
            }
            self.snapshot_states[s] = SnapshotSlotState::Sealed { node_id: cur, prefix_len, pin_count: 0 };
            self.nodes[cur].as_mut().unwrap().snapshot_slot = Some(s);
            self.stats.savepoints_sealed += 1;
            return Ok(Some(s));
        }
        if !self.requires_snapshot {
            self.stats.savepoints_sealed += 1;
        }
        Ok(None)
    }

    pub fn evict_one_snapshot_lru(&mut self) -> bool {
        let mut best: Option<(u64, usize, usize)> = None;
        for (snap_id, st) in self.snapshot_states.iter().enumerate() {
            if let SnapshotSlotState::Sealed { node_id, pin_count: 0, .. } = *st {
                let tick = self.nodes[node_id].as_ref().map(|n| n.lru_tick).unwrap_or(0);
                if best.map(|(bt, _, _)| tick < bt).unwrap_or(true) {
                    best = Some((tick, snap_id, node_id));
                }
            }
        }
        let Some((_, snap_id, node_id)) = best else {
            return false;
        };
        if let Some(node) = self.nodes[node_id].as_mut() {
            if node.snapshot_slot == Some(snap_id) {
                node.snapshot_slot = None;
            }
        }
        self.snapshot_states[snap_id] = SnapshotSlotState::Free;
        self.snapshot_free.push(snap_id);
        self.stats.evictions_snapshots += 1;
        if !self.use_paged {
            self.prune_empty_nonpaged_ancestors(node_id);
        }
        true
    }

    fn prune_empty_nonpaged_ancestors(&mut self, mut nid: usize) {
        while nid != 0 {
            let removable = self.nodes[nid]
                .as_ref()
                .map(|n| n.children.is_empty() && n.snapshot_slot.is_none() && n.phys_block.is_none())
                .unwrap_or(false);
            if !removable {
                break;
            }
            let node = self.nodes[nid].take().unwrap();
            if let Some(p) = self.nodes[node.parent].as_mut() {
                p.children.remove(&node.key);
            }
            self.free_nodes.push(nid);
            nid = node.parent;
        }
    }

    pub fn evict_lru_leaves_for_blocks(
        &mut self,
        target_free: usize,
        block_refcount: &mut [u32],
        block_free: &mut Vec<i32>,
    ) -> usize {
        if !self.use_paged {
            return 0;
        }
        let mut evicted = 0usize;
        while block_free.len() < target_free {
            let mut best_leaf: Option<(bool, u64, usize)> = None;
            for (nid, opt) in self.nodes.iter().enumerate().skip(1) {
                let Some(node) = opt else { continue };
                if !node.children.is_empty() {
                    continue;
                }
                if node.phys_block.map_or(false, |pb| block_refcount.get(pb as usize).copied().unwrap_or(0) != 1) {
                    continue;
                }
                if node.snapshot_slot.map_or(false, |s| {
                    !matches!(self.snapshot_states[s], SnapshotSlotState::Sealed { pin_count: 0, .. })
                }) {
                    continue;
                }
                let has_live_snap = self.requires_snapshot && node.snapshot_slot.is_some();
                if best_leaf.map(|(bs, bt, _)| (has_live_snap, node.lru_tick) < (bs, bt)).unwrap_or(true) {
                    best_leaf = Some((has_live_snap, node.lru_tick, nid));
                }
            }
            let Some((_, _, leaf_id)) = best_leaf else {
                break;
            };
            let leaf = self.nodes[leaf_id].take().unwrap();
            if let Some(parent) = self.nodes[leaf.parent].as_mut() {
                parent.children.remove(&leaf.key);
            }
            if let Some(snap_id) = leaf.snapshot_slot {
                self.snapshot_states[snap_id] = SnapshotSlotState::Free;
                self.snapshot_free.push(snap_id);
                self.stats.evictions_snapshots += 1;
            }
            if let Some(pb) = leaf.phys_block {
                let b_idx = pb as usize;
                debug_assert_eq!(block_refcount[b_idx], 1);
                block_refcount[b_idx] = 0;
                block_free.push(pb);
                self.stats.evictions_blocks += 1;
                evicted += 1;
            }
            self.free_nodes.push(leaf_id);
        }
        evicted
    }

    pub fn clear(&mut self, block_refcount: &mut [u32], block_free: &mut Vec<i32>) -> Result<(), String> {
        for (snap_id, st) in self.snapshot_states.iter().enumerate() {
            match st {
                SnapshotSlotState::Sealed { pin_count, .. } if *pin_count > 0 => {
                    return Err(format!("cannot clear prefix cache while snapshot slot {snap_id} is pinned"));
                }
                SnapshotSlotState::Writing { owner_slot } => {
                    return Err(format!(
                        "cannot clear prefix cache while snapshot slot {snap_id} is open for writing by slot {owner_slot}"
                    ));
                }
                _ => {}
            }
        }
        for opt in self.nodes.iter_mut().skip(1) {
            if let Some(node) = opt.take() {
                if let Some(pb) = node.phys_block {
                    let b_idx = pb as usize;
                    debug_assert!(block_refcount[b_idx] >= 1);
                    block_refcount[b_idx] -= 1;
                    if block_refcount[b_idx] == 0 {
                        block_free.push(pb);
                    }
                }
            }
        }
        self.nodes.truncate(1);
        self.nodes[0].as_mut().unwrap().children.clear();
        self.free_nodes.clear();
        self.snapshot_states.fill(SnapshotSlotState::Free);
        self.snapshot_free = (0..self.num_snapshot_slots).rev().collect();
        self.stats = PrefixCacheStats::default();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_truncatable_paged_radix_hit_and_branching() {
        let mut pool = HeterogeneousPrefixPool::new(4, true, false, 0).unwrap();
        let mut rc = vec![0u32; 16];
        rc[0..3].fill(1);
        let tok_a: Vec<i64> = (10..22).collect();
        pool.insert_and_seal(0, &tok_a, 12, &[0, 1, 2], None, &mut rc).unwrap();
        assert_eq!(&rc[0..3], &[2, 2, 2]);
        let mut tok_b = tok_a.clone();
        tok_b.push(99);
        let m = pool.match_prefix(&tok_b);
        assert_eq!((m.matched_len, m.shared_blocks, m.snapshot_slot), (12, vec![0, 1, 2], None));
        let mut tok_c = tok_a[..8].to_vec();
        tok_c.extend_from_slice(&[50, 51, 52, 53, 54]);
        assert_eq!(pool.match_prefix(&tok_c).matched_len, 8);
        assert_eq!(pool.match_prefix(&tok_a).matched_len, 8);
    }

    #[test]
    fn hybrid_joint_recoverability_and_pin_eviction_invariants() {
        let mut pool = HeterogeneousPrefixPool::new(4, true, true, 2).unwrap();
        let mut rc = vec![1u32; 8];
        let mut free = Vec::new();
        let toks: Vec<i64> = (100..116).collect();
        let s8 = pool.acquire_snapshot_for_write(0).unwrap().unwrap();
        pool.insert_and_seal(0, &toks, 8, &[0, 1], Some(s8), &mut rc).unwrap();
        let s16 = pool.acquire_snapshot_for_write(0).unwrap().unwrap();
        pool.insert_and_seal(0, &toks, 16, &[0, 1, 2, 3], Some(s16), &mut rc).unwrap();
        assert!(pool.assert_snapshot_writable(s8, 0).is_err());
        assert!(pool.insert_and_seal(0, &toks, 8, &[0, 1], None, &mut rc).is_err());

        let mut div12 = toks[..12].to_vec();
        div12.extend_from_slice(&[999, 998, 997]);
        let m = pool.match_prefix(&div12);
        assert_eq!((m.matched_len, m.snapshot_slot, m.shared_blocks), (8, Some(s8), vec![0, 1]));

        let mut div4 = toks[..4].to_vec();
        div4.extend_from_slice(&[888, 887, 886]);
        assert_eq!(pool.match_prefix(&div4).matched_len, 0);

        pool.pin_snapshot_for_cow(s8).unwrap();
        let s_ev = pool.acquire_snapshot_for_write(1).unwrap().unwrap();
        assert_eq!(s_ev, s16);
        assert!(pool.snapshot_is_sealed(s8));
        assert!(pool.clear(&mut rc, &mut free).is_err());
        pool.unpin_snapshot(s8).unwrap();
        assert!(pool.unpin_snapshot(s8).is_err());
        pool.abort_snapshot_write(s_ev, 1).unwrap();
        rc[0..4].fill(1);
        assert_eq!(pool.evict_lru_leaves_for_blocks(4, &mut rc, &mut free), 4);
        assert_eq!(free.len(), 4);
    }
}
