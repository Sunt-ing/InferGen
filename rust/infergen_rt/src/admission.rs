use crate::prefix_pool::{HeterogeneousPrefixPool, PrefixCacheStats, PrefixMatch};
use crate::scheduler::{AdmittedItem, HostScheduler, SlotEntry, SlotState};

fn block_lcp(a: &[i64], b: &[i64], bs: usize) -> usize {
    let lim = a.len().saturating_sub(1).min(b.len().saturating_sub(1));
    let mut lcp = 0usize;
    while lcp + bs <= lim && a[lcp..lcp + bs] == b[lcp..lcp + bs] {
        lcp += bs;
    }
    lcp
}

impl HostScheduler {
    pub fn enable_prefix_cache(&mut self, block_size: usize, requires_snapshot: bool, num_snapshot_slots: usize) -> Result<(), String> {
        let eff_bs = if self.use_paged { self.block_size } else { block_size };
        self.prefix_cache = Some(HeterogeneousPrefixPool::new(eff_bs, self.use_paged, requires_snapshot, num_snapshot_slots)?);
        Ok(())
    }

    pub fn clear_prefix_cache(&mut self, stream_ptr: usize) -> Result<(), String> {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.clear(&mut self.block_refcount, &mut self.block_free)?;
            if self.use_paged {
                self.bt_dirty = true;
                self.bt_dirty_max_slot = self.max_slots.saturating_sub(1);
                self.sync_block_table_only(stream_ptr)?;
            }
        }
        Ok(())
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.as_ref().map(|pc| pc.stats).unwrap_or_default()
    }

    #[inline]
    pub fn available_blocks(&self) -> usize {
        self.available_blocks_excluding(0)
    }

    #[inline]
    pub fn available_blocks_excluding(&self, protected_node: usize) -> usize {
        let reclaimable = self
            .prefix_cache
            .as_ref()
            .map(|pc| pc.reclaimable_block_count_excluding(&self.block_refcount, protected_node))
            .unwrap_or(0);
        self.block_free.len() + reclaimable
    }

    pub fn assert_active_exclusive(&self, slot_id: usize) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!("active slot {slot_id} out of range"));
        }
        let rc = self.slots[slot_id].active_refcount;
        if rc != 1 {
            return Err(format!("invariant violation: active slot {slot_id} write requires exclusive refcount == 1, got {rc}"));
        }
        Ok(())
    }

    pub fn acquire_active_ref(&mut self, slot_id: usize) -> Result<u32, String> {
        if slot_id >= self.max_slots {
            return Err(format!("active slot {slot_id} out of range"));
        }
        self.slots[slot_id].active_refcount += 1;
        Ok(self.slots[slot_id].active_refcount)
    }

    pub fn release_active_ref(&mut self, slot_id: usize) -> Result<u32, String> {
        if slot_id >= self.max_slots {
            return Err(format!("active slot {slot_id} out of range"));
        }
        if self.slots[slot_id].active_refcount == 0 {
            return Err(format!("invariant violation: double-release on active slot {slot_id} with refcount == 0"));
        }
        self.slots[slot_id].active_refcount -= 1;
        Ok(self.slots[slot_id].active_refcount)
    }

    pub fn acquire_snapshot_for_write(&mut self, owner_slot: usize) -> Result<Option<usize>, String> {
        self.assert_active_exclusive(owner_slot)?;
        self.prefix_cache.as_mut().map_or(Ok(None), |pc| pc.acquire_snapshot_for_write(owner_slot))
    }

    pub fn assert_snapshot_writable(&self, snap_id: usize, owner_slot: usize) -> Result<(), String> {
        self.prefix_cache.as_ref().ok_or_else(|| "prefix cache is not enabled".to_string())?.assert_snapshot_writable(snap_id, owner_slot)
    }

    pub fn abort_snapshot_write(&mut self, snap_id: usize, owner_slot: usize) -> Result<(), String> {
        self.prefix_cache.as_mut().ok_or_else(|| "prefix cache is not enabled".to_string())?.abort_snapshot_write(snap_id, owner_slot)
    }

    pub fn unpin_snapshot(&mut self, snap_id: usize) -> Result<(), String> {
        self.prefix_cache.as_mut().ok_or_else(|| "prefix cache is not enabled".to_string())?.unpin_snapshot(snap_id)
    }

    pub fn seal_prefix_savepoint(&mut self, owner_slot: usize, prefix_len: usize, snap_slot: Option<usize>) -> Result<Option<usize>, String> {
        self.assert_active_exclusive(owner_slot)?;
        let req_idx = self.slots[owner_slot].req_idx;
        if req_idx >= self.reqs.len() {
            return Err(format!("active slot {owner_slot} has no bound request"));
        }
        let Some(pc) = self.prefix_cache.as_mut() else {
            return Ok(None);
        };
        let row_base = owner_slot * self.max_blocks_per_seq;
        let phys_slice = if self.use_paged { &self.slot_blocks[row_base..row_base + self.slot_block_len[owner_slot]] } else { &[] };
        pc.insert_and_seal(owner_slot, &self.reqs[req_idx].cur_tokens, prefix_len, phys_slice, snap_slot, &mut self.block_refcount)
    }

    fn current_active_growth(&self) -> usize {
        if !self.use_paged {
            return 0;
        }
        self.active_lanes
            .iter()
            .map(|&sid| {
                let s = &self.slots[sid];
                self.est_growth(s.cur_pos, self.reqs[s.req_idx].gen_tokens.len(), self.slot_block_len[sid])
            })
            .sum()
    }

    fn peek_next_candidate(&self) -> (usize, usize, usize, bool) {
        if let Some(&r_idx) = self.retry_queue.front() {
            let r = &self.reqs[r_idx];
            (r_idx, r.retry_prompt_len, r.prior_gen_len, true)
        } else {
            let r_idx = self.pending_idx;
            (r_idx, self.reqs[r_idx].orig_prompt_len, 0, false)
        }
    }

    fn waiting_indices(&self, limit: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(limit.min(self.retry_queue.len() + self.reqs.len().saturating_sub(self.pending_idx)));
        for &r in &self.retry_queue {
            if out.len() >= limit {
                return out;
            }
            out.push(r);
        }
        let mut idx = self.pending_idx;
        while idx < self.reqs.len() && out.len() < limit {
            out.push(idx);
            idx += 1;
        }
        out
    }

    fn peel_limit(&self, waiting: &[usize]) -> usize {
        let Some(pc) = self.prefix_cache.as_ref() else {
            return 0;
        };
        if waiting.len() < 2 {
            return 0;
        }
        let has_uncached_peer = |idx: usize| -> bool {
            let cand = &self.reqs[waiting[idx]].cur_tokens;
            let cur_cached = pc.peek_prefix(cand).matched_len;
            waiting[idx + 1..].iter().any(|&pr| block_lcp(cand, &self.reqs[pr].cur_tokens, pc.block_size) > cur_cached)
        };
        if has_uncached_peer(0) {
            return 1;
        }
        for idx in 1..waiting.len() - 1 {
            if has_uncached_peer(idx) {
                return idx;
            }
        }
        0
    }

    fn savepoints_for_item(&self, item: &AdmittedItem, waiting: &[usize], snapshot_stride: usize) -> Vec<usize> {
        let Some(pc) = self.prefix_cache.as_ref() else {
            return Vec::new();
        };
        let bs = pc.block_size;
        let max_sp = (item.prompt_len.saturating_sub(1) / bs) * bs;
        if max_sp <= item.matched_prefix_len {
            return Vec::new();
        }
        if !pc.requires_snapshot {
            return vec![max_sp];
        }
        let cand = &self.reqs[item.req_idx].cur_tokens;
        let mut pts = Vec::new();
        for &pr in waiting {
            if pr == item.req_idx {
                continue;
            }
            let lcp = block_lcp(cand, &self.reqs[pr].cur_tokens, bs);
            if lcp > item.matched_prefix_len && lcp <= max_sp {
                pts.push(lcp);
            }
        }
        if pts.is_empty() {
            let stride = bs.max((snapshot_stride / bs) * bs);
            let mut pos = ((item.matched_prefix_len / stride) + 1) * stride;
            while pos <= max_sp {
                pts.push(pos);
                pos += stride;
            }
        }
        pts.push(max_sp);
        pts.sort_unstable();
        pts.dedup();
        pts
    }

    #[allow(clippy::too_many_arguments)]
    fn has_paged_headroom(
        &self,
        p_len: usize,
        prior_gen_len: usize,
        need_new_blks: usize,
        total_blks: usize,
        active_growth: usize,
        admitted_so_far: usize,
        avail: usize,
    ) -> Result<bool, String> {
        if !self.active_lanes.is_empty() || admitted_so_far > 0 {
            let cand_growth = self.est_growth(p_len, prior_gen_len, total_blks);
            let growth_res = ((active_growth + cand_growth) as f64 * self.growth_reserve_frac) as usize;
            let min_headroom = 1.max((self.active_lanes.len() + admitted_so_far) / 8);
            Ok(need_new_blks + min_headroom.max(growth_res) <= avail)
        } else if need_new_blks > avail {
            Err(format!("Prompt length {p_len} exceeds paged KV pool capacity"))
        } else {
            Ok(true)
        }
    }

    fn cleanup_failed_slot(&mut self, slot_id: usize, snap_slot: Option<usize>) {
        if let Some(s_id) = snap_slot {
            if let Some(pc) = self.prefix_cache.as_mut() {
                let _ = pc.unpin_snapshot(s_id);
            }
        }
        self.free_slot_blocks(slot_id);
    }

    fn bind_slot_blocks(
        &mut self,
        slot_id: usize,
        p_len: usize,
        pmatch: Option<PrefixMatch>,
    ) -> Result<(usize, Option<usize>), String> {
        let mut matched_len = 0usize;
        let mut snap_slot = None;
        let mut n_shared = 0usize;
        if let Some(m) = pmatch {
            if let Some(pc) = self.prefix_cache.as_mut() {
                pc.commit_prefix_match(&m, p_len);
            }
            if m.matched_len > 0 {
                matched_len = m.matched_len;
                snap_slot = m.snapshot_slot;
                if let Some(s_id) = snap_slot {
                    self.prefix_cache.as_mut().unwrap().pin_snapshot_for_cow(s_id)?;
                }
                if self.use_paged {
                    let row_base = slot_id * self.max_blocks_per_seq;
                    for (i, &pb) in m.shared_blocks.iter().enumerate() {
                        if self.block_refcount[pb as usize] == 0 {
                            self.slot_block_len[slot_id] = i;
                            self.cleanup_failed_slot(slot_id, snap_slot);
                            return Err(format!("invariant violation: shared prefix block {pb} has refcount == 0"));
                        }
                        self.block_refcount[pb as usize] += 1;
                        self.slot_blocks[row_base + i] = pb;
                    }
                    n_shared = m.shared_blocks.len();
                    self.slot_block_len[slot_id] = n_shared;
                    self.bt_dirty = true;
                    self.bt_dirty_max_slot = self.bt_dirty_max_slot.max(slot_id);
                }
            }
        }
        if self.use_paged {
            match self.ensure_blocks(slot_id, p_len) {
                Ok(true) => {}
                Ok(false) => {
                    self.cleanup_failed_slot(slot_id, snap_slot);
                    return Err(format!("Insufficient paged KV blocks for slot {slot_id} length {p_len}"));
                }
                Err(err) => {
                    self.cleanup_failed_slot(slot_id, snap_slot);
                    return Err(err);
                }
            }
            let row_base = slot_id * self.max_blocks_per_seq;
            for lb in n_shared..self.slot_block_len[slot_id] {
                let pb = self.slot_blocks[row_base + lb] as usize;
                if self.block_refcount[pb] != 1 {
                    self.cleanup_failed_slot(slot_id, snap_slot);
                    return Err(format!("invariant violation: suffix block {pb} is not exclusive (refcount={})", self.block_refcount[pb]));
                }
            }
        }
        Ok((matched_len, snap_slot))
    }

    fn rollback_admitted_batch(&mut self, admitted: &[AdmittedItem], saved_stats: Option<PrefixCacheStats>) {
        for item in admitted.iter().rev() {
            if let Some(s_id) = item.snapshot_slot {
                if let Some(pc) = self.prefix_cache.as_mut() {
                    let _ = pc.unpin_snapshot(s_id);
                }
            }
            self.release_slot(item.slot_id);
            if item.is_retry {
                self.retry_queue.push_front(item.req_idx);
            } else {
                self.pending_idx = self.pending_idx.saturating_sub(1);
            }
        }
        if let (Some(pc), Some(st)) = (self.prefix_cache.as_mut(), saved_stats) {
            pc.stats.requests = st.requests;
            pc.stats.hits = st.hits;
            pc.stats.cached_prompt_tokens = st.cached_prompt_tokens;
            pc.stats.total_prompt_tokens = st.total_prompt_tokens;
            pc.stats.cow_restores = st.cow_restores;
        }
    }

    fn admit_batch_inner(&mut self, with_prefix: bool, max_admit: usize) -> Result<Vec<AdmittedItem>, String> {
        let saved_stats = with_prefix.then(|| self.prefix_cache.as_ref().map(|pc| pc.stats)).flatten();
        let mut active_growth = self.current_active_growth();
        let mut admitted = Vec::new();
        while !self.free_slots.is_empty() && self.has_pending() {
            if max_admit > 0 && admitted.len() >= max_admit {
                break;
            }
            let (req_idx, p_len, prior_gen_len, is_retry) = self.peek_next_candidate();
            let pmatch = if with_prefix {
                let req_toks = self.reqs[req_idx].cur_tokens.as_slice();
                self.prefix_cache.as_ref().filter(|_| req_toks.len() == p_len).map(|pc| pc.peek_prefix(req_toks))
            } else {
                None
            };
            let n_shared = pmatch.as_ref().map(|m| if self.use_paged { m.shared_blocks.len() } else { 0 }).unwrap_or(0);
            let protected_node = pmatch.as_ref().map(|m| m.node_id).unwrap_or(0);
            if self.use_paged {
                let total_blks = self.blocks_needed(p_len);
                let need_new = total_blks.saturating_sub(n_shared);
                let ok = match self.has_paged_headroom(p_len, prior_gen_len, need_new, total_blks, active_growth, admitted.len(), self.block_free.len()) {
                    Ok(true) => true,
                    Ok(false) if !with_prefix => false,
                    Err(e) if !with_prefix => return Err(e),
                    _ => {
                        let avail = self.available_blocks_excluding(protected_node);
                        self.has_paged_headroom(p_len, prior_gen_len, need_new, total_blks, active_growth, admitted.len(), avail)?
                    }
                };
                if !ok {
                    break;
                }
            }
            let slot_id = self.free_slots.pop().unwrap();
            let (matched_prefix_len, snapshot_slot) = match self.bind_slot_blocks(slot_id, p_len, pmatch) {
                Ok(v) => v,
                Err(err) => {
                    self.free_slots.push(slot_id);
                    self.rollback_admitted_batch(&admitted, saved_stats);
                    return Err(err);
                }
            };
            if is_retry {
                self.retry_queue.pop_front();
            } else {
                self.pending_idx += 1;
            }
            if self.use_paged {
                active_growth += self.est_growth(p_len, prior_gen_len, self.slot_block_len[slot_id]);
            }
            self.slots[slot_id] = SlotEntry { state: SlotState::Prefilling, req_idx, cur_tok: 0, cur_pos: p_len, active_refcount: 1 };
            admitted.push(AdmittedItem { req_idx, slot_id, prompt_len: p_len, is_retry, matched_prefix_len, snapshot_slot });
        }
        Ok(admitted)
    }

    pub fn admit_batch(&mut self) -> Result<Vec<AdmittedItem>, String> {
        self.admit_batch_inner(false, 0)
    }

    pub fn admit_batch_with_prefix(&mut self, snapshot_stride: usize) -> Result<Vec<(AdmittedItem, Vec<usize>)>, String> {
        let waiting = self.waiting_indices(32);
        let max_admit = self.peel_limit(&waiting);
        let admitted = self.admit_batch_inner(true, max_admit)?;
        Ok(admitted
            .into_iter()
            .map(|item| {
                let sps = self.savepoints_for_item(&item, &waiting, snapshot_stride);
                (item, sps)
            })
            .collect())
    }

    pub fn on_prefill_tokens(&mut self, req_ids: &[usize], slot_ids: &[usize], first_tokens: &[i64]) -> Result<(), String> {
        if req_ids.len() != slot_ids.len() || req_ids.len() != first_tokens.len() {
            return Err("mismatched lengths in on_prefill_tokens".to_string());
        }
        for (&r, &s) in req_ids.iter().zip(slot_ids.iter()) {
            if r >= self.reqs.len() || s >= self.max_slots {
                return Err(format!("out of range req_idx={r} (n={}) or slot_id={s} (max={})", self.reqs.len(), self.max_slots));
            }
        }
        for ((&req_idx, &slot_id), &first_tok) in req_ids.iter().zip(slot_ids.iter()).zip(first_tokens.iter()) {
            let prompt_len = self.slots[slot_id].cur_pos;
            self.reqs[req_idx].gen_tokens.push(first_tok);
            let gen_len = self.reqs[req_idx].gen_tokens.len();
            let hit_eos = self.is_eos(first_tok);
            let hit_stop = !hit_eos && self.matches_stop_seq(&self.reqs[req_idx].gen_tokens);
            if gen_len >= self.max_new || hit_eos || hit_stop {
                self.reqs[req_idx].done = true;
                self.release_slot(slot_id);
            } else {
                if prompt_len >= self.max_seq_len {
                    return Err(format!("Prompt length {prompt_len} reached max_seq_len {} before decode", self.max_seq_len));
                }
                let entry = &mut self.slots[slot_id];
                entry.state = SlotState::Active;
                entry.cur_tok = first_tok;
                entry.cur_pos = prompt_len;
                entry.active_refcount = 1;
                self.active_lanes.push(slot_id);
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn release_slot(&mut self, slot_id: usize) {
        self.free_slot_blocks(slot_id);
        self.slots[slot_id] = SlotEntry::default();
        self.free_slots.push(slot_id);
    }

    pub fn abort_session(&mut self, stream_ptr: usize) -> Result<(), String> {
        for s in 0..self.max_slots {
            self.free_slot_blocks(s);
            self.slots[s] = SlotEntry::default();
        }
        self.active_lanes.clear();
        self.free_slots = (0..self.max_slots).rev().collect();
        self.retry_queue.clear();
        self.pending_idx = self.reqs.len();
        if self.use_paged && self.bt_dirty {
            self.sync_block_table_only(stream_ptr)?;
        }
        Ok(())
    }

    pub fn preempt_one(&mut self) -> Result<(usize, usize, Vec<i64>), String> {
        if self.active_lanes.len() <= 1 {
            return Err("Paged KV pool exhausted while serving a single active sequence".to_string());
        }
        self.growth_reserve_frac = (self.growth_reserve_frac + 0.15).min(1.0);
        let slot_id = self.active_lanes.pop().unwrap();
        let req_idx = self.slots[slot_id].req_idx;
        self.release_slot(slot_id);
        let req = &mut self.reqs[req_idx];
        req.prior_gen_len = req.gen_tokens.len();
        req.retry_prompt_len = req.orig_prompt_len + req.gen_tokens.len();
        if !req.orig_tokens.is_empty() {
            req.cur_tokens.clear();
            req.cur_tokens.reserve(req.retry_prompt_len);
            req.cur_tokens.extend_from_slice(&req.orig_tokens);
            req.cur_tokens.extend_from_slice(&req.gen_tokens);
        }
        let gen_copy = req.gen_tokens.clone();
        self.retry_queue.push_front(req_idx);
        Ok((req_idx, slot_id, gen_copy))
    }
}
