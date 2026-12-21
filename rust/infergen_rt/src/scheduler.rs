use std::collections::VecDeque;

use crate::cuda_ffi;
use crate::packed_ctl::{PackedControlLayout, PackedSlabBinding};
use crate::prefix_pool::HeterogeneousPrefixPool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free,
    Prefilling,
    Active,
}

#[derive(Debug, Clone, Copy)]
pub struct SlotEntry {
    pub state: SlotState,
    pub req_idx: usize,
    pub cur_tok: i64,
    pub cur_pos: usize,
    pub active_refcount: u32,
}

impl Default for SlotEntry {
    fn default() -> Self {
        Self { state: SlotState::Free, req_idx: usize::MAX, cur_tok: 0, cur_pos: 0, active_refcount: 0 }
    }
}

#[derive(Debug, Clone)]
pub struct ReqEntry {
    pub orig_prompt_len: usize,
    pub retry_prompt_len: usize,
    pub prior_gen_len: usize,
    pub orig_tokens: Vec<i64>,
    pub cur_tokens: Vec<i64>,
    pub gen_tokens: Vec<i64>,
    pub done: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedItem {
    pub req_idx: usize,
    pub slot_id: usize,
    pub prompt_len: usize,
    pub is_retry: bool,
    pub matched_prefix_len: usize,
    pub snapshot_slot: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeChunkPlan {
    pub k_steps: usize,
    pub need_preempt: bool,
    pub did_h2d: bool,
    pub h2d_bytes: usize,
    pub n_active: usize,
    pub bucket: usize,
}

#[inline]
pub fn choose_chunk_steps(n_active: usize, has_eos_or_stop: bool, has_pending: bool, max_safe_steps: usize) -> usize {
    if max_safe_steps <= 1 {
        return 1;
    }
    if !has_eos_or_stop {
        return 32.min(max_safe_steps);
    }
    let target = if has_pending {
        if n_active >= 8 { 4 } else { 2 }
    } else if n_active >= 16 {
        16
    } else if n_active >= 4 {
        8
    } else {
        4
    };
    target.min(max_safe_steps)
}

pub struct HostScheduler {
    pub max_slots: usize,
    pub max_seq_len: usize,
    pub use_paged: bool,
    pub num_blocks: usize,
    pub block_size: usize,
    pub max_blocks_per_seq: usize,
    pub layout: PackedControlLayout,
    pub slab: Option<PackedSlabBinding>,

    pub slots: Vec<SlotEntry>,
    pub active_lanes: Vec<usize>,
    pub free_slots: Vec<usize>,

    pub block_free: Vec<i32>,
    pub block_refcount: Vec<u32>,
    pub slot_blocks: Vec<i32>,
    pub slot_block_len: Vec<usize>,
    pub bt_dirty: bool,
    pub bt_dirty_max_slot: usize,

    pub reqs: Vec<ReqEntry>,
    pub pending_idx: usize,
    pub retry_queue: VecDeque<usize>,
    pub max_new: usize,
    pub eos_ids: Vec<i64>,
    pub stop_token_seqs: Vec<Vec<i64>>,
    pub growth_reserve_frac: f64,

    pub(crate) scratch_x: Vec<i64>,
    pub(crate) scratch_pos: Vec<i64>,
    pub(crate) scratch_slots: Vec<i64>,
    pub(crate) scratch_kvlens: Vec<i64>,
    pub(crate) scratch_rem: Vec<i64>,
    pub(crate) scratch_next_active: Vec<usize>,

    pub prefix_cache: Option<HeterogeneousPrefixPool>,
}

impl HostScheduler {
    pub fn new(
        max_slots: usize,
        max_seq_len: usize,
        use_paged: bool,
        num_blocks: usize,
        block_size: usize,
    ) -> Result<Self, String> {
        if max_slots == 0 || max_seq_len == 0 {
            return Err("max_slots and max_seq_len must be positive".to_string());
        }
        if use_paged && block_size == 0 {
            return Err("block_size must be positive when paged mode is enabled".to_string());
        }
        let eff_bs = if use_paged { block_size } else { 1 };
        let max_blocks_per_seq = if use_paged { (max_seq_len + eff_bs - 1) / eff_bs } else { 0 };
        let layout = PackedControlLayout::new(max_slots, max_blocks_per_seq, use_paged);
        let rs = layout.row_stride;
        let eff_blocks = if use_paged { num_blocks } else { 0 };
        Ok(Self {
            max_slots,
            max_seq_len,
            use_paged,
            num_blocks: eff_blocks,
            block_size: eff_bs,
            max_blocks_per_seq,
            layout,
            slab: None,
            slots: vec![SlotEntry::default(); max_slots],
            active_lanes: Vec::with_capacity(max_slots),
            free_slots: (0..max_slots).rev().collect(),
            block_free: (0..eff_blocks).rev().map(|b| b as i32).collect(),
            block_refcount: vec![0u32; eff_blocks],
            slot_blocks: vec![0i32; max_slots * max_blocks_per_seq],
            slot_block_len: vec![0usize; max_slots],
            bt_dirty: false,
            bt_dirty_max_slot: 0,
            reqs: Vec::new(),
            pending_idx: 0,
            retry_queue: VecDeque::new(),
            max_new: 0,
            eos_ids: Vec::new(),
            stop_token_seqs: Vec::new(),
            growth_reserve_frac: 0.50,
            scratch_x: vec![0i64; rs],
            scratch_pos: vec![0i64; rs],
            scratch_slots: vec![-1i64; rs],
            scratch_kvlens: vec![1i64; rs],
            scratch_rem: vec![0i64; rs],
            scratch_next_active: Vec::with_capacity(max_slots),
            prefix_cache: None,
        })
    }

    pub fn bind_slab(
        &mut self,
        host_ptr: usize,
        ring_slots: usize,
        gpu_ptr: usize,
        is_cuda: bool,
        device_index: i32,
    ) -> Result<(), String> {
        let align = std::mem::align_of::<i64>();
        if host_ptr == 0 || host_ptr % align != 0 {
            return Err("host_ptr must be non-null and 8-byte aligned".to_string());
        }
        if is_cuda && (gpu_ptr == 0 || gpu_ptr % align != 0) {
            return Err("gpu_ptr must be non-null and 8-byte aligned on CUDA".to_string());
        }
        self.slab = Some(PackedSlabBinding::new(self.layout, host_ptr, ring_slots, gpu_ptr, is_cuda, device_index)?);
        Ok(())
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        !self.retry_queue.is_empty() || self.pending_idx < self.reqs.len()
    }

    #[inline]
    pub fn is_eos(&self, tok: i64) -> bool {
        self.eos_ids.binary_search(&tok).is_ok()
    }

    #[inline]
    pub(crate) fn matches_stop_seq(&self, gen: &[i64]) -> bool {
        self.stop_token_seqs.iter().any(|seq| !seq.is_empty() && gen.ends_with(seq.as_slice()))
    }

    #[inline]
    pub(crate) fn est_growth(&self, cur_len: usize, gen_len: usize, cur_blks: usize) -> usize {
        if !self.use_paged {
            return 0;
        }
        let rem_t = self.max_new.saturating_sub(gen_len).min(self.max_seq_len.saturating_sub(cur_len));
        if rem_t == 0 { 0 } else { self.blocks_needed(cur_len + rem_t).saturating_sub(cur_blks) }
    }

    pub fn reset_session(
        &mut self,
        prompt_lens: &[usize],
        max_new: usize,
        eos_ids: &[i64],
        stop_token_seqs: Vec<Vec<i64>>,
        eff_max_batch: usize,
        stream_ptr: usize,
    ) -> Result<(), String> {
        let cap_slots = eff_max_batch.clamp(1, self.max_slots);
        if self.prefix_cache.is_some() {
            for s in 0..self.max_slots {
                self.free_slot_blocks(s);
            }
        } else {
            self.reset_blocks_all(stream_ptr)?;
        }
        self.slots.fill(SlotEntry::default());
        self.active_lanes.clear();
        self.free_slots = (0..cap_slots).rev().collect();
        self.reqs.clear();
        self.reqs.reserve(prompt_lens.len());
        for &pl in prompt_lens {
            if pl == 0 {
                return Err("Prompt must contain at least one token".to_string());
            }
            if pl > self.max_seq_len {
                return Err(format!("Prompt length {pl} exceeds max_seq_len {}", self.max_seq_len));
            }
            self.reqs.push(ReqEntry {
                orig_prompt_len: pl,
                retry_prompt_len: pl,
                prior_gen_len: 0,
                orig_tokens: Vec::new(),
                cur_tokens: Vec::new(),
                gen_tokens: Vec::with_capacity(max_new),
                done: false,
            });
        }
        self.pending_idx = 0;
        self.retry_queue.clear();
        self.max_new = max_new;
        self.eos_ids.clear();
        self.eos_ids.extend_from_slice(eos_ids);
        self.eos_ids.sort_unstable();
        self.eos_ids.dedup();
        self.stop_token_seqs = stop_token_seqs.into_iter().filter(|s| !s.is_empty()).collect();
        self.growth_reserve_frac = 0.50;
        Ok(())
    }

    pub fn set_session_tokens(&mut self, prompt_tokens: Vec<Vec<i64>>) -> Result<(), String> {
        if prompt_tokens.len() != self.reqs.len() {
            return Err("prompt_tokens length does not match session request count".to_string());
        }
        for (req, toks) in self.reqs.iter_mut().zip(prompt_tokens.into_iter()) {
            if toks.len() != req.orig_prompt_len {
                return Err(format!("prompt token len {} != declared orig_prompt_len {}", toks.len(), req.orig_prompt_len));
            }
            req.cur_tokens = toks.clone();
            req.orig_tokens = toks;
        }
        Ok(())
    }

    #[inline]
    fn pad_scratch(&mut self, n_active: usize, bucket: usize) {
        for j in n_active..bucket {
            self.scratch_x[j] = 0;
            self.scratch_pos[j] = 0;
            self.scratch_slots[j] = -1;
            self.scratch_kvlens[j] = 1;
            self.scratch_rem[j] = 0;
        }
    }

    fn fill_decode_scratch(&mut self, bucket: usize) -> Result<(), String> {
        let n_active = self.active_lanes.len();
        if bucket < n_active || bucket > self.layout.row_stride {
            return Err(format!("invalid bucket {bucket} for n_active={n_active}, row_stride={}", self.layout.row_stride));
        }
        for (j, &sid) in self.active_lanes.iter().enumerate() {
            let entry = &self.slots[sid];
            if entry.active_refcount != 1 {
                return Err(format!("invariant violation: active slot {sid} has refcount {} != 1 before write", entry.active_refcount));
            }
            let req = &self.reqs[entry.req_idx];
            let rem = self.max_new.saturating_sub(req.gen_tokens.len()).min(self.max_seq_len.saturating_sub(entry.cur_pos)) as i64;
            self.scratch_x[j] = entry.cur_tok;
            self.scratch_pos[j] = entry.cur_pos as i64;
            self.scratch_slots[j] = sid as i64;
            self.scratch_kvlens[j] = (entry.cur_pos + 1) as i64;
            self.scratch_rem[j] = rem;
        }
        self.pad_scratch(n_active, bucket);
        Ok(())
    }

    fn flush_slab_header(&mut self, bucket: usize, stream_ptr: usize) -> Result<usize, String> {
        let h2d_bytes = if let Some(slab) = self.slab.as_mut() {
            if slab.is_bound() {
                let rows = [
                    &self.scratch_x[..bucket],
                    &self.scratch_pos[..bucket],
                    &self.scratch_slots[..bucket],
                    &self.scratch_kvlens[..bucket],
                    &self.scratch_rem[..bucket],
                ];
                unsafe { slab.flush_header_and_bt(bucket, rows, &self.slot_blocks, self.bt_dirty, self.bt_dirty_max_slot, stream_ptr)? }
            } else {
                0
            }
        } else {
            0
        };
        self.bt_dirty = false;
        self.bt_dirty_max_slot = 0;
        Ok(h2d_bytes)
    }

    pub fn prepare_decode_chunk(
        &mut self,
        bucket: usize,
        resident_valid: bool,
        multi_step: bool,
        stream_ptr: usize,
    ) -> Result<DecodeChunkPlan, String> {
        let n_active = self.active_lanes.len();
        if n_active == 0 {
            return Ok(DecodeChunkPlan { k_steps: 0, need_preempt: false, did_h2d: false, h2d_bytes: 0, n_active: 0, bucket });
        }
        let mut k_steps = if multi_step {
            let min_rem = self
                .active_lanes
                .iter()
                .map(|&sid| {
                    let e = &self.slots[sid];
                    self.max_new.saturating_sub(self.reqs[e.req_idx].gen_tokens.len()).min(self.max_seq_len.saturating_sub(e.cur_pos))
                })
                .min()
                .unwrap_or(1);
            choose_chunk_steps(n_active, !self.eos_ids.is_empty() || !self.stop_token_seqs.is_empty(), self.has_pending(), min_rem)
        } else {
            1
        };

        if self.use_paged {
            while k_steps > 1 {
                let need_extra: usize = self
                    .active_lanes
                    .iter()
                    .map(|&sid| self.blocks_needed(self.slots[sid].cur_pos + k_steps).saturating_sub(self.slot_block_len[sid]))
                    .sum();
                if need_extra <= self.block_free.len() || need_extra <= self.available_blocks() {
                    break;
                }
                k_steps = 1.max(k_steps / 2);
            }
            for i in 0..n_active {
                let sid = self.active_lanes[i];
                let target_len = self.slots[sid].cur_pos + k_steps;
                if !self.ensure_blocks(sid, target_len)? {
                    return Ok(DecodeChunkPlan { k_steps: 0, need_preempt: true, did_h2d: false, h2d_bytes: 0, n_active, bucket });
                }
            }
        }

        let h2d_bytes = if !resident_valid {
            self.fill_decode_scratch(bucket)?;
            self.flush_slab_header(bucket, stream_ptr)?
        } else if self.use_paged && self.bt_dirty {
            self.sync_block_table_only(stream_ptr)?
        } else {
            0
        };
        Ok(DecodeChunkPlan { k_steps, need_preempt: false, did_h2d: h2d_bytes > 0, h2d_bytes, n_active, bucket })
    }

    pub fn prepare_single_step(
        &mut self,
        tokens: &[i64],
        slot_ids: &[i64],
        positions: &[i64],
        bucket: usize,
        stream_ptr: usize,
    ) -> Result<usize, String> {
        let n_active = slot_ids.len();
        if tokens.len() != n_active || positions.len() != n_active {
            return Err("mismatched tokens/slot_ids/positions lengths".to_string());
        }
        if bucket < n_active || bucket > self.layout.row_stride {
            return Err(format!("invalid bucket {bucket} for n_active={n_active}"));
        }
        for j in 0..n_active {
            let (sid, pos) = (slot_ids[j], positions[j]);
            if sid >= 0 {
                if pos < 0 {
                    return Err(format!("negative position {pos} for active slot {sid}"));
                }
                let p_u = pos as usize;
                let target = p_u.checked_add(1).ok_or_else(|| format!("position overflow {pos}"))?;
                if self.use_paged {
                    let s_u = sid as usize;
                    if !self.ensure_blocks(s_u, target)? {
                        return Err(format!("Insufficient paged KV blocks for slot {sid} pos {pos}"));
                    }
                    let pb = self.slot_blocks[s_u * self.max_blocks_per_seq + (p_u / self.block_size)] as usize;
                    if self.block_refcount[pb] != 1 {
                        return Err(format!(
                            "invariant violation: single-step write to slot {sid} block {pb} requires exclusive refcount == 1, got {}",
                            self.block_refcount[pb]
                        ));
                    }
                }
            }
            self.scratch_x[j] = tokens[j];
            self.scratch_pos[j] = pos;
            self.scratch_slots[j] = sid;
            self.scratch_kvlens[j] = pos + 1;
            self.scratch_rem[j] = 1;
        }
        self.pad_scratch(n_active, bucket);
        self.flush_slab_header(bucket, stream_ptr)
    }

    pub fn prepare_and_launch_single_step(
        &mut self,
        tokens: &[i64],
        slot_ids: &[i64],
        positions: &[i64],
        bucket: usize,
        graph_exec: usize,
        stream_ptr: usize,
    ) -> Result<usize, String> {
        let dev_idx = self.slab.as_ref().map(|s| s.device_index).unwrap_or(-1);
        let _dev_guard = cuda_ffi::DeviceGuard::new(dev_idx)?;
        let h2d = self.prepare_single_step(tokens, slot_ids, positions, bucket, stream_ptr)?;
        cuda_ffi::graph_launch(graph_exec, stream_ptr)?;
        Ok(h2d)
    }

    /// # Safety
    /// `cpu_out_host_ptr` must be 8-byte aligned and point to at least `cpu_out_nbytes` readable bytes.
    pub unsafe fn consume_chunk_host_ptr(
        &mut self,
        cpu_out_host_ptr: usize,
        cpu_out_nbytes: usize,
        k_steps: usize,
        row_stride_cols: usize,
    ) -> Result<(bool, bool), String> {
        let n_active = self.active_lanes.len();
        if row_stride_cols < n_active {
            return Err(format!("row_stride_cols {row_stride_cols} smaller than active lanes {n_active}"));
        }
        let out_bytes = k_steps
            .checked_mul(row_stride_cols)
            .and_then(|v| v.checked_mul(std::mem::size_of::<i64>()))
            .ok_or_else(|| "chunk output buffer byte size overflow".to_string())?;
        if out_bytes > 0
            && (cpu_out_host_ptr == 0
                || cpu_out_host_ptr % std::mem::align_of::<i64>() != 0
                || cpu_out_nbytes < out_bytes)
        {
            return Err(format!("invalid cpu_out host buffer: ptr={cpu_out_host_ptr:#x}, nbytes={cpu_out_nbytes} < {out_bytes}"));
        }
        let base = cpu_out_host_ptr as *const i64;
        self.scratch_next_active.clear();
        let (mut freed, mut any_done) = (false, false);

        for j in 0..n_active {
            let sid = self.active_lanes[j];
            let req_idx = self.slots[sid].req_idx;
            let (mut cur_pos, mut cur_tok, mut lane_done) = (self.slots[sid].cur_pos, self.slots[sid].cur_tok, false);

            for step_k in 0..k_steps {
                let tok = *base.add(step_k * row_stride_cols + j);
                if tok < 0 {
                    any_done = true;
                    break;
                }
                self.reqs[req_idx].gen_tokens.push(tok);
                let hit_len = self.reqs[req_idx].gen_tokens.len() >= self.max_new;
                let hit_eos = self.is_eos(tok);
                let hit_stop = !hit_eos && !hit_len && self.matches_stop_seq(&self.reqs[req_idx].gen_tokens);
                if hit_len || hit_eos || hit_stop {
                    self.reqs[req_idx].done = true;
                    self.release_slot(sid);
                    freed = true;
                    any_done = true;
                    lane_done = true;
                    break;
                }
                let next_pos = cur_pos + 1;
                if next_pos >= self.max_seq_len {
                    return Err(format!("Sequence length {next_pos} exceeded max_seq_len {}", self.max_seq_len));
                }
                cur_tok = tok;
                cur_pos = next_pos;
            }
            if !lane_done {
                self.slots[sid].cur_tok = cur_tok;
                self.slots[sid].cur_pos = cur_pos;
                self.scratch_next_active.push(sid);
            }
        }
        std::mem::swap(&mut self.active_lanes, &mut self.scratch_next_active);
        if freed && self.retry_queue.is_empty() {
            self.growth_reserve_frac = (self.growth_reserve_frac - 0.01).max(0.35);
        }
        Ok((freed, !any_done && !freed))
    }

    pub fn consume_single_step_tokens(&mut self, next_tokens: &[i64]) -> Result<bool, String> {
        if next_tokens.len() < self.active_lanes.len() {
            return Err("next_tokens shorter than active lanes".to_string());
        }
        let (freed, _) = unsafe {
            self.consume_chunk_host_ptr(next_tokens.as_ptr() as usize, std::mem::size_of_val(next_tokens), 1, next_tokens.len())?
        };
        Ok(freed)
    }

    pub fn active_snapshot(&self) -> Vec<(usize, usize, i64, usize, usize)> {
        self.active_lanes
            .iter()
            .map(|&sid| {
                let s = &self.slots[sid];
                (s.req_idx, sid, s.cur_tok, s.cur_pos, self.reqs[s.req_idx].gen_tokens.len())
            })
            .collect()
    }

    pub fn results(&self) -> Vec<Vec<i64>> {
        self.reqs.iter().map(|r| r.gen_tokens.clone()).collect()
    }
}
