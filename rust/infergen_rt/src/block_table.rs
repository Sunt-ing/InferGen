use crate::scheduler::HostScheduler;

impl HostScheduler {
    #[inline]
    pub fn blocks_needed(&self, seq_len: usize) -> usize {
        if !self.use_paged || seq_len == 0 {
            return 0;
        }
        (seq_len + self.block_size - 1) / self.block_size
    }

    #[inline]
    pub fn num_free_blocks(&self) -> usize {
        self.block_free.len()
    }

    #[inline]
    pub fn slot_block_count(&self, slot: usize) -> usize {
        self.slot_block_len.get(slot).copied().unwrap_or(0)
    }

    pub fn block_table_row(&self, slot: usize) -> Vec<i32> {
        if !self.use_paged || slot >= self.max_slots {
            return Vec::new();
        }
        let n = self.slot_block_len[slot];
        let base = slot * self.max_blocks_per_seq;
        self.slot_blocks[base..base + n].to_vec()
    }

    pub fn reset_blocks_all(&mut self, stream_ptr: usize) -> Result<(), String> {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.clear(&mut self.block_refcount, &mut self.block_free)?;
        }
        if !self.use_paged {
            return Ok(());
        }
        self.block_free.clear();
        for b in (0..self.num_blocks).rev() {
            self.block_free.push(b as i32);
        }
        self.block_refcount.fill(0);
        self.slot_blocks.fill(0);
        self.slot_block_len.fill(0);
        self.bt_dirty = true;
        self.bt_dirty_max_slot = self.max_slots.saturating_sub(1);
        self.sync_block_table_only(stream_ptr)?;
        Ok(())
    }

    pub fn ensure_blocks(&mut self, slot: usize, target_seq_len: usize) -> Result<bool, String> {
        if !self.use_paged {
            return Ok(true);
        }
        if slot >= self.max_slots {
            return Err(format!("slot {slot} out of range (max_slots={})", self.max_slots));
        }
        let need = self.blocks_needed(target_seq_len);
        if need > self.max_blocks_per_seq {
            return Err(format!(
                "target_seq_len {target_seq_len} requires {need} blocks exceeding max_blocks_per_seq {}",
                self.max_blocks_per_seq
            ));
        }
        let cur = self.slot_block_len[slot];
        if need <= cur {
            return Ok(true);
        }
        let add = need - cur;
        if add > self.block_free.len() {
            if let Some(pc) = self.prefix_cache.as_mut() {
                pc.evict_lru_leaves_for_blocks(add, &mut self.block_refcount, &mut self.block_free);
            }
            if add > self.block_free.len() {
                return Ok(false);
            }
        }
        let row_base = slot * self.max_blocks_per_seq;
        for i in 0..add {
            let blk = self.block_free.pop().unwrap();
            let b_idx = blk as usize;
            debug_assert_eq!(self.block_refcount[b_idx], 0);
            self.block_refcount[b_idx] = 1;
            self.slot_blocks[row_base + cur + i] = blk;
        }
        self.slot_block_len[slot] = need;
        self.bt_dirty = true;
        if slot > self.bt_dirty_max_slot {
            self.bt_dirty_max_slot = slot;
        }
        Ok(true)
    }

    pub fn ensure_exclusive_blocks(&mut self, slot: usize, target_seq_len: usize) -> Result<bool, String> {
        if !self.use_paged {
            return Ok(true);
        }
        if slot >= self.max_slots {
            return Err(format!("slot {slot} out of range (max_slots={})", self.max_slots));
        }
        let cur = self.slot_block_len[slot];
        let row_base = slot * self.max_blocks_per_seq;
        let has_shared = (0..cur).any(|i| {
            let pb = self.slot_blocks[row_base + i] as usize;
            self.block_refcount.get(pb).copied().unwrap_or(0) > 1
        });
        if has_shared {
            self.free_slot_blocks(slot);
        }
        if !self.ensure_blocks(slot, target_seq_len)? {
            return Ok(false);
        }
        let new_len = self.slot_block_len[slot];
        for i in 0..new_len {
            let pb = self.slot_blocks[row_base + i] as usize;
            if self.block_refcount[pb] != 1 {
                return Err(format!(
                    "invariant violation: slot {slot} block {pb} write requires exclusive refcount == 1, got {}",
                    self.block_refcount[pb]
                ));
            }
        }
        Ok(true)
    }

    pub fn free_slot_blocks(&mut self, slot: usize) {
        if !self.use_paged || slot >= self.max_slots {
            return;
        }
        let n = self.slot_block_len[slot];
        if n == 0 {
            return;
        }
        let row_base = slot * self.max_blocks_per_seq;
        for i in (0..n).rev() {
            let blk = self.slot_blocks[row_base + i];
            let b_idx = blk as usize;
            debug_assert!(self.block_refcount[b_idx] >= 1);
            self.block_refcount[b_idx] -= 1;
            if self.block_refcount[b_idx] == 0 {
                self.block_free.push(blk);
            }
        }
        self.slot_block_len[slot] = 0;
    }

    pub fn sync_block_table_only(&mut self, stream_ptr: usize) -> Result<usize, String> {
        if !self.use_paged || !self.bt_dirty {
            return Ok(0);
        }
        let copied = if let Some(slab) = self.slab.as_mut() {
            if slab.is_bound() {
                unsafe {
                    slab.sync_block_table_only_h2d(
                        &self.slot_blocks,
                        self.bt_dirty_max_slot,
                        stream_ptr,
                    )?
                }
            } else {
                0
            }
        } else {
            0
        };
        self.bt_dirty = false;
        self.bt_dirty_max_slot = 0;
        Ok(copied)
    }
}
