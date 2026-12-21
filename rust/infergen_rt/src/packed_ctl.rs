//! 64-byte aligned control-plane layout shared identically between pinned host staging ring and GPU slab:
//!   Rows 0..4 (i64[5, row_stride]): input_ids, positions, slot_ids, kv_lens, step_rem
//!   Tail (64B-aligned at bt_byte_offset): block_table (i32[max_slots * max_blocks_per_seq])

use crate::cuda_ffi;

pub const CTL_HEADER_ROWS: usize = 5;
pub const ROW_INPUT_IDS: usize = 0;
pub const ROW_POSITIONS: usize = 1;
pub const ROW_SLOT_IDS: usize = 2;
pub const ROW_KV_LENS: usize = 3;
pub const ROW_STEP_REM: usize = 4;

#[inline]
pub fn align_up(n: usize, align: usize) -> usize {
    if align == 0 { n } else { (n + align - 1) / align * align }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedControlLayout {
    pub max_slots: usize,
    pub row_stride: usize,
    pub max_blocks_per_seq: usize,
    pub use_paged: bool,
    pub header_bytes: usize,
    pub bt_byte_offset: usize,
    pub bt_bytes: usize,
    pub total_bytes: usize,
}

impl PackedControlLayout {
    pub fn new(max_slots: usize, max_blocks_per_seq: usize, use_paged: bool) -> Self {
        let row_stride = align_up(max_slots.max(1), 8);
        let header_bytes = CTL_HEADER_ROWS * row_stride * std::mem::size_of::<i64>();
        let bt_byte_offset = align_up(header_bytes, 64);
        let bt_bytes = if use_paged { max_slots * max_blocks_per_seq * std::mem::size_of::<i32>() } else { 0 };
        let total_bytes = align_up(bt_byte_offset + bt_bytes, 64);
        Self { max_slots, row_stride, max_blocks_per_seq, use_paged, header_bytes, bt_byte_offset, bt_bytes, total_bytes }
    }

    #[inline]
    pub fn single_h2d_bytes(&self, bt_dirty: bool, bt_dirty_max_slot: usize) -> usize {
        if !self.use_paged || !bt_dirty || self.max_blocks_per_seq == 0 {
            return self.header_bytes;
        }
        let rows = (bt_dirty_max_slot + 1).min(self.max_slots);
        self.bt_byte_offset + rows * self.max_blocks_per_seq * std::mem::size_of::<i32>()
    }
}

#[derive(Debug)]
pub struct PackedSlabBinding {
    pub layout: PackedControlLayout,
    pub host_ptr: usize,
    pub ring_slots: usize,
    ring_cursor: usize,
    ring_events: Vec<usize>,
    ring_armed: Vec<bool>,
    pub gpu_ptr: usize,
    pub is_cuda: bool,
    pub device_index: i32,
}

impl Drop for PackedSlabBinding {
    fn drop(&mut self) {
        let _dev_guard = cuda_ffi::DeviceGuard::new(self.device_index).ok();
        for (idx, ev) in self.ring_events.drain(..).enumerate() {
            if self.ring_armed.get(idx).copied().unwrap_or(false) {
                let _ = cuda_ffi::event_synchronize(ev);
            }
            cuda_ffi::event_destroy(ev);
        }
    }
}

impl PackedSlabBinding {
    pub fn new(
        layout: PackedControlLayout,
        host_ptr: usize,
        ring_slots: usize,
        gpu_ptr: usize,
        is_cuda: bool,
        device_index: i32,
    ) -> Result<Self, String> {
        let slots = ring_slots.max(1);
        let eff_dev = if is_cuda && gpu_ptr != 0 { device_index } else { -1 };
        let mut ring_events = Vec::new();
        let mut ring_armed = Vec::new();
        if is_cuda && gpu_ptr != 0 {
            let _dev_guard = cuda_ffi::DeviceGuard::new(eff_dev)?;
            ring_events.reserve(slots);
            ring_armed.resize(slots, false);
            for _ in 0..slots {
                match cuda_ffi::event_create_no_timing() {
                    Ok(ev) => ring_events.push(ev),
                    Err(e) => {
                        for old in ring_events.drain(..) {
                            cuda_ffi::event_destroy(old);
                        }
                        return Err(e);
                    }
                }
            }
        }
        Ok(Self {
            layout, host_ptr, ring_slots: slots, ring_cursor: 0,
            ring_events, ring_armed, gpu_ptr, is_cuda, device_index: eff_dev,
        })
    }

    #[inline]
    pub fn is_bound(&self) -> bool {
        self.host_ptr != 0
    }

    fn acquire_staging_slot(&mut self) -> Result<(usize, usize), String> {
        let slot = self.ring_cursor;
        self.ring_cursor = (slot + 1) % self.ring_slots;
        if self.is_cuda && slot < self.ring_events.len() && self.ring_armed[slot] {
            cuda_ffi::event_synchronize(self.ring_events[slot])?;
            self.ring_armed[slot] = false;
        }
        Ok((slot, self.host_ptr + slot * self.layout.total_bytes))
    }

    fn record_staging_slot(&mut self, slot: usize, stream_ptr: usize) -> Result<(), String> {
        if self.is_cuda && slot < self.ring_events.len() {
            cuda_ffi::event_record(self.ring_events[slot], stream_ptr)?;
            self.ring_armed[slot] = true;
        }
        Ok(())
    }

    /// # Safety
    /// `slot_host_ptr` must be 8-byte aligned and point to at least `layout.total_bytes` writable bytes.
    unsafe fn write_block_table_at(&self, slot_host_ptr: usize, flat_bt: &[i32], dirty_max_slot: usize) {
        if !self.layout.use_paged || self.layout.max_blocks_per_seq == 0 {
            return;
        }
        let rows = (dirty_max_slot + 1).min(self.layout.max_slots);
        let n_elems = rows * self.layout.max_blocks_per_seq;
        debug_assert!(n_elems <= flat_bt.len());
        let dst = (slot_host_ptr as *mut u8).add(self.layout.bt_byte_offset) as *mut i32;
        std::ptr::copy_nonoverlapping(flat_bt.as_ptr(), dst, n_elems);
    }

    /// # Safety
    /// `host_ptr` must be 8-byte aligned and point to at least `ring_slots * layout.total_bytes` writable bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flush_header_and_bt(
        &mut self,
        bucket: usize,
        rows: [&[i64]; CTL_HEADER_ROWS],
        flat_bt: &[i32],
        bt_dirty: bool,
        bt_dirty_max_slot: usize,
        stream_ptr: usize,
    ) -> Result<usize, String> {
        let _dev_guard = cuda_ffi::DeviceGuard::new(self.device_index)?;
        let (slot, slot_host_ptr) = self.acquire_staging_slot()?;
        let rs = self.layout.row_stride;
        let base = slot_host_ptr as *mut i64;
        for (r_idx, vals) in rows.iter().enumerate() {
            let n = vals.len().min(bucket);
            std::ptr::copy_nonoverlapping(vals.as_ptr(), base.add(r_idx * rs), n);
        }
        if self.layout.use_paged && bt_dirty {
            self.write_block_table_at(slot_host_ptr, flat_bt, bt_dirty_max_slot);
        }
        let copy_bytes = self.layout.single_h2d_bytes(bt_dirty, bt_dirty_max_slot);
        if self.is_cuda && self.gpu_ptr != 0 && slot_host_ptr != 0 {
            cuda_ffi::memcpy_h2d_async(self.gpu_ptr, slot_host_ptr, copy_bytes, stream_ptr)?;
            self.record_staging_slot(slot, stream_ptr)?;
            return Ok(copy_bytes);
        }
        Ok(0)
    }

    /// # Safety
    /// `host_ptr` must be 8-byte aligned and point to at least `ring_slots * layout.total_bytes` writable bytes.
    pub unsafe fn sync_block_table_only_h2d(
        &mut self,
        flat_bt: &[i32],
        dirty_max_slot: usize,
        stream_ptr: usize,
    ) -> Result<usize, String> {
        if !self.layout.use_paged || self.layout.max_blocks_per_seq == 0 {
            return Ok(0);
        }
        let _dev_guard = cuda_ffi::DeviceGuard::new(self.device_index)?;
        let (slot, slot_host_ptr) = self.acquire_staging_slot()?;
        self.write_block_table_at(slot_host_ptr, flat_bt, dirty_max_slot);
        let rows = (dirty_max_slot + 1).min(self.layout.max_slots);
        let copy_bytes = rows * self.layout.max_blocks_per_seq * std::mem::size_of::<i32>();
        if self.is_cuda && self.gpu_ptr != 0 && slot_host_ptr != 0 && copy_bytes > 0 {
            cuda_ffi::memcpy_h2d_async(
                self.gpu_ptr + self.layout.bt_byte_offset,
                slot_host_ptr + self.layout.bt_byte_offset,
                copy_bytes,
                stream_ptr,
            )?;
            self.record_staging_slot(slot, stream_ptr)?;
            return Ok(copy_bytes);
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_alignment_and_ring_advance() {
        let l = PackedControlLayout::new(4, 4, true);
        assert_eq!(l.row_stride, 8);
        assert_eq!(l.header_bytes, 5 * 8 * 8);
        assert_eq!(l.bt_byte_offset % 64, 0);
        assert_eq!(l.total_bytes % 64, 0);
        assert_eq!(l.single_h2d_bytes(false, 0), l.header_bytes);
        assert_eq!(l.single_h2d_bytes(true, 1), l.bt_byte_offset + 8 * 4);

        let slot_u64s = l.total_bytes / 8;
        let mut backing = vec![0u64; 3 * slot_u64s];
        let mut b = PackedSlabBinding::new(l, backing.as_mut_ptr() as usize, 3, 0, false, -1).unwrap();
        let bt = vec![100i32, 101, 0, 0, 200, 201, 202, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        unsafe {
            b.flush_header_and_bt(4, [&[10, 20, 0, 0], &[5, 6, 0, 0], &[1, 3, -1, -1], &[6, 7, 1, 1], &[8, 9, 0, 0]], &bt, true, 1, 0).unwrap();
            b.flush_header_and_bt(4, [&[30, 40, 0, 0], &[7, 8, 0, 0], &[1, 3, -1, -1], &[8, 9, 1, 1], &[7, 8, 0, 0]], &bt, false, 0, 0).unwrap();
        }
        let rs = l.row_stride;
        let s0 = unsafe { std::slice::from_raw_parts(backing.as_ptr() as *const i64, l.header_bytes / 8) };
        assert_eq!(&s0[ROW_INPUT_IDS * rs..ROW_INPUT_IDS * rs + 4], &[10, 20, 0, 0]);
        assert_eq!(&s0[ROW_SLOT_IDS * rs..ROW_SLOT_IDS * rs + 4], &[1, 3, -1, -1]);
        let bt_v = unsafe { std::slice::from_raw_parts((backing.as_ptr() as *const u8).add(l.bt_byte_offset) as *const i32, 8) };
        assert_eq!(bt_v, &[100, 101, 0, 0, 200, 201, 202, 0]);
        let s1 = unsafe { std::slice::from_raw_parts(backing.as_ptr().add(slot_u64s) as *const i64, l.header_bytes / 8) };
        assert_eq!(&s1[ROW_INPUT_IDS * rs..ROW_INPUT_IDS * rs + 4], &[30, 40, 0, 0]);
    }
}
