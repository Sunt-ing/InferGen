use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::cuda_ffi;
use crate::packed_ctl;
use crate::scheduler::HostScheduler;

fn extract_tensor_buf(
    obj: &Bound<'_, PyAny>,
    expect_cuda: Option<bool>,
    expect_int64: bool,
    name: &str,
) -> PyResult<(usize, usize)> {
    if !obj.call_method0("is_contiguous")?.extract::<bool>()? {
        return Err(PyValueError::new_err(format!("{name} tensor must be contiguous")));
    }
    if let Some(want_cuda) = expect_cuda {
        let is_cuda: bool = obj.getattr("is_cuda")?.extract()?;
        if is_cuda != want_cuda {
            return Err(PyValueError::new_err(format!("{name} tensor device mismatch: expected is_cuda={want_cuda}, got {is_cuda}")));
        }
    }
    if expect_int64 {
        let dtype_obj = obj.getattr("dtype")?;
        let dtype_str = dtype_obj.str()?;
        if dtype_str.to_str()? != "torch.int64" {
            return Err(PyValueError::new_err(format!("{name} tensor dtype mismatch: expected torch.int64, got {}", dtype_str.to_str()?)));
        }
    }
    Ok((obj.call_method0("data_ptr")?.extract()?, obj.getattr("nbytes")?.extract()?))
}

#[pyclass(name = "RustHostScheduler")]
pub struct PyHostScheduler {
    inner: HostScheduler,
    _host_slab_ref: Option<Py<PyAny>>,
    _gpu_slab_ref: Option<Py<PyAny>>,
}

#[pymethods]
impl PyHostScheduler {
    #[new]
    #[pyo3(signature = (max_slots, max_seq_len, use_paged, num_blocks, block_size))]
    fn new(max_slots: usize, max_seq_len: usize, use_paged: bool, num_blocks: usize, block_size: usize) -> PyResult<Self> {
        let inner = HostScheduler::new(max_slots, max_seq_len, use_paged, num_blocks, block_size).map_err(PyValueError::new_err)?;
        Ok(Self { inner, _host_slab_ref: None, _gpu_slab_ref: None })
    }

    fn layout_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let l = self.inner.layout;
        let d = PyDict::new_bound(py);
        d.set_item("max_slots", l.max_slots)?;
        d.set_item("row_stride", l.row_stride)?;
        d.set_item("max_blocks_per_seq", l.max_blocks_per_seq)?;
        d.set_item("use_paged", l.use_paged)?;
        d.set_item("header_rows", packed_ctl::CTL_HEADER_ROWS)?;
        d.set_item("header_bytes", l.header_bytes)?;
        d.set_item("bt_byte_offset", l.bt_byte_offset)?;
        d.set_item("bt_bytes", l.bt_bytes)?;
        d.set_item("total_bytes", l.total_bytes)?;
        Ok(d)
    }

    #[pyo3(signature = (host_slab, ring_slots, gpu_slab, is_cuda))]
    fn bind_slab(
        &mut self,
        host_slab: &Bound<'_, PyAny>,
        ring_slots: usize,
        gpu_slab: Option<&Bound<'_, PyAny>>,
        is_cuda: bool,
    ) -> PyResult<()> {
        let align = std::mem::align_of::<i64>();
        let need = self.inner.layout.total_bytes;
        let slots = ring_slots.max(1);
        let need_host = slots.checked_mul(need).ok_or_else(|| PyValueError::new_err("host ring slab byte size overflow"))?;
        let (host_ptr, host_nbytes) = extract_tensor_buf(host_slab, Some(false), false, "host_slab")?;
        if host_ptr == 0 || host_ptr % align != 0 || host_nbytes < need_host {
            return Err(PyValueError::new_err(format!("host slab invalid: ptr={host_ptr:#x}, nbytes={host_nbytes} < {need_host}")));
        }
        let (gpu_ptr, dev_idx, gpu_ref) = if is_cuda {
            let g = gpu_slab.ok_or_else(|| PyValueError::new_err("gpu_slab required when is_cuda=True"))?;
            let (gptr, gnbytes) = extract_tensor_buf(g, Some(true), false, "gpu_slab")?;
            if gptr == 0 || gptr % align != 0 || gnbytes < need {
                return Err(PyValueError::new_err(format!("gpu slab invalid: ptr={gptr:#x}, nbytes={gnbytes} < {need}")));
            }
            (gptr, g.call_method0("get_device")?.extract::<i32>()?, Some(g.clone().unbind()))
        } else {
            (0, -1, None)
        };
        self.inner.bind_slab(host_ptr, slots, gpu_ptr, is_cuda, dev_idx).map_err(PyRuntimeError::new_err)?;
        self._host_slab_ref = Some(host_slab.clone().unbind());
        self._gpu_slab_ref = gpu_ref;
        Ok(())
    }

    fn reset_blocks_all(&mut self, stream_ptr: usize) -> PyResult<()> {
        self.inner.reset_blocks_all(stream_ptr).map_err(PyRuntimeError::new_err)
    }

    fn ensure_blocks(&mut self, slot: usize, target_seq_len: usize) -> PyResult<bool> {
        self.inner.ensure_blocks(slot, target_seq_len).map_err(PyValueError::new_err)
    }

    fn ensure_exclusive_blocks(&mut self, slot: usize, target_seq_len: usize) -> PyResult<bool> {
        self.inner.ensure_exclusive_blocks(slot, target_seq_len).map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (stream_ptr=0))]
    fn abort_session(&mut self, stream_ptr: usize) -> PyResult<()> {
        self.inner.abort_session(stream_ptr).map_err(PyRuntimeError::new_err)
    }

    fn free_slot_blocks(&mut self, slot: usize) {
        self.inner.free_slot_blocks(slot);
    }

    fn sync_block_table_only(&mut self, stream_ptr: usize) -> PyResult<usize> {
        self.inner.sync_block_table_only(stream_ptr).map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (prompt_lens, max_new, eos_ids, stop_token_seqs, eff_max_batch, stream_ptr=0))]
    fn reset_session(
        &mut self,
        prompt_lens: Vec<usize>,
        max_new: usize,
        eos_ids: Vec<i64>,
        stop_token_seqs: Vec<Vec<i64>>,
        eff_max_batch: usize,
        stream_ptr: usize,
    ) -> PyResult<()> {
        self.inner.reset_session(&prompt_lens, max_new, &eos_ids, stop_token_seqs, eff_max_batch, stream_ptr).map_err(PyValueError::new_err)
    }

    fn set_session_tokens(&mut self, prompt_tokens: Vec<Vec<i64>>) -> PyResult<()> {
        self.inner.set_session_tokens(prompt_tokens).map_err(PyValueError::new_err)
    }

    fn enable_prefix_cache(&mut self, block_size: usize, requires_snapshot: bool, num_snapshot_slots: usize) -> PyResult<()> {
        self.inner.enable_prefix_cache(block_size, requires_snapshot, num_snapshot_slots).map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (stream_ptr=0))]
    fn clear_prefix_cache(&mut self, stream_ptr: usize) -> PyResult<()> {
        self.inner.clear_prefix_cache(stream_ptr).map_err(PyRuntimeError::new_err)
    }

    fn prefix_cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.prefix_cache_stats();
        let d = PyDict::new_bound(py);
        d.set_item("requests", s.requests)?;
        d.set_item("hits", s.hits)?;
        d.set_item("hit_rate", if s.requests > 0 { s.hits as f64 / s.requests as f64 } else { 0.0 })?;
        d.set_item("cached_prompt_tokens", s.cached_prompt_tokens)?;
        d.set_item("total_prompt_tokens", s.total_prompt_tokens)?;
        d.set_item("token_hit_rate", if s.total_prompt_tokens > 0 { s.cached_prompt_tokens as f64 / s.total_prompt_tokens as f64 } else { 0.0 })?;
        d.set_item("savepoints_sealed", s.savepoints_sealed)?;
        d.set_item("cow_restores", s.cow_restores)?;
        d.set_item("evictions_blocks", s.evictions_blocks)?;
        d.set_item("evictions_snapshots", s.evictions_snapshots)?;
        if let Some(pc) = self.inner.prefix_cache.as_ref() {
            d.set_item("cached_blocks", pc.cached_block_count())?;
            d.set_item("cached_snapshots", pc.cached_snapshot_count())?;
            d.set_item("free_snapshots", pc.num_free_snapshots())?;
        }
        Ok(d)
    }

    #[pyo3(signature = (snapshot_stride=512))]
    fn admit_batch_with_prefix(
        &mut self,
        snapshot_stride: usize,
    ) -> PyResult<Vec<(usize, usize, usize, bool, usize, Option<usize>, Vec<usize>)>> {
        let items = self.inner.admit_batch_with_prefix(snapshot_stride).map_err(PyValueError::new_err)?;
        Ok(items
            .into_iter()
            .map(|(a, sps)| (a.req_idx, a.slot_id, a.prompt_len, a.is_retry, a.matched_prefix_len, a.snapshot_slot, sps))
            .collect())
    }

    fn acquire_snapshot_for_write(&mut self, owner_slot: usize) -> PyResult<Option<usize>> {
        self.inner.acquire_snapshot_for_write(owner_slot).map_err(PyRuntimeError::new_err)
    }

    fn assert_snapshot_writable(&self, snap_id: usize, owner_slot: usize) -> PyResult<()> {
        self.inner.assert_snapshot_writable(snap_id, owner_slot).map_err(PyRuntimeError::new_err)
    }

    fn abort_snapshot_write(&mut self, snap_id: usize, owner_slot: usize) -> PyResult<()> {
        self.inner.abort_snapshot_write(snap_id, owner_slot).map_err(PyRuntimeError::new_err)
    }

    fn unpin_snapshot(&mut self, snap_id: usize) -> PyResult<()> {
        self.inner.unpin_snapshot(snap_id).map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (owner_slot, prefix_len, snap_slot=None))]
    fn seal_prefix_savepoint(&mut self, owner_slot: usize, prefix_len: usize, snap_slot: Option<usize>) -> PyResult<Option<usize>> {
        self.inner.seal_prefix_savepoint(owner_slot, prefix_len, snap_slot).map_err(PyRuntimeError::new_err)
    }

    fn assert_active_exclusive(&self, slot_id: usize) -> PyResult<()> {
        self.inner.assert_active_exclusive(slot_id).map_err(PyRuntimeError::new_err)
    }

    fn acquire_active_ref(&mut self, slot_id: usize) -> PyResult<u32> {
        self.inner.acquire_active_ref(slot_id).map_err(PyRuntimeError::new_err)
    }

    fn release_active_ref(&mut self, slot_id: usize) -> PyResult<u32> {
        self.inner.release_active_ref(slot_id).map_err(PyRuntimeError::new_err)
    }

    fn peek_prefix_len(&self, tokens: Vec<i64>) -> usize {
        self.inner.prefix_cache.as_ref().map(|pc| pc.peek_prefix(&tokens).matched_len).unwrap_or(0)
    }

    fn admit_batch(&mut self) -> PyResult<Vec<(usize, usize, usize, bool)>> {
        let items = self.inner.admit_batch().map_err(PyValueError::new_err)?;
        Ok(items.into_iter().map(|a| (a.req_idx, a.slot_id, a.prompt_len, a.is_retry)).collect())
    }

    fn on_prefill_tokens(&mut self, req_ids: Vec<usize>, slot_ids: Vec<usize>, first_tokens: Vec<i64>) -> PyResult<()> {
        self.inner.on_prefill_tokens(&req_ids, &slot_ids, &first_tokens).map_err(PyValueError::new_err)
    }

    fn preempt_one(&mut self) -> PyResult<(usize, usize, Vec<i64>)> {
        self.inner.preempt_one().map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (bucket, resident_valid, multi_step, stream_ptr=0))]
    fn prepare_decode_chunk(&mut self, bucket: usize, resident_valid: bool, multi_step: bool, stream_ptr: usize) -> PyResult<(usize, bool, bool, usize, usize)> {
        let p = self.inner.prepare_decode_chunk(bucket, resident_valid, multi_step, stream_ptr).map_err(PyRuntimeError::new_err)?;
        Ok((p.k_steps, p.need_preempt, p.did_h2d, p.h2d_bytes, p.n_active))
    }

    #[pyo3(signature = (tokens, slot_ids, positions, bucket, stream_ptr=0))]
    fn prepare_single_step(&mut self, tokens: Vec<i64>, slot_ids: Vec<i64>, positions: Vec<i64>, bucket: usize, stream_ptr: usize) -> PyResult<usize> {
        self.inner.prepare_single_step(&tokens, &slot_ids, &positions, bucket, stream_ptr).map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (tokens, slot_ids, positions, bucket, graph_exec, stream_ptr=0))]
    fn prepare_and_launch_single_step(
        &mut self,
        tokens: Vec<i64>,
        slot_ids: Vec<i64>,
        positions: Vec<i64>,
        bucket: usize,
        graph_exec: usize,
        stream_ptr: usize,
    ) -> PyResult<usize> {
        self.inner.prepare_and_launch_single_step(&tokens, &slot_ids, &positions, bucket, graph_exec, stream_ptr).map_err(PyRuntimeError::new_err)
    }

    fn consume_chunk_host_ptr(&mut self, cpu_out_buf: &Bound<'_, PyAny>, k_steps: usize, row_stride_cols: usize) -> PyResult<(bool, bool)> {
        let (ptr, nbytes) = extract_tensor_buf(cpu_out_buf, Some(false), true, "cpu_out_buf")?;
        unsafe { self.inner.consume_chunk_host_ptr(ptr, nbytes, k_steps, row_stride_cols).map_err(PyValueError::new_err) }
    }

    fn consume_single_step_tokens(&mut self, next_tokens: Vec<i64>) -> PyResult<bool> {
        self.inner.consume_single_step_tokens(&next_tokens).map_err(PyValueError::new_err)
    }

    #[getter]
    fn n_active(&self) -> usize {
        self.inner.active_lanes.len()
    }

    #[getter]
    fn has_pending(&self) -> bool {
        self.inner.has_pending()
    }

    #[getter]
    fn num_free_blocks(&self) -> usize {
        self.inner.num_free_blocks()
    }

    #[getter]
    fn growth_reserve_frac(&self) -> f64 {
        self.inner.growth_reserve_frac
    }

    fn active_snapshot(&self) -> Vec<(usize, usize, i64, usize, usize)> {
        self.inner.active_snapshot()
    }

    fn block_table_row(&self, slot: usize) -> Vec<i32> {
        self.inner.block_table_row(slot)
    }

    fn slot_block_count(&self, slot: usize) -> usize {
        self.inner.slot_block_count(slot)
    }

    fn results(&self) -> Vec<Vec<i64>> {
        self.inner.results()
    }
}

#[pyfunction]
fn cuda_available() -> bool {
    cuda_ffi::cuda_available()
}

#[pyfunction]
fn cuda_graph_ffi_available() -> bool {
    cuda_ffi::cuda_graph_ffi_available()
}

#[pyfunction]
fn memcpy_d2d_async(dst_dev: usize, src_dev: usize, nbytes: usize, stream_ptr: usize) -> PyResult<()> {
    cuda_ffi::memcpy_d2d_async(dst_dev, src_dev, nbytes, stream_ptr).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn memcpy_d2h_async(dst_host: usize, src_dev: usize, nbytes: usize, stream_ptr: usize) -> PyResult<()> {
    cuda_ffi::memcpy_d2h_async(dst_host, src_dev, nbytes, stream_ptr).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn stream_synchronize(stream_ptr: usize) -> PyResult<()> {
    cuda_ffi::stream_synchronize(stream_ptr).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn graph_launch(graph_exec: usize, stream_ptr: usize) -> PyResult<()> {
    cuda_ffi::graph_launch(graph_exec, stream_ptr).map_err(PyRuntimeError::new_err)
}

#[pymodule]
fn _native_rt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHostScheduler>()?;
    m.add_function(wrap_pyfunction!(cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_graph_ffi_available, m)?)?;
    m.add_function(wrap_pyfunction!(memcpy_d2d_async, m)?)?;
    m.add_function(wrap_pyfunction!(memcpy_d2h_async, m)?)?;
    m.add_function(wrap_pyfunction!(stream_synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(graph_launch, m)?)?;
    Ok(())
}
