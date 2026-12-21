use crate::prefix_pool::HeterogeneousPrefixPool;
use crate::scheduler::HostScheduler;

#[test]
fn slot_alloc_lifo_and_block_refcounts() {
    let mut sched = HostScheduler::new(4, 128, true, 12, 32).unwrap();
    sched.reset_session(&[10, 40, 20], 4, &[99], vec![], 4, 0).unwrap();
    let admitted = sched.admit_batch().unwrap();
    assert_eq!(admitted.len(), 3);
    assert_eq!((admitted[0].slot_id, admitted[1].slot_id, admitted[2].slot_id), (0, 1, 2));
    assert_eq!(sched.num_free_blocks(), 8);
    assert_eq!(sched.block_table_row(1), vec![1, 2]);
    assert_eq!(&sched.block_refcount[0..4], &[1, 1, 1, 1]);

    sched.on_prefill_tokens(&[0, 1, 2], &[0, 1, 2], &[5, 99, 7]).unwrap();
    assert_eq!(sched.active_lanes, vec![0, 2]);
    assert_eq!(sched.num_free_blocks(), 10);
    assert!(sched.reqs[1].done && sched.reqs[1].gen_tokens == vec![99]);
}

#[test]
fn preemption_requeues_and_restores_blocks() {
    let mut sched = HostScheduler::new(4, 128, true, 4, 32).unwrap();
    sched.reset_session(&[32, 32, 32], 5, &[], vec![], 4, 0).unwrap();
    let adm = sched.admit_batch().unwrap();
    assert!(adm.len() >= 2);
    let rids: Vec<_> = adm.iter().map(|a| a.req_idx).collect();
    let sids: Vec<_> = adm.iter().map(|a| a.slot_id).collect();
    sched.on_prefill_tokens(&rids, &sids, &vec![11i64; adm.len()]).unwrap();
    let before = sched.num_free_blocks();
    let (preempted_req, _s, prior_gen) = sched.preempt_one().unwrap();
    assert_eq!(prior_gen, vec![11]);
    assert_eq!(sched.retry_queue.front(), Some(&preempted_req));
    assert_eq!(sched.reqs[preempted_req].retry_prompt_len, 33);
    assert!(sched.num_free_blocks() > before);
    assert!((sched.growth_reserve_frac - 0.65).abs() < 1e-9);
}

#[test]
fn multi_token_stop_sequence_and_zero_alloc_slab_pack() {
    let mut sched = HostScheduler::new(4, 64, true, 8, 16).unwrap();
    let mut host_slab = vec![0u64; sched.layout.total_bytes / 8];
    sched.bind_slab(host_slab.as_mut_ptr() as usize, 1, 0, false, -1).unwrap();
    sched.reset_session(&[8, 8], 10, &[], vec![vec![42, 43]], 4, 0).unwrap();
    assert_eq!(sched.admit_batch().unwrap().len(), 2);
    sched.on_prefill_tokens(&[0, 1], &[0, 1], &[10, 42]).unwrap();
    let plan = sched.prepare_decode_chunk(2, false, true, 0).unwrap();
    assert!(!plan.need_preempt && plan.k_steps >= 1);

    let rows: Vec<i64> = vec![11, 43, 12, -1];
    assert!(unsafe { sched.consume_chunk_host_ptr(0, 32, 2, 2) }.is_err());
    assert!(unsafe { sched.consume_chunk_host_ptr(rows.as_ptr() as usize + 1, 32, 2, 2) }.is_err());
    assert!(unsafe { sched.consume_chunk_host_ptr(rows.as_ptr() as usize, 16, 2, 2) }.is_err());
    assert!(unsafe { sched.consume_chunk_host_ptr(rows.as_ptr() as usize, 32, 2, 1) }.is_err());
    let (freed, next_res) =
        unsafe { sched.consume_chunk_host_ptr(rows.as_ptr() as usize, std::mem::size_of_val(rows.as_slice()), 2, 2).unwrap() };
    assert!(freed && !next_res && sched.reqs[1].done && !sched.reqs[0].done);
    assert_eq!(sched.reqs[1].gen_tokens, vec![42, 43]);
    assert_eq!(sched.reqs[0].gen_tokens, vec![10, 11, 12]);
    assert_eq!(sched.active_lanes, vec![0]);
}

#[test]
fn edge_cases_exceed_max_seq_len_negative_pos_and_single_seq_oom() {
    let mut sched = HostScheduler::new(2, 16, true, 1, 16).unwrap();
    assert!(sched.reset_session(&[17], 4, &[], vec![], 2, 0).is_err());
    assert!(sched.reset_session(&[0], 4, &[], vec![], 2, 0).is_err());
    assert!(sched.prepare_single_step(&[1], &[0], &[-1], 1, 0).is_err());
    assert!(sched.bind_slab(3, 1, 0, false, -1).is_err());
    sched.reset_session(&[16], 4, &[], vec![], 2, 0).unwrap();
    assert!(sched.on_prefill_tokens(&[99], &[0], &[7]).is_err());
    assert!(sched.on_prefill_tokens(&[0], &[99], &[7]).is_err());
    assert_eq!(sched.admit_batch().unwrap().len(), 1);
    assert!(sched.on_prefill_tokens(&[0], &[0], &[7]).is_err());
    assert!(sched.preempt_one().is_err());
}

#[test]
fn scheduler_prefix_pool_zero_copy_sharing_abort_and_exclusive_guard() {
    let mut sched = HostScheduler::new(4, 64, true, 4, 4).unwrap();
    sched.enable_prefix_cache(4, true, 2).unwrap();

    let p0: Vec<i64> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    let p1: Vec<i64> = vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102, 103];
    sched.reset_session(&[p0.len()], 2, &[], vec![], 4, 0).unwrap();
    sched.set_session_tokens(vec![p0.clone()]).unwrap();
    let (adm0, sps0) = sched.admit_batch_with_prefix(8).unwrap().pop().unwrap();
    assert_eq!(sps0, vec![8]);
    let snap = sched.acquire_snapshot_for_write(adm0.slot_id).unwrap().unwrap();
    sched.seal_prefix_savepoint(adm0.slot_id, 8, Some(snap)).unwrap();
    sched.on_prefill_tokens(&[0], &[adm0.slot_id], &[10]).unwrap();
    sched.consume_single_step_tokens(&[11]).unwrap();
    assert_eq!(sched.num_free_blocks(), 2);

    let p_active: Vec<i64> = vec![50, 51, 52, 53, 54, 55, 56, 57];
    sched.reset_session(&[p_active.len(), p1.len()], 2, &[], vec![], 4, 0).unwrap();
    sched.set_session_tokens(vec![p_active, p1.clone()]).unwrap();
    let adm_tight = sched.admit_batch_with_prefix(8).unwrap();
    assert_eq!(adm_tight.len(), 1);
    sched.on_prefill_tokens(&[0], &[adm_tight[0].0.slot_id], &[12]).unwrap();
    sched.consume_single_step_tokens(&[13]).unwrap();

    let (adm1, _) = sched.admit_batch_with_prefix(8).unwrap().pop().unwrap();
    assert_eq!((adm1.req_idx, adm1.matched_prefix_len, adm1.snapshot_slot), (1, 8, Some(snap)));
    let row1 = sched.block_table_row(adm1.slot_id);
    assert_eq!(row1.len(), 4);
    assert_eq!(sched.block_refcount[row1[0] as usize], 2);
    assert_eq!(sched.block_refcount[row1[2] as usize], 1);

    assert!(sched.reset_blocks_all(0).is_err());
    sched.unpin_snapshot(snap).unwrap();
    assert!(sched.prepare_single_step(&[7], &[adm1.slot_id as i64], &[0], 1, 0).is_err());
    assert!(sched.ensure_exclusive_blocks(adm1.slot_id, 8).unwrap());
    for &pb in &sched.block_table_row(adm1.slot_id) {
        assert_eq!(sched.block_refcount[pb as usize], 1);
    }
    sched.abort_session(0).unwrap();
    assert_eq!(sched.active_lanes.len(), 0);
    assert_eq!(sched.num_free_blocks(), 2);
    sched.clear_prefix_cache(0).unwrap();
    assert_eq!(sched.num_free_blocks(), 4);
    assert_eq!(sched.prefix_cache.as_ref().unwrap().cached_block_count(), 0);
}

#[test]
fn lru_eviction_never_strips_active_blocks_and_prefers_dead_leaves() {
    let mut pool = HeterogeneousPrefixPool::new(4, true, true, 2).unwrap();
    let mut rc = vec![1u32, 1, 1, 0];
    let mut free = Vec::new();
    let sa = pool.acquire_snapshot_for_write(0).unwrap().unwrap();
    pool.insert_and_seal(0, &[1, 2, 3, 4, 10, 11, 12, 13], 8, &[0, 1], Some(sa), &mut rc).unwrap();
    let sb = pool.acquire_snapshot_for_write(1).unwrap().unwrap();
    pool.insert_and_seal(1, &[1, 2, 3, 4, 20, 21, 22, 23], 8, &[0, 2], Some(sb), &mut rc).unwrap();
    rc[0] -= 1;
    rc[1] -= 1;
    assert_eq!(pool.reclaimable_block_count(&rc), 1);
    assert_eq!(pool.evict_lru_leaves_for_blocks(5, &mut rc, &mut free), 1);
    assert_eq!((free.as_slice(), rc[0], rc[1], rc[2]), (&[1][..], 1, 0, 2));
    assert!(pool.snapshot_is_sealed(sb));

    let sw = pool.acquire_snapshot_for_write(2).unwrap().unwrap();
    assert!(pool.insert_and_seal(2, &[7, 8, 9, 10, 11, 12, 13, 14], 8, &[0, 3], Some(sw), &mut rc).is_err());
    assert_eq!(rc[0], 1);
    let sw2 = pool.acquire_snapshot_for_write(2).unwrap().unwrap();
    assert!(pool.clear(&mut rc, &mut free).is_err());
    pool.abort_snapshot_write(sw2, 2).unwrap();
    assert!(pool.clear(&mut rc, &mut free).is_ok());
}
