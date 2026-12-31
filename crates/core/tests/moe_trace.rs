#![cfg(feature = "moe-trace")]
//! M02 tests: expert-reuse trace fields/phase separation/reuse distance,
//! tracing-off/on output parity, offline whole-layer/LRU/frequency retention
//! simulation at identical byte budgets, and allocation-free trace clearing.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features moe-trace --test moe_trace

mod common;

use common::{qwen2moe_bytes, EXPERT_BYTES};
use rustllm_core::{
    layer_weight_bytes, simulate_moe_retention, AlignmentPolicy, Engine, EngineConfig,
    KvCacheDtype, Model, MoeExpertTrace, MoeRetentionPolicy, MoeTracePhase, MoeTraceRecord,
};
use rustllm_kernels::KernelBackend;
use std::fs;

fn engine_cfg(cache_bytes: usize) -> EngineConfig {
    EngineConfig {
        max_seq: 64,
        kv_dtype: KvCacheDtype::F16,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: cache_bytes,
    }
}

fn record(layer: u32, expert: u32, bytes: u64, phase: MoeTracePhase) -> MoeTraceRecord {
    MoeTraceRecord {
        layer,
        expert,
        bytes,
        phase,
        chunk_seq: 1,
        chunk_start_pos: 0,
        chunk_tokens: 1,
        reuse_distance: 0,
        first_access: true,
    }
}

#[test]
fn moe_trace_records_phases_sizes_and_reuse_distance() {
    let bytes = qwen2moe_bytes(true);
    let path = std::env::temp_dir().join(format!("rustllm_moe_trace_{}.gguf", std::process::id()));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let cfg = model.config();
    let mut engine = Engine::new(&model, engine_cfg(0)).unwrap();
    let vocab = cfg.n_vocab;
    let mut logits = vec![0.0f32; vocab];
    let mut verify = vec![0.0f32; 2 * vocab];

    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    {
        let trace = engine.moe_trace().unwrap();
        assert_eq!(trace.capacity(), rustllm_core::MOE_TRACE_CAPACITY);
        assert_eq!(trace.dropped_events(), 0);
        assert!(trace.recorded_len() > 0);
        assert_eq!(trace.total_events(), trace.recorded_len() as u64);
        assert!(trace.records().iter().all(|r| r.phase == MoeTracePhase::Prefill));
        assert!(trace.records().iter().all(|r| r.bytes == EXPERT_BYTES as u64));
        assert!(trace.records().iter().all(|r| r.chunk_tokens == 4));
        assert!(trace.records().iter().all(|r| r.chunk_start_pos == 0));
        // Unique expert list per layer/chunk: no duplicate (layer, expert) in
        // the same prefill chunk.
        for i in 0..trace.records().len() {
            for j in 0..i {
                assert!(
                    trace.records()[i].layer != trace.records()[j].layer
                        || trace.records()[i].expert != trace.records()[j].expert
                );
            }
        }
        assert!(trace.records().iter().all(|r| r.first_access && r.reuse_distance == 0));
    }

    engine.decode(5, &mut logits).unwrap();
    engine.verify_tokens(&[6, 7], &mut verify).unwrap();
    let trace = engine.moe_trace().unwrap();
    let prefill: Vec<_> = trace.records().iter().filter(|r| r.phase == MoeTracePhase::Prefill).collect();
    let decode: Vec<_> = trace.records().iter().filter(|r| r.phase == MoeTracePhase::Decode).collect();
    let verify_records: Vec<_> = trace.records().iter().filter(|r| r.phase == MoeTracePhase::Verify).collect();
    assert!(!prefill.is_empty() && !decode.is_empty() && !verify_records.is_empty());
    assert!(decode.iter().all(|r| r.chunk_start_pos == 4 && r.chunk_tokens == 1));
    assert!(verify_records.iter().all(|r| r.chunk_start_pos == 5 && r.chunk_tokens == 2));
    // Zero router weights in the synthetic model select the same low experts
    // on every chunk, so decode/verify records are reuses with positive
    // reuse distance and show phase separation.
    assert!(decode.iter().all(|r| !r.first_access && r.reuse_distance > 0));
    assert!(verify_records.iter().any(|r| !r.first_access && r.reuse_distance > 0));
    assert!(trace.records().windows(2).all(|w| {
        !(w[0].phase == MoeTracePhase::Decode && w[1].phase == MoeTracePhase::Prefill)
    }));

    // Layer bytes include actual `blk.N.*` tensor payloads.
    let layer_bytes = layer_weight_bytes(model.gguf(), cfg.n_layers);
    assert_eq!(layer_bytes.len(), cfg.n_layers);
    assert!(layer_bytes.iter().all(|&b| b > EXPERT_BYTES as u64));

    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn moe_trace_off_on_outputs_are_identical_and_clear_is_in_place() {
    let bytes = qwen2moe_bytes(true);
    let path = std::env::temp_dir().join(format!("rustllm_moe_trace_parity_{}.gguf", std::process::id()));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let vocab = model.config().n_vocab;

    let mut off = Engine::new(&model, engine_cfg(2 * EXPERT_BYTES)).unwrap();
    let mut on = Engine::new(&model, engine_cfg(2 * EXPERT_BYTES)).unwrap();
    off.set_moe_trace_enabled(false);
    on.set_moe_trace_enabled(true);
    assert!(off.moe_trace().unwrap().recorded_len() == 0);
    let mut l_off = vec![0.0f32; vocab];
    let mut l_on = vec![0.0f32; vocab];
    off.prefill(&[1, 2, 3, 4], &mut l_off).unwrap();
    on.prefill(&[1, 2, 3, 4], &mut l_on).unwrap();
    assert_eq!(l_off, l_on);
    assert_eq!(off.moe_trace().unwrap().recorded_len(), 0);
    assert!(on.moe_trace().unwrap().recorded_len() > 0);

    off.decode(5, &mut l_off).unwrap();
    on.decode(5, &mut l_on).unwrap();
    assert_eq!(l_off, l_on);
    let mut v_off = vec![0.0f32; 2 * vocab];
    let mut v_on = vec![0.0f32; 2 * vocab];
    off.verify_tokens(&[6, 7], &mut v_off).unwrap();
    on.verify_tokens(&[6, 7], &mut v_on).unwrap();
    assert_eq!(v_off, v_on);
    assert_eq!(off.moe_trace().unwrap().recorded_len(), 0);

    let before = on.moe_trace().unwrap().recorded_len();
    assert!(before > 0);
    on.clear_moe_trace();
    assert_eq!(on.moe_trace().unwrap().recorded_len(), 0);
    assert_eq!(on.moe_trace().unwrap().total_events(), 0);
    assert_eq!(on.moe_trace().unwrap().dropped_events(), 0);

    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn moe_expert_trace_reuse_distance_bounded_ring_and_simulator() {
    let mut trace = MoeExpertTrace::new(2, 2, 4);
    let c1 = trace.begin_chunk(MoeTracePhase::Prefill, 0, 2).unwrap();
    trace.record_event(0, 0, 100, c1);
    trace.record_event(0, 1, 100, c1);
    let c2 = trace.begin_chunk(MoeTracePhase::Decode, 2, 1).unwrap();
    trace.record_event(0, 0, 100, c2);
    trace.record_event(1, 0, 150, c2);
    assert_eq!(trace.recorded_len(), 4);
    assert_eq!(trace.dropped_events(), 0);
    let recs = trace.records();
    assert!(recs[0].first_access && recs[0].reuse_distance == 0);
    assert!(recs[1].first_access && recs[1].reuse_distance == 0);
    assert!(!recs[2].first_access && recs[2].reuse_distance == 2);
    assert!(!recs[3].first_access || recs[3].layer == 1);
    assert_eq!(recs[2].phase, MoeTracePhase::Decode);

    // Bounded trace: fifth event is counted as dropped but reuse accounting
    // continues for subsequent recorded events if capacity frees later.
    let c3 = trace.begin_chunk(MoeTracePhase::Verify, 3, 1).unwrap();
    trace.record_event(1, 1, 50, c3);
    assert_eq!(trace.recorded_len(), 4);
    assert_eq!(trace.total_events(), 5);
    assert_eq!(trace.dropped_events(), 1);
    trace.set_enabled(false);
    assert!(trace.begin_chunk(MoeTracePhase::Decode, 4, 1).is_none());
    trace.record_event(0, 0, 100, c2);
    assert_eq!(trace.total_events(), 5);
    trace.set_enabled(true);
    trace.clear();
    assert_eq!(trace.recorded_len(), 0);
    assert_eq!(trace.total_events(), 0);

    // Offline policies at identical byte budgets.
    let embedded = vec![
        record(0, 0, 100, MoeTracePhase::Prefill),
        record(0, 0, 100, MoeTracePhase::Decode),
        record(0, 1, 100, MoeTracePhase::Decode),
        record(1, 0, 100, MoeTracePhase::Decode),
        record(0, 0, 100, MoeTracePhase::Decode),
    ];
    let layer_bytes = [500u64, 300];
    let whole_500 = simulate_moe_retention(
        &embedded, &layer_bytes, MoeRetentionPolicy::WholeLayer, 500,
    );
    assert_eq!(whole_500.cached_entries, 1);
    assert_eq!(whole_500.accesses, 5);
    assert_eq!(whole_500.hits, 4);
    assert_eq!(whole_500.simulated_misses, 1);
    let whole_800 = simulate_moe_retention(
        &embedded, &layer_bytes, MoeRetentionPolicy::WholeLayer, 800,
    );
    assert_eq!(whole_800.cached_entries, 2);
    assert_eq!(whole_800.hits, 5);
    assert_eq!(whole_800.simulated_misses, 0);

    for policy in [MoeRetentionPolicy::Lru, MoeRetentionPolicy::Frequency] {
        let zero = simulate_moe_retention(&embedded, &layer_bytes, policy, 0);
        assert_eq!(zero.hits, 0);
        assert_eq!(zero.simulated_misses, 5);
        let all = simulate_moe_retention(&embedded, &layer_bytes, policy, 10_000);
        assert_eq!(all.simulated_misses, 3); // 3 distinct (layer, expert)
        assert_eq!(all.hits, 2);
        let small = simulate_moe_retention(&embedded, &layer_bytes, policy, 200);
        assert_eq!(small.accesses, 5);
        assert!(small.evictions > 0);
        assert!(small.cached_bytes <= 200);
    }
    // Frequency retains a hot item while LRU can evict it under the same budget.
    let hot = [
        record(0, 0, 100, MoeTracePhase::Decode),
        record(0, 0, 100, MoeTracePhase::Decode),
        record(0, 1, 100, MoeTracePhase::Decode),
        record(0, 2, 100, MoeTracePhase::Decode),
        record(0, 0, 100, MoeTracePhase::Decode),
    ];
    let lru = simulate_moe_retention(&hot, &[1000], MoeRetentionPolicy::Lru, 200);
    let lfu = simulate_moe_retention(&hot, &[1000], MoeRetentionPolicy::Frequency, 200);
    assert!(lfu.hits > lru.hits, "lfu={lfu:?} lru={lru:?}");
}
