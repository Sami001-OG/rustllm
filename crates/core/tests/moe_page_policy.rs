#![cfg(feature = "moe-page-policy")]
//! M03 tests: startup page metadata/accounting, deterministic LFU/LRU
//! retention/eviction, switch disable/whole-layer preservation, refault parity
//! and reset behavior.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features moe-page-policy --test moe_page_policy

mod common;

use common::{qwen2moe_bytes, EXPERT_BYTES};
use rustllm_core::{
    AlignmentPolicy, CoreError, Engine, EngineConfig, KvCacheDtype, Model, MoeExpertPagePlan,
    MoePagePlanTotals, RepackMode,
};
use rustllm_kernels::KernelBackend;
use std::fs;

fn stream_platform_supported() -> bool {
    cfg!(any(target_os = "linux", target_os = "android"))
}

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

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

fn check_metadata(plan: &MoeExpertPagePlan, n_layers: usize, n_expert: usize) {
    let page = plan.page_size();
    assert!(page.is_power_of_two() && page >= 4096);
    assert_eq!(plan.n_layers(), n_layers);
    assert_eq!(plan.n_expert(), n_expert);
    let mut totals = MoePagePlanTotals {
        experts: 0,
        ..Default::default()
    };
    let mut all_ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
    for layer in 0..n_layers {
        let metas = plan.layer_metas(layer);
        assert_eq!(metas.len(), n_expert);
        for (expert, meta) in metas.iter().enumerate() {
            assert_eq!(meta.key.model_id, plan.model_id());
            assert_eq!(meta.key.shard, 0);
            assert_eq!(meta.key.layer as usize, layer);
            assert_eq!(meta.key.expert as usize, expert);
            assert_eq!(meta.expert_bytes, EXPERT_BYTES as u64);
            assert_eq!(meta.owned_bytes % page as u64, 0);
            assert!(meta.owned_bytes <= meta.expert_bytes);
            assert_eq!(meta.shared_edge_bytes, meta.shared_edge_pages as u64 * page as u64);
            assert!(meta.shared_edge_pages > 0, "tiny synthetic expert should have edge pages");
            let ranges = plan.ranges_for(meta);
            assert!(!ranges.is_empty());
            let mut sum = 0u64;
            for r in ranges {
                assert_eq!(r.offset % page, 0);
                assert_eq!(r.len % page, 0);
                assert!(r.len > 0);
                sum += r.len as u64;
                all_ranges.push((r.offset, r.offset + r.len, layer, expert));
            }
            assert_eq!(sum, meta.owned_bytes);
            totals.experts += 1;
            totals.expert_bytes += meta.expert_bytes;
            totals.owned_bytes += meta.owned_bytes;
            totals.shared_edge_pages += meta.shared_edge_pages as u64;
            totals.shared_edge_bytes += meta.shared_edge_bytes;
            totals.owned_ranges += ranges.len();
        }
    }
    // Owned ranges must never overlap another expert's owned ranges.
    all_ranges.sort_unstable();
    for w in all_ranges.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlapping expert page ranges: {w:?}");
    }
    assert_eq!(plan.totals(), totals);
}

#[test]
fn moe_page_metadata_accounts_all_projections_and_shared_edge_pages() {
    if !stream_platform_supported() {
        return;
    }
    let bytes = qwen2moe_bytes(true);
    let path = std::env::temp_dir().join(format!(
        "rustllm_moe_policy_meta_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, &bytes).unwrap();
    let stream = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let plan = stream.moe_page_plan().expect("MoE Stream plan");
    check_metadata(plan, stream.config().n_layers, stream.config().n_expert);
    // Actual GGUF payload file length bounds all owned ranges.
    let file_len = bytes.len();
    for layer in 0..plan.n_layers() {
        for meta in plan.layer_metas(layer) {
            for r in plan.ranges_for(meta) {
                assert!(r.offset + r.len <= file_len);
            }
        }
    }
    let totals = plan.totals();
    assert_eq!(totals.experts, 4);
    assert!(totals.expert_bytes > totals.owned_bytes);
    assert!(totals.shared_edge_pages > 0);

    // Non-Stream (Off) models have no mapped-page policy metadata and the
    // experimental switch fails explicitly rather than silently changing dense
    // or non-stream behavior.
    let off = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    assert!(off.moe_page_plan().is_none());
    let mut off_engine = Engine::new(&off, engine_cfg(0)).unwrap();
    assert!(matches!(
        off_engine.configure_moe_expert_page_policy(true, 0),
        Err(CoreError::Unsupported(_))
    ));
    drop(off_engine);
    drop(off);
    drop(stream);
    let _ = fs::remove_file(&path);
}

#[test]
fn moe_page_policy_deterministic_eviction_disable_and_reset() {
    if !stream_platform_supported() {
        return;
    }
    let bytes = qwen2moe_bytes(true); // zero router -> experts 0 and 1 per token
    let path = std::env::temp_dir().join(format!(
        "rustllm_moe_policy_det_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, &bytes).unwrap();
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let plan = model.moe_page_plan().unwrap();
    let meta0 = *plan.meta(0, 0).unwrap();
    let meta1 = *plan.meta(0, 1).unwrap();
    let shared_pages: u64 = plan
        .layer_metas(0)
        .iter()
        .map(|m| m.shared_edge_pages as u64)
        .sum();
    let shared_bytes: u64 = plan
        .layer_metas(0)
        .iter()
        .map(|m| m.shared_edge_bytes)
        .sum();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];

    // Budget for exactly one expert (after ranking by frequency/recency):
    // deterministic LFU/LRU tie-break keeps the more recently observed expert
    // 1 and evicts expert 0's owned pages.
    let one_expert_budget = meta0.owned_bytes.max(meta1.owned_bytes);
    let mut engine = Engine::new(&model, engine_cfg(0)).unwrap();
    engine
        .configure_moe_expert_page_policy(true, one_expert_budget)
        .unwrap();
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    let stats = engine.moe_expert_page_policy_stats().unwrap();
    let mask = engine.moe_expert_page_policy_retained(0).unwrap();
    assert_eq!(mask, &[false, true, false, false]);
    assert!(stats.enabled);
    assert_eq!(stats.budget_bytes, one_expert_budget);
    assert_eq!(stats.accesses, 2);
    assert_eq!(stats.releases, 1);
    assert_eq!(stats.retained_experts, 1);
    assert_eq!(stats.evicted_experts, 1);
    assert_eq!(stats.discard_ranges, plan.ranges_for(&meta0).len() as u64);
    assert_eq!(stats.discard_bytes, meta0.owned_bytes);
    assert_eq!(stats.shared_edge_pages_accounted, shared_pages);
    assert_eq!(stats.shared_edge_bytes_accounted, shared_bytes);
    let first_logits = logits.clone();

    // Reset clears policy metadata deterministically and the identical run
    // yields identical logits/stats/mask (no stale retained state).
    engine.reset();
    let cleared = engine.moe_expert_page_policy_stats().unwrap();
    assert_eq!(cleared.accesses, 0);
    assert_eq!(cleared.releases, 0);
    assert_eq!(cleared.retained_experts, 0);
    assert!(cleared.enabled);
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    assert_eq!(logits, first_logits);
    assert_eq!(engine.moe_expert_page_policy_retained(0).unwrap(), &[false, true, false, false]);
    assert_eq!(engine.moe_expert_page_policy_stats().unwrap(), stats);

    // Zero budget evicts both observed experts; shared edge pages are still
    // only accounted, never dropped by the policy.
    engine.reset();
    engine.configure_moe_expert_page_policy(true, 0).unwrap();
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    let zero = engine.moe_expert_page_policy_stats().unwrap();
    assert_eq!(zero.retained_experts, 0);
    assert_eq!(zero.evicted_experts, 2);
    assert_eq!(zero.discard_bytes, meta0.owned_bytes + meta1.owned_bytes);
    assert_eq!(engine.moe_expert_page_policy_retained(0).unwrap(), &[false, false, false, false]);

    // Disable switch restores the existing whole-layer path with no policy
    // accesses/hints and identical outputs.
    engine.reset();
    engine
        .configure_moe_expert_page_policy(false, meta0.owned_bytes)
        .unwrap();
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    let disabled = engine.moe_expert_page_policy_stats().unwrap();
    assert!(!disabled.enabled);
    assert_eq!(disabled.accesses, 0);
    assert_eq!(disabled.releases, 0);
    assert_eq!(disabled.retained_experts, 0);
    assert_eq!(disabled.evicted_experts, 0);
    assert_eq!(logits, first_logits);

    drop(engine);
    drop(model);
    let _ = fs::remove_file(&path);
}

#[test]
fn moe_page_policy_refault_parity_and_reset_with_off_baseline() {
    if !stream_platform_supported() {
        return;
    }
    let bytes = qwen2moe_bytes(false);
    let path = std::env::temp_dir().join(format!(
        "rustllm_moe_policy_parity_{}.gguf",
        std::process::id()
    ));
    fs::write(&path, &bytes).unwrap();
    let off_model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let stream_model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Stream).unwrap();
    let plan = stream_model.moe_page_plan().unwrap();
    let budget = plan.meta(0, 0).unwrap().owned_bytes * 2;
    let vocab = stream_model.config().n_vocab;
    let mut off = Engine::new(&off_model, engine_cfg(0)).unwrap();
    let mut on = Engine::new(&stream_model, engine_cfg(0)).unwrap();
    on.configure_moe_expert_page_policy(true, budget).unwrap();
    let mut off_logits = vec![0.0f32; vocab];
    let mut on_logits = vec![0.0f32; vocab];
    let mut off_verify = vec![0.0f32; 2 * vocab];
    let mut on_verify = vec![0.0f32; 2 * vocab];
    for cycle in 0..2 {
        off.reset();
        on.reset();
        off.prefill(&[1, 2, 3, 4], &mut off_logits).unwrap();
        on.prefill(&[1, 2, 3, 4], &mut on_logits).unwrap();
        assert!(max_abs(&off_logits, &on_logits) < 1e-5, "prefill cycle {cycle}");
        assert_eq!(argmax(&off_logits), argmax(&on_logits));
        off.decode(5, &mut off_logits).unwrap();
        on.decode(5, &mut on_logits).unwrap();
        assert!(max_abs(&off_logits, &on_logits) < 1e-5, "decode cycle {cycle}");
        assert_eq!(argmax(&off_logits), argmax(&on_logits));
        off.verify_tokens(&[6, 7], &mut off_verify).unwrap();
        on.verify_tokens(&[6, 7], &mut on_verify).unwrap();
        assert!(max_abs(&off_verify, &on_verify) < 1e-5, "verify cycle {cycle}");
        assert_eq!(argmax(&off_verify), argmax(&on_verify));
        let stats = on.moe_expert_page_policy_stats().unwrap();
        assert!(stats.releases >= 3);
        assert!(stats.retained_experts + stats.evicted_experts > 0);
    }

    // Off-mode engine still owns the feature-gated state slot but never
    // uses the experimental expert-page path (no Stream policy hooks).
    assert!(off.moe_expert_page_policy_stats().is_some());
    drop(off);
    drop(on);
    drop(off_model);
    drop(stream_model);
    let _ = fs::remove_file(&path);
}
