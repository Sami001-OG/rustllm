//! End-to-end memory planner check against the local model when present.

use rustllm_core::{
    plan_model_path, plan_model_path_with_draft, AlignmentPolicy, BudgetConfig, GpuLayersMode,
    KvCacheDtype, PlannedRepack,
};

#[test]
fn planner_inspects_local_model_budgets() {
    let path = std::env::var("RUSTLLM_TEST_MODEL").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        )
        .to_string()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping planner test: model not found at {path}");
        return;
    }
    // Default generous budget: repack layout chosen, F16 at requested context.
    let budget = BudgetConfig {
        requested_ctx: 512,
        prefill_batch: 16,
        ..Default::default()
    };
    let plan = plan_model_path(&path, AlignmentPolicy::Gguf, &budget).unwrap();
    assert_eq!(plan.planned_ctx, 512);
    assert_eq!(plan.kv_dtype, KvCacheDtype::F16);
    assert!(plan.model_tensor_bytes > 300 * 1024 * 1024);
    if !rustllm_kernels::raw_k_vnni_available() {
        assert!(plan.packed_tensors > 0);
    }
    assert!(plan.kv_cache_bytes > 0);
    assert_eq!(plan.kv_bytes_per_token, plan.kv_cache_bytes / 512);
    // Tight explicit max-ram forces zero-copy or Q8_0 / context reduction.
    let tight = BudgetConfig {
        requested_ctx: 2048,
        prefill_batch: 16,
        max_ram_bytes: Some(410 * 1024 * 1024),
        gpu_layers: GpuLayersMode::Auto,
        ..Default::default()
    };
    let tight_plan = plan_model_path(&path, AlignmentPolicy::Gguf, &tight).unwrap();
    assert!(tight_plan.repack == PlannedRepack::Off || tight_plan.kv_dtype == KvCacheDtype::Q8_0);
    assert!(tight_plan.fits_cpu);
    // A hypothetical VRAM budget computes a prefix of GPU-pinned layers.
    let vram = BudgetConfig {
        requested_ctx: 512,
        prefill_batch: 16,
        max_vram_bytes: Some(128 * 1024 * 1024),
        gpu_layers: GpuLayersMode::Auto,
        ..Default::default()
    };
    let vram_plan = plan_model_path(&path, AlignmentPolicy::Gguf, &vram).unwrap();
    assert!(vram_plan.gpu_planned);
    assert!(vram_plan.gpu_layers_pinned > 0);
    assert!(vram_plan.gpu_layer_bytes_total <= 128 * 1024 * 1024);
    // CPU-only projection must not subtract GPU layers from the CPU footprint.
    assert!(vram_plan.planned_cpu_bytes >= vram_plan.weights_peak_bytes);
}

#[test]
fn planner_accounts_for_draft_model_memory() {
    let path = std::env::var("RUSTLLM_TEST_MODEL").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        )
        .to_string()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping draft planner test: model not found at {path}");
        return;
    }
    let budget = BudgetConfig {
        requested_ctx: 256,
        prefill_batch: 16,
        ..Default::default()
    };
    let base = plan_model_path(&path, AlignmentPolicy::Gguf, &budget).unwrap();
    // Use the same file for both roles: representative worst case for RAM
    // (two copies of weights + KV + scratch at the planned context).
    let with_draft =
        plan_model_path_with_draft(
            std::path::Path::new(&path),
            std::path::Path::new(&path),
            AlignmentPolicy::Gguf,
            &budget,
        )
        .unwrap();
    assert_eq!(with_draft.planned_ctx, base.planned_ctx);
    assert!(with_draft.draft_model_bytes > 0);
    assert!(with_draft.draft_model_bytes >= base.weights_peak_bytes);
    assert_eq!(
        with_draft.planned_cpu_bytes,
        base.planned_cpu_bytes + with_draft.draft_model_bytes
    );
}
