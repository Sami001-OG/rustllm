//! End-to-end memory planner check against the local model when present.

use rustllm_core::{
    plan_model_path, AlignmentPolicy, BudgetConfig, GpuLayersMode, KvCacheDtype, PlannedRepack,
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
    assert!(plan.packed_tensors > 0);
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
