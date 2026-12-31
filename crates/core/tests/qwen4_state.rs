#![cfg(feature = "qwen4")]
//! Q11 tests: Qwen4 hybrid per-layer state, shared workspace reuse, prompt
//! splitting, reset, independent sessions, rollback rejection, unsupported
//! GPU/speculation guards and memory-plan accounting.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_state

mod common;

use common::qwen4::{real_config, tiny_config, TinyModel};
use rustllm_core::{
    plan_qwen4_memory, validate_qwen4_execution_path, CoreError, GpuLayersMode, Qwen4HybridState,
    Qwen4MemoryInputs, Qwen4RuntimeState, Qwen4Scratch, QWEN4_PAGE_BYTES,
};
use rustllm_kernels::gdn::GdnBlockState;
use rustllm_kernels::qwen4_ple::{PleShape, PleState};
use rustllm_kernels::qwen4_qsa::QsaBlockState;

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_close_vec(label: &str, a: &[f32], b: &[f32], tol: f32) {
    let d = max_abs(a, b);
    assert!(d <= tol, "{label}: max_abs {d:e} > {tol:e}");
}

fn assert_states_close(label: &str, a: &Qwen4RuntimeState, b: &Qwen4RuntimeState) {
    assert_eq!(a.position(), b.position(), "{label}: position");
    let la = a.sequence.linear_state(0).unwrap();
    let lb = b.sequence.linear_state(0).unwrap();
    assert_close_vec(
        &format!("{label} gdn recurrent"),
        la.recurrent_state(),
        lb.recurrent_state(),
        1e-5,
    );
    assert_close_vec(
        &format!("{label} gdn conv"),
        la.conv_state(),
        lb.conv_state(),
        1e-5,
    );
    let fa = a.sequence.full_state(1).unwrap();
    let fb = b.sequence.full_state(1).unwrap();
    assert_eq!(fa.len(), fb.len(), "{label}: qsa len");
    assert_eq!(
        fa.num_complete_groups(),
        fb.num_complete_groups(),
        "{label}: qsa groups"
    );
    assert_eq!(fa.tail_len(), fb.tail_len(), "{label}: qsa tail");
    assert_close_vec(&format!("{label} qsa kv_keys"), fa.kv_keys(), fb.kv_keys(), 1e-5);
    assert_close_vec(
        &format!("{label} qsa kv_values"),
        fa.kv_values(),
        fb.kv_values(),
        1e-5,
    );
    assert_close_vec(
        &format!("{label} qsa group_keys"),
        fa.group_keys(),
        fb.group_keys(),
        1e-5,
    );
    assert_close_vec(
        &format!("{label} qsa tail_keys"),
        fa.tail_keys(),
        fb.tail_keys(),
        1e-5,
    );
    assert_close_vec(
        &format!("{label} qsa tail_cos"),
        fa.tail_cos(),
        fb.tail_cos(),
        1e-5,
    );
    assert_close_vec(
        &format!("{label} qsa tail_sin"),
        fa.tail_sin(),
        fb.tail_sin(),
        1e-5,
    );
    let pa = a.sequence.ple_state(0).unwrap();
    let pb = b.sequence.ple_state(0).unwrap();
    assert_eq!(pa.history(), pb.history(), "{label}: ple history");
    assert_close_vec(
        &format!("{label} ple short conv"),
        pa.short_conv_state(),
        pb.short_conv_state(),
        1e-5,
    );
}

#[derive(Clone, Debug, PartialEq)]
struct StateSnapshot {
    position: usize,
    gdn_recurrent: Vec<f32>,
    gdn_conv: Vec<f32>,
    qsa_len: usize,
    qsa_groups: usize,
    qsa_tail: usize,
    qsa_kv_keys: Vec<f32>,
    qsa_kv_values: Vec<f32>,
    qsa_group_keys: Vec<f32>,
    qsa_tail_keys: Vec<f32>,
    qsa_tail_cos: Vec<f32>,
    qsa_tail_sin: Vec<f32>,
    ple_history: Vec<u32>,
    ple_short_conv: Vec<f32>,
}

impl StateSnapshot {
    fn capture(rt: &Qwen4RuntimeState) -> Self {
        let gdn = rt.sequence.linear_state(0).unwrap();
        let qsa = rt.sequence.full_state(1).unwrap();
        let ple = rt.sequence.ple_state(0).unwrap();
        Self {
            position: rt.position(),
            gdn_recurrent: gdn.recurrent_state().to_vec(),
            gdn_conv: gdn.conv_state().to_vec(),
            qsa_len: qsa.len(),
            qsa_groups: qsa.num_complete_groups(),
            qsa_tail: qsa.tail_len(),
            qsa_kv_keys: qsa.kv_keys().to_vec(),
            qsa_kv_values: qsa.kv_values().to_vec(),
            qsa_group_keys: qsa.group_keys().to_vec(),
            qsa_tail_keys: qsa.tail_keys().to_vec(),
            qsa_tail_cos: qsa.tail_cos().to_vec(),
            qsa_tail_sin: qsa.tail_sin().to_vec(),
            ple_history: ple.history().to_vec(),
            ple_short_conv: ple.short_conv_state().to_vec(),
        }
    }
}

#[test]
fn qwen4_real_and_tiny_state_scratch_sizes_are_exact() {
    let real = real_config();
    let cfg = tiny_config();

    // Real Qwen4-35B-A3B Q4_K_M known state dimensions at 2K context.
    assert_eq!(Qwen4HybridState::payload_bytes(&real, 2048).unwrap(), 152_707_080);
    let plan = plan_qwen4_memory(
        &real,
        &Qwen4MemoryInputs {
            requested_ctx: 2048,
            prefill_batch: 32,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plan.linear_layers, 30);
    assert_eq!(plan.full_layers, 10);
    assert_eq!(plan.ple_layers, 1);
    assert_eq!(plan.gdn_recurrent_bytes, 30 * 2_097_152);
    assert_eq!(plan.gdn_conv_bytes, 30 * 98_304);
    assert_eq!(plan.qsa_kv_bytes, 10 * 8_388_608);
    assert_eq!(plan.qsa_indexer_bytes, 10 * 266_240);
    assert_eq!(plan.ple_state_bytes, 294_920);
    assert_eq!(plan.state_payload_bytes, 152_707_080);
    assert_eq!(
        plan.state_allocation_bytes,
        Qwen4HybridState::allocation_bytes(&real, 2048).unwrap() as u64
    );
    assert_eq!(
        plan.scratch_bytes,
        Qwen4Scratch::allocation_bytes(&real, 2048, 32).unwrap() as u64
    );
    assert_eq!(
        plan.scratch_bytes,
        plan.workspace_bytes + plan.residual_stream_bytes
    );
    // Real batch-32 residual streams: hyper + PLE output ([B, 8192] each),
    // mixed + block output ([B, 2048] each), injection ([B, 4]).
    assert_eq!(
        plan.residual_stream_bytes,
        32 * (2 * 8192 + 2 * 2048 + 4) * 4
    );

    // Tiny synthetic state/scratch allocation matches actual heap allocation
    // (also instrumented byte-for-byte in tests/qwen4_alloc.rs).
    let tiny_state = Qwen4HybridState::new(&cfg, 16).unwrap();
    let tiny_scratch = Qwen4Scratch::new(&cfg, 16, 8).unwrap();
    assert_eq!(
        tiny_state.heap_bytes(),
        Qwen4HybridState::allocation_bytes(&cfg, 16).unwrap()
    );
    assert_eq!(
        tiny_state.payload_bytes_actual(),
        Qwen4HybridState::payload_bytes(&cfg, 16).unwrap()
    );
    assert_eq!(
        tiny_state.payload_bytes_actual(),
        GdnBlockState::allocation_bytes(tiny_scratch.gdn.shape())
            + QsaBlockState::allocation_bytes(tiny_scratch.qsa.config())
            + PleState::allocation_bytes_shape(PleShape {
                hidden_size: cfg.n_embd,
                hc_count: cfg.hc_count,
                ple_embed_dim: cfg.ple_embed_dim,
                conv_kernel: cfg.ple_conv_kernel,
                ngram_size: cfg.ngram_size,
                heads_per_ngram: cfg.heads_per_ngram,
                eos_token_id: cfg.ple_eos_token_id as u32,
                rms_eps: cfg.rms_eps,
            })
    );
    assert_eq!(
        tiny_scratch.scratch_bytes(),
        Qwen4Scratch::allocation_bytes(&cfg, 16, 8).unwrap()
    );
    assert_eq!(
        tiny_scratch.scratch_bytes(),
        Qwen4Scratch::workspace_bytes(&cfg, 16, 8).unwrap()
            + Qwen4Scratch::residual_stream_bytes(&cfg, 8).unwrap()
    );
}

#[test]
fn qwen4_prompt_splitting_reset_and_independent_sessions() {
    let model = TinyModel::new();
    let cfg = tiny_config();
    let h = cfg.n_embd;
    let hc_dim = cfg.hc_dim;
    let max_seq = 16usize;
    let batch = 8usize;
    let tokens: [u32; 7] = [4, 5, 1, 7, 8, 3, 9]; // includes PLE EOS=1 reset
    let mut wa = vec![0.0f32; batch * h];
    let mut wb = vec![0.0f32; batch * h];
    let mut wh = vec![0.0f32; batch * hc_dim];

    // Baseline: full prompt in one chunk.
    let mut full = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    let mut out_full = vec![0.0f32; max_seq * h];
    model.run_chunk(&mut full, &tokens, &mut wa, &mut wb, &mut wh, &mut out_full);

    // Split prompt across chunk boundaries (including PLE EOS and QSA groups).
    let mut split = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    let mut out_split = vec![0.0f32; max_seq * h];
    for (a, b) in [(0usize, 3usize), (3, 4), (4, 6), (6, 7)] {
        model.run_chunk(&mut split, &tokens[a..b], &mut wa, &mut wb, &mut wh, &mut out_split);
    }
    assert_eq!(full.position(), tokens.len());
    assert_eq!(split.position(), tokens.len());
    assert_close_vec(
        "split vs full output",
        &out_split[..tokens.len() * h],
        &out_full[..tokens.len() * h],
        1e-5,
    );
    assert_states_close("split vs full", &split, &full);

    // Independent continuation token from the two equal final states.
    let cont = [11u32];
    model.run_chunk(&mut full, &cont, &mut wa, &mut wb, &mut wh, &mut out_full);
    model.run_chunk(&mut split, &cont, &mut wa, &mut wb, &mut wh, &mut out_split);
    assert_close_vec(
        "continuation output",
        &out_split[7 * h..8 * h],
        &out_full[7 * h..8 * h],
        1e-5,
    );
    assert_states_close("continuation", &split, &full);

    // Reset clears recurrent, convolution, KV/indexer, PLE history and position.
    split.reset();
    assert_eq!(split.position(), 0);
    let gdn = split.sequence.linear_state(0).unwrap();
    assert!(gdn.recurrent_state().iter().all(|&x| x == 0.0));
    assert!(gdn.conv_state().iter().all(|&x| x == 0.0));
    let qsa = split.sequence.full_state(1).unwrap();
    assert_eq!(qsa.len(), 0);
    assert_eq!(qsa.num_complete_groups(), 0);
    assert_eq!(qsa.tail_len(), 0);
    assert!(qsa.kv_keys().iter().all(|&x| x == 0.0));
    assert!(qsa.kv_values().iter().all(|&x| x == 0.0));
    assert!(qsa.group_keys().iter().all(|&x| x == 0.0));
    assert!(qsa.tail_keys().iter().all(|&x| x == 0.0));
    let ple = split.sequence.ple_state(0).unwrap();
    assert!(ple.history().iter().all(|&t| t == cfg.ple_eos_token_id as u32));
    assert!(ple.short_conv_state().iter().all(|&x| x == 0.0));

    // Re-running the prefix after reset matches a fresh session and the
    // causal prefix of the original full run.
    let mut fresh = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    let mut out_reset = vec![0.0f32; max_seq * h];
    let mut out_fresh = vec![0.0f32; max_seq * h];
    model.run_chunk(&mut split, &tokens[..3], &mut wa, &mut wb, &mut wh, &mut out_reset);
    model.run_chunk(&mut fresh, &tokens[..3], &mut wa, &mut wb, &mut wh, &mut out_fresh);
    assert_close_vec("reset vs fresh output", &out_reset[..3 * h], &out_fresh[..3 * h], 1e-5);
    assert_close_vec("reset vs original prefix", &out_reset[..3 * h], &out_full[..3 * h], 1e-5);
    assert_states_close("reset vs fresh", &split, &fresh);

    // Independent sessions: advancing/resetting one leaves the other untouched.
    let mut s1 = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    let mut s2 = Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap();
    let mut o1 = vec![0.0f32; max_seq * h];
    let mut o2 = vec![0.0f32; max_seq * h];
    model.run_chunk(&mut s1, &[4, 5], &mut wa, &mut wb, &mut wh, &mut o1);
    let fresh_snapshot = StateSnapshot::capture(&Qwen4RuntimeState::new(&cfg, max_seq, batch).unwrap());
    assert_eq!(StateSnapshot::capture(&s2), fresh_snapshot);
    let s1_snapshot = StateSnapshot::capture(&s1);
    assert_eq!(s1.position(), 2);
    model.run_chunk(&mut s2, &[7, 8, 9], &mut wa, &mut wb, &mut wh, &mut o2);
    assert_eq!(StateSnapshot::capture(&s1), s1_snapshot);
    assert_eq!(s2.position(), 3);
    let s2_snapshot = StateSnapshot::capture(&s2);
    s1.reset();
    assert_eq!(s1.position(), 0);
    assert_eq!(StateSnapshot::capture(&s2), s2_snapshot);
    assert!(max_abs(&o1[..2 * h], &o2[..2 * h]) > 0.0);
}

#[test]
fn qwen4_rejects_rollback_gpu_speculation_and_bad_chunks() {
    let cfg = tiny_config();
    let mut rt = Qwen4RuntimeState::new(&cfg, 16, 2).unwrap();
    assert_eq!(rt.begin_chunk(2).unwrap(), 0);
    // Not a real layer advance: full-attention state stays at 0, so finishing
    // must be rejected rather than silently advancing the managed position.
    let err = rt.finish_chunk(2).unwrap_err();
    assert!(matches!(err, CoreError::Format(_)), "unexpected error: {err}");
    assert_eq!(rt.position(), 0);

    // Chunk larger than prefill batch is rejected.
    let err = rt.begin_chunk(3).unwrap_err();
    assert!(matches!(err, CoreError::Format(_)), "unexpected error: {err}");
    // Context overflow is checked before mutating anything.
    let model = TinyModel::new();
    let h = cfg.n_embd;
    let hc_dim = cfg.hc_dim;
    let mut wa = vec![0.0f32; 8 * h];
    let mut wb = vec![0.0f32; 8 * h];
    let mut wh = vec![0.0f32; 8 * hc_dim];
    let mut out = vec![0.0f32; 4 * h];
    let mut full4 = Qwen4RuntimeState::new(&cfg, 4, 8).unwrap();
    model.run_chunk(&mut full4, &[4, 5, 1, 7], &mut wa, &mut wb, &mut wh, &mut out);
    assert_eq!(full4.position(), 4);
    assert!(matches!(
        full4.begin_chunk(1),
        Err(CoreError::ContextOverflow { used: 4, requested: 1, capacity: 4 })
    ));
    let mut big = Qwen4HybridState::new(&cfg, 4).unwrap();
    big.reset();
    assert_eq!(big.begin_chunk(4).unwrap(), 0);

    // Rollback/truncate explicitly unsupported and leaves state untouched.
    let before = StateSnapshot::capture(&rt);
    assert!(matches!(rt.truncate(0), Err(CoreError::Unsupported(_))));
    assert!(matches!(rt.rollback_to(0), Err(CoreError::Unsupported(_))));
    assert_eq!(StateSnapshot::capture(&rt), before);

    // Execution path validation: CPU no-GPU is allowed, active GPU/pinning and
    // speculative decoding are explicit Unsupported errors.
    assert!(validate_qwen4_execution_path(false, GpuLayersMode::Off, false).is_ok());
    assert!(validate_qwen4_execution_path(false, GpuLayersMode::Auto, false).is_ok());
    assert!(validate_qwen4_execution_path(false, GpuLayersMode::Fixed(0), false).is_ok());
    assert!(matches!(
        validate_qwen4_execution_path(true, GpuLayersMode::Off, false),
        Err(CoreError::Unsupported(_))
    ));
    assert!(matches!(
        validate_qwen4_execution_path(false, GpuLayersMode::Fixed(1), false),
        Err(CoreError::Unsupported(_))
    ));
    assert!(matches!(
        validate_qwen4_execution_path(false, GpuLayersMode::Off, true),
        Err(CoreError::Unsupported(_))
    ));

    // Invalid config/max_seq limits.
    assert!(matches!(Qwen4HybridState::new(&cfg, 0), Err(CoreError::Config(_))));
    assert!(matches!(Qwen4HybridState::new(&cfg, 17), Err(CoreError::Config(_))));
}

#[test]
fn qwen4_memory_plan_accounts_all_categories_and_shard_pages() {
    let cfg = tiny_config();
    let shards = [
        10_948_032u64,
        27_989_660_224u64,
        4_897_230_240u64,
    ];
    let hot = [0u64, 4097, 12_345];
    let active_weights = 64 * 1024 * 1024u64;
    let tokenizer_bytes = 40 * 1024 * 1024u64;
    let mut inputs = Qwen4MemoryInputs {
        requested_ctx: 16,
        prefill_batch: 3,
        shard_file_bytes: shards.to_vec(),
        shard_hot_bytes: hot.to_vec(),
        active_weight_bytes: active_weights,
        tokenizer_bytes,
        max_ram_bytes: None,
        gpu_backend_active: false,
        gpu_layers: GpuLayersMode::Off,
        speculative: false,
    };
    let plan = plan_qwen4_memory(&cfg, &inputs).unwrap();
    assert_eq!(plan.planned_ctx, 16);
    assert_eq!(plan.prefill_batch, 3);
    assert_eq!(plan.linear_layers, 1);
    assert_eq!(plan.full_layers, 1);
    assert_eq!(plan.ple_layers, 1);
    assert_eq!(plan.model_file_bytes, 32_897_838_496);
    assert_eq!(
        plan.state_allocation_bytes,
        Qwen4HybridState::allocation_bytes(&cfg, 16).unwrap() as u64
    );
    assert_eq!(
        plan.scratch_bytes,
        Qwen4Scratch::allocation_bytes(&cfg, 16, 3).unwrap() as u64
    );
    assert_eq!(plan.shard_hot_page_bytes, vec![0, 2 * QWEN4_PAGE_BYTES, 4 * QWEN4_PAGE_BYTES]);
    assert_eq!(plan.hot_page_bytes, 6 * QWEN4_PAGE_BYTES);
    assert_eq!(
        plan.total_memory_bytes,
        plan.state_allocation_bytes
            + plan.scratch_bytes
            + plan.tokenizer_bytes
            + plan.runtime_overhead_bytes
            + plan.active_weight_bytes
            + plan.hot_page_bytes
    );
    assert_eq!(plan.tokenizer_bytes, tokenizer_bytes);
    assert_eq!(plan.active_weight_bytes, active_weights);
    assert!(plan.runtime_overhead_bytes > 2 * 1024 * 1024);
    assert!(!plan.gpu_supported && !plan.rollback_supported && !plan.speculative_supported);
    assert!(plan.fits_budget);
    assert!(plan.warnings.is_empty());

    // Budget cap is exact and reports failure without hiding categories.
    inputs.max_ram_bytes = Some(plan.total_memory_bytes);
    assert!(plan_qwen4_memory(&cfg, &inputs).unwrap().fits_budget);
    inputs.max_ram_bytes = Some(plan.total_memory_bytes - 1);
    let tight = plan_qwen4_memory(&cfg, &inputs).unwrap();
    assert!(!tight.fits_budget);
    assert!(!tight.warnings.is_empty());
    inputs.max_ram_bytes = None;

    // Context is capped to training context (4 for tiny config via clone).
    let mut short = cfg.clone();
    short.n_ctx_train = 8;
    inputs.requested_ctx = 16;
    let capped = plan_qwen4_memory(&short, &inputs).unwrap();
    assert_eq!(capped.planned_ctx, 8);
    assert!(capped.ctx_reduced);
    assert!(!capped.warnings.is_empty());

    // Explicit unsupported paths and bad shard accounting fail cleanly.
    inputs.requested_ctx = 16;
    inputs.speculative = true;
    assert!(matches!(plan_qwen4_memory(&cfg, &inputs), Err(CoreError::Unsupported(_))));
    inputs.speculative = false;
    inputs.gpu_backend_active = true;
    assert!(matches!(plan_qwen4_memory(&cfg, &inputs), Err(CoreError::Unsupported(_))));
    inputs.gpu_backend_active = false;
    inputs.gpu_layers = GpuLayersMode::Fixed(1);
    assert!(matches!(plan_qwen4_memory(&cfg, &inputs), Err(CoreError::Unsupported(_))));
    inputs.gpu_layers = GpuLayersMode::Off;
    inputs.shard_hot_bytes[2] = shards[2] + 1;
    assert!(matches!(plan_qwen4_memory(&cfg, &inputs), Err(CoreError::Config(_))));
    inputs.shard_hot_bytes.pop();
    assert!(matches!(plan_qwen4_memory(&cfg, &inputs), Err(CoreError::Config(_))));
}
