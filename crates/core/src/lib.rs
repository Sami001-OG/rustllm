#![allow(
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::vec_init_then_push,
    clippy::manual_clamp,
    clippy::len_without_is_empty,
    clippy::manual_checked_ops,
    clippy::manual_memcpy,
    clippy::large_enum_variant,
    clippy::chunks_exact_to_as_chunks,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::if_same_then_else,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]
//! Core runtime for rustllm: zero-copy GGUF v3 loader, quantization layouts,
//! KV cache, pre-allocated scratch memory, transformer forward pass and
//! sampling.
//!
//! Crate layout:
//! * [`gguf`] — memmap2-backed GGUF v3 parser and typed tensor views
//! * [`config`] — Llama / Qwen2 / SmolLM hyper-parameter extraction
//! * [`kv_cache`] — pre-allocated FP16 and Q8_0 KV cache with GQA
//! * [`scratch`] — reusable activation arena
//! * [`model`] — validated zero-copy weight handles
//! * [`engine`] — batched prefill + single-token decode transformer runtime
//! * [`sampler`] — zero-allocation greedy / temperature / top-k / top-p / min-p sampler with penalties

pub mod backend;
pub mod budget;
pub mod config;
#[cfg(feature = "deepseek")]
pub mod deepseek;
pub mod engine;
pub mod error;
pub mod gguf;
pub mod gpu;
pub mod kv_cache;
pub mod model;
pub mod moe;
pub mod moe_cache;
#[cfg(feature = "moe-trace")]
pub mod moe_trace;
#[cfg(feature = "moe-page-policy")]
pub mod moe_page_policy;
pub mod packfile;
pub mod prefetch;
pub mod sampler;
#[cfg(feature = "split-gguf")]
pub mod split_gguf;
#[cfg(feature = "qwen4")]
pub mod qwen4_ple;
#[cfg(feature = "qwen4")]
mod qwen4_shapes;
#[cfg(feature = "qwen4")]
pub mod qwen4_model;
#[cfg(feature = "qwen4")]
pub mod qwen4_split_weights;
pub mod scratch;
pub mod speculative;

pub use backend::{Backend, CpuBackend};
pub use gpu::{gpu_supported_weight_type, GpuBackend, GpuDevice, GpuResident};
pub use budget::{
    kv_cache_bytes, plan_model, plan_model_path, plan_model_path_with_draft, plan_model_with,
    query_gpu_vram,
    query_system_memory, BudgetConfig, GpuLayersMode, GpuMemoryInfo, MemoryPlan, MoePlan,
    PlannedRepack, SystemMemory,
};
pub use config::{Architecture, ModelConfig, MoeGating, RopeYarn};
#[cfg(feature = "qwen4")]
pub use config::Qwen4Config;
#[cfg(feature = "deepseek")]
pub use deepseek::{
    DeepSeekConfig, DeepSeekModel, DeepSeekState, LinearWeight as DeepSeekLinearWeight,
    SafetensorsCheckpoint, SafetensorsShard,
};
#[cfg(feature = "qwen4")]
pub use model::{validate_qwen4_layout, validate_qwen4_shapes, Qwen4LayoutSummary};
pub use engine::{default_threads, Engine, EngineConfig, DEFAULT_MOE_CACHE_BYTES};
pub use error::{CoreError, GgufError, TensorError};
pub use gguf::{
    AlignmentPolicy, GgufFile, TensorInfo, TensorView, ValueType, CACHE_LINE, DEFAULT_ALIGNMENT,
    GGUF_MAGIC, GGUF_VERSION,
};
pub use kv_cache::{KvCache, KvCacheDtype};
pub use model::{LayerWeights, Model, ModelWeights, MoeWeights, RepackMode, StackedExperts};
pub use moe_cache::{CacheAccess, MoeCacheStats, MoeHotCache};
#[cfg(feature = "moe-trace")]
pub use moe_trace::{
    layer_weight_bytes, simulate_moe_retention, MoeExpertTrace, MoeRetentionPolicy,
    MoeRetentionSimulation, MoeTraceChunk, MoeTracePhase, MoeTraceRecord, MOE_TRACE_CAPACITY,
};
#[cfg(feature = "moe-page-policy")]
pub use moe_page_policy::{
    MoeExpertKey, MoeExpertPageMeta, MoeExpertPagePlan, MoeExpertPageState,
    MoeExpertPolicyStats, MoePagePlanTotals, MoePageRange,
};
pub use prefetch::MmapPrefetcher;
pub use packfile::{default_pack_path, write_pack_file, PackFileStats};
pub use sampler::{
    fill_sampling_distribution, sample_from_distribution, sample_from_filled, sample_residual,
    sample_token, sample_token_with_history, Rng, SampleParams, SamplingScratch,
};
#[cfg(feature = "split-gguf")]
pub use split_gguf::{SplitGguf, SplitTensorLocation, SplitTensorView};
#[cfg(feature = "qwen4")]
pub use qwen4_ple::Qwen4PleTable;
#[cfg(feature = "qwen4")]
pub use qwen4_model::{
    Qwen4AttentionWeights, Qwen4LayerObserver, Qwen4LayerWeights, Qwen4Model, Qwen4Weights,
};
#[cfg(feature = "qwen4")]
pub use qwen4_split_weights::{Qwen4QuantExperts, Qwen4SplitWeights};
#[cfg(feature = "qwen4")]
pub use budget::{plan_qwen4_memory, Qwen4MemoryInputs, Qwen4MemoryPlan, QWEN4_PAGE_BYTES};
#[cfg(feature = "qwen4")]
pub use engine::{validate_qwen4_execution_path, Qwen4RuntimeState};
#[cfg(feature = "qwen4")]
pub use kv_cache::{Qwen4HybridState, Qwen4LayerState};
#[cfg(feature = "qwen4")]
pub use scratch::Qwen4Scratch;
pub use scratch::Scratch;
pub use speculative::{
    argmax_logits, verify_draft_stochastic_step, verify_greedy_logits,
    verify_greedy_penalized_step, verify_ngram_stochastic_step, NgramIndex, SpeculativeStats,
    VerifyResult,
};

// Re-export quantization layouts so downstream crates only need `rustllm-core`.
pub use rustllm_kernels::quant::{
    BlockIQ4NL, BlockIQ4XS, BlockQ2_K, BlockQ3_K, BlockQ4_0, BlockQ4_1, BlockQ4_K, BlockQ5_0,
    BlockQ5_1, BlockQ5_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, BlockTQ1_0, BlockTQ2_0, TensorType,
};
