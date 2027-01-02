use crate::backend::{Backend, CpuBackend};
use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::gguf::GgufFile;
use crate::kv_cache::{KvCache, KvCacheDtype};
use crate::model::{
    FfnWeights, Model, ModelWeights, MoeWeights, StreamFileCachePlan, StreamPlan,
};
use crate::moe;
use crate::moe_cache::{CacheAccess, MoeCacheStats, MoeHotCache};
#[cfg(feature = "moe-page-policy")]
use crate::moe_page_policy::{MoeExpertPagePlan, MoeExpertPolicyStats};
use crate::prefetch::MmapPrefetcher;
use crate::scratch::{Scratch, MOE_WORKERS};
use rustllm_kernels::{
    self as kernels, KernelBackend, MatWeight, MoeBatchScratch, MoeDecodeScratch, MoeFfnExpert, QuantScratch,
    Resolved, TensorType,
};

/// Default byte budget for the adaptive MoE hot-expert cache.
pub const DEFAULT_MOE_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Runtime configuration for an inference [`Engine`].
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum context length (KV cache capacity). Decode fails cleanly when
    /// the context is full.
    pub max_seq: usize,
    pub kv_dtype: KvCacheDtype,
    pub backend: KernelBackend,
    /// Total worker threads including the calling thread.
    pub threads: usize,
    /// Maximum number of tokens processed in one batched prefill chunk.
    pub prefill_batch: usize,
    /// Optional override of the RoPE pair layout (normally derived from the
    /// architecture: Llama/SmolLM -> Adjacent, Qwen2 -> NeoX).
    pub rope_layout_override: Option<rustllm_kernels::RopeLayout>,
    /// Byte budget for the pre-allocated MoE hot-expert cache. Experts are
    /// pinned on first use and evicted by weighted LFU/LRU. Set to 0 to stream
    /// every expert directly from the mmap (prefetch still active). Ignored
    /// for dense models.
    pub moe_cache_bytes: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seq: 2048,
            kv_dtype: KvCacheDtype::F16,
            backend: KernelBackend::Auto,
            threads: default_threads(),
            prefill_batch: 32,
            rope_layout_override: None,
            moe_cache_bytes: DEFAULT_MOE_CACHE_BYTES,
        }
    }
}

/// Pick a sensible default thread count for big.LITTLE mobile CPUs.
///
/// On Linux/Android we read the scheduler's per-core capacity
/// (`/sys/devices/system/cpu/cpuN/cpu_capacity`) and use only the largest
/// (performance) cores, clamped to 1..=4 threads. Decode is memory-bandwidth
/// bound, and on asymmetric SoCs like 2x Cortex-A76 + 6x Cortex-A55 using the
/// efficiency cores adds synchronization overhead without throughput. When
/// capacity information is unavailable we fall back to a conservative core
/// count heuristic. The CLI/benchmark flags can always override this.
pub fn default_threads() -> usize {
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        let mut caps: Vec<usize> = Vec::new();
        for e in entries.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(e.path().join("cpu_capacity")) {
                if let Ok(v) = s.trim().parse::<usize>() {
                    caps.push(v);
                }
            }
        }
        if !caps.is_empty() {
            let max = *caps.iter().max().unwrap();
            let big = caps.iter().filter(|&&c| c == max).count();
            return big.clamp(1, 4);
        }
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_arch = "aarch64")]
    {
        match cores {
            0 | 1 => 1,
            2..=4 => cores - 1,
            _ => 6.min(cores - 1),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // x86_64 cloud VMs and desktops have homogeneous cores; without
        // big.LITTLE capacity data there is no reason to idle usable CPUs.
        cores.clamp(1, 8)
    }
}

/// Non-generic ownership bundle created once during engine construction.
/// Keeping setup/validation here prevents cold initialization code from being
/// duplicated for every `Backend` monomorphization.
struct EngineParts<'m> {
    cfg: ModelConfig,
    weights: ModelWeights<'m>,
    kv: KvCache,
    scratch: Scratch,
    moe_cache: MoeHotCache,
    prefetcher: MmapPrefetcher,
    max_seq: usize,
    prefill_batch: usize,
}

#[inline(never)]
fn build_engine_parts<'m>(
    model: &'m Model,
    config: &EngineConfig,
    streaming: bool,
) -> Result<EngineParts<'m>, CoreError> {
    let mut cfg = model.config().clone();
    if let Some(layout) = config.rope_layout_override {
        cfg.rope_layout = layout;
    }
    if config.max_seq == 0 {
        return Err(CoreError::Config("max_seq must be greater than zero".into()));
    }
    let max_seq = config.max_seq;
    let prefill_batch = config.prefill_batch.clamp(1, 128);
    let weights = model.weights()?;
    let kv = KvCache::for_config(&cfg, max_seq, config.kv_dtype)?;
    let scratch = Scratch::new(&cfg, max_seq, prefill_batch)?;
    let mut slot_stride = 0usize;
    let mut expert_instances = 0usize;
    if cfg.n_expert > 0 {
        for lw in &weights.layers {
            if let FfnWeights::Moe(m) = &lw.ffn {
                slot_stride = slot_stride.max(m.experts.expert_total_bytes());
                expert_instances = expert_instances.saturating_add(m.experts.n_expert);
            }
        }
    }
    // Stream mode keeps weights file-backed: no heap MoE hot cache and no
    // background prefetch thread (synchronous WILLNEED stays layer-scoped).
    let cache_capacity = if !streaming
        && cfg.n_expert > 0
        && slot_stride > 0
        && config.moe_cache_bytes > 0
    {
        (config.moe_cache_bytes / slot_stride).min(expert_instances)
    } else {
        0
    };
    let moe_cache = MoeHotCache::try_new(cache_capacity, slot_stride.max(1))?;
    let prefetcher = if cfg.n_expert > 0 && !streaming {
        let gguf = model.gguf();
        MmapPrefetcher::new(gguf.base_addr(), gguf.bytes().len())?
    } else {
        MmapPrefetcher::disabled()
    };
    Ok(EngineParts {
        cfg,
        weights,
        kv,
        scratch,
        moe_cache,
        prefetcher,
        max_seq,
        prefill_batch,
    })
}

#[inline(never)]
fn validate_logits_buffer(cfg: &ModelConfig, logits_out: &[f32]) -> Result<(), CoreError> {
    if logits_out.len() != cfg.n_vocab {
        return Err(CoreError::Format(format!(
            "logits buffer length {} != vocab size {}",
            logits_out.len(),
            cfg.n_vocab
        )));
    }
    Ok(())
}

#[inline(never)]
fn validate_token_ids(cfg: &ModelConfig, tokens: &[u32]) -> Result<(), CoreError> {
    for &tok in tokens {
        if tok as usize >= cfg.n_vocab {
            return Err(CoreError::InvalidToken {
                token: tok,
                vocab: cfg.n_vocab,
            });
        }
    }
    Ok(())
}

#[inline(never)]
fn validate_context_room(pos: usize, requested: usize, capacity: usize) -> Result<(), CoreError> {
    if pos.checked_add(requested).is_none_or(|end| end > capacity) {
        return Err(CoreError::ContextOverflow {
            used: pos,
            requested,
            capacity,
        });
    }
    Ok(())
}

/// Transformer inference engine: owns resolved weight handles, statically
/// dispatched execution backend, KV cache, and pre-allocated scratch buffers.
/// After construction, prefill and decode perform zero heap allocations.
///
/// `B` defaults to [`CpuBackend`], so existing `Engine<'m>` / `Engine::new`
/// call sites use the zero-vtable CPU path; GPU backends can instantiate
/// `Engine<'m, GpuBackend>` via [`Engine::new_with_backend`].
pub struct Engine<'m, B: Backend = CpuBackend> {
    model: &'m Model,
    cfg: ModelConfig,
    weights: ModelWeights<'m>,
    backend: B,
    kv: KvCache,
    scratch: Scratch,
    moe_cache: MoeHotCache,
    prefetcher: MmapPrefetcher,
    max_seq: usize,
    prefill_batch: usize,
    pos: usize,
    stream_file_cache: Option<StreamFileCachePlan>,
}

impl<'m> Engine<'m, CpuBackend> {
    /// Create a CPU engine with the runtime-selected SIMD backend.
    pub fn new(model: &'m Model, config: EngineConfig) -> Result<Self, CoreError> {
        let backend = CpuBackend::new(config.backend, config.threads)?;
        Self::new_with_backend(model, config, backend)
    }
}

impl<'m, B: Backend> Engine<'m, B> {
    /// Create an engine with an explicitly constructed backend (used by GPU
    /// backends and tests; CPU callers can keep using [`Engine::new`]).
    pub fn new_with_backend(
        model: &'m Model,
        config: EngineConfig,
        backend: B,
    ) -> Result<Self, CoreError> {
        let streaming = model.is_streaming();
        if streaming && !backend.supports_stream_release() {
            return Err(CoreError::Unsupported(
                "RepackMode::Stream requires a CPU backend with raw file-backed weights".into(),
            ));
        }
        let EngineParts {
            cfg,
            weights,
            kv,
            scratch,
            moe_cache,
            prefetcher,
            max_seq,
            prefill_batch,
        } = build_engine_parts(model, &config, streaming)?;
        let mut backend = backend;
        backend.prepare_model(&cfg, &weights, max_seq, prefill_batch)?;
        Ok(Self {
            model,
            cfg,
            weights,
            backend,
            kv,
            scratch,
            moe_cache,
            prefetcher,
            max_seq,
            prefill_batch,
            pos: 0,
            stream_file_cache: None,
        })
    }

    /// Access the active execution backend.
    pub fn exec_backend(&self) -> &B {
        &self.backend
    }

    /// Enable adaptive file-cache retention for dense and MoE Stream models
    /// when an explicit CPU memory cap was provided. `retained_bytes` is the
    /// budget left for hot layer file-cache pages after reserving scratch, KV,
    /// non-layer weights, active-layer working set, and runtime overhead.
    /// Ask the OS to discard file-cache pages outside this budget after
    /// releasing their mappings. MoE heap hot-expert caching stays disabled.
    /// Must be called before prefill/decode (allocation-free afterwards).
    pub fn configure_stream_file_cache_budget(
        &mut self,
        retained_bytes: u64,
    ) -> Result<(), CoreError> {
        if !self.model.is_streaming() {
            return Err(CoreError::Unsupported(
                "adaptive stream file cache requires RepackMode::Stream".into(),
            ));
        }
        self.stream_file_cache = self
            .model
            .stream_plan()
            .and_then(|p| StreamFileCachePlan::new(p, retained_bytes));
        Ok(())
    }

    pub fn model(&self) -> &'m Model {
        self.model
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn weights(&self) -> &ModelWeights<'m> {
        &self.weights
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    #[inline]
    pub fn threads(&self) -> usize {
        self.backend.threads()
    }

    #[inline]
    pub fn backend(&self) -> KernelBackend {
        self.backend.kernel_backend()
    }

    #[inline]
    pub fn resolved(&self) -> Resolved {
        self.backend.resolved()
    }

    #[inline]
    pub fn kv_dtype(&self) -> KvCacheDtype {
        self.kv.dtype()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv.bytes()
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch.bytes()
    }

    /// Number of fused single-token MoE decode passes executed (diagnostic).
    pub fn moe_fused_decode_steps(&self) -> u64 {
        self.scratch.moe_fused_steps
    }

    /// MoE hot-expert cache statistics (None for dense models).
    pub fn moe_cache_stats(&self) -> Option<MoeCacheStats> {
        if self.cfg.n_expert > 0 {
            Some(self.moe_cache.stats())
        } else {
            None
        }
    }

    /// Bytes allocated for the MoE hot-expert cache (0 for dense models or
    /// when streaming with `moe_cache_bytes = 0`).
    pub fn moe_cache_bytes(&self) -> usize {
        self.moe_cache.bytes()
    }

    /// M02 benchmark-only expert-reuse trace (None for dense models when the
    /// `moe-trace` feature is enabled).
    #[cfg(feature = "moe-trace")]
    pub fn moe_trace(&self) -> Option<&crate::moe_trace::MoeExpertTrace> {
        self.scratch.moe_trace.as_ref()
    }

    /// Clear the preallocated MoE trace in place (no allocation).
    #[cfg(feature = "moe-trace")]
    pub fn clear_moe_trace(&mut self) {
        if let Some(trace) = self.scratch.moe_trace.as_mut() {
            trace.clear();
        }
    }

    /// Enable/disable M02 tracing without changing computation or allocating.
    #[cfg(feature = "moe-trace")]
    pub fn set_moe_trace_enabled(&mut self, enabled: bool) {
        if let Some(trace) = self.scratch.moe_trace.as_mut() {
            trace.set_enabled(enabled);
        }
    }

    /// M03 experimental expert-level mapped-page retention switch. Requires a
    /// Stream-loaded MoE model; `enabled=false` restores the existing
    /// whole-layer/dense release policy. `hot_bytes` is the per-layer budget
    /// for retained routed-expert owned pages; call before inference.
    #[cfg(feature = "moe-page-policy")]
    pub fn configure_moe_expert_page_policy(
        &mut self,
        enabled: bool,
        hot_bytes: u64,
    ) -> Result<(), CoreError> {
        if !self.model.is_streaming() {
            return Err(CoreError::Unsupported(
                "MoE expert page policy requires RepackMode::Stream".into(),
            ));
        }
        if self.cfg.n_expert == 0 {
            return Err(CoreError::Unsupported(
                "MoE expert page policy requires an MoE model".into(),
            ));
        }
        let Some(state) = self.scratch.moe_page_policy.as_mut() else {
            return Err(CoreError::Unsupported(
                "MoE expert page policy state unavailable".into(),
            ));
        };
        state.configure(enabled, hot_bytes);
        Ok(())
    }

    /// M03 experimental policy counters (None when dense/feature state absent).
    #[cfg(feature = "moe-page-policy")]
    pub fn moe_expert_page_policy_stats(&self) -> Option<MoeExpertPolicyStats> {
        self.scratch
            .moe_page_policy
            .as_ref()
            .map(|state| state.stats())
    }

    /// Retained-expert mask for `layer` from the last policy release.
    #[cfg(feature = "moe-page-policy")]
    pub fn moe_expert_page_policy_retained(&self, layer: usize) -> Option<&[bool]> {
        self.scratch
            .moe_page_policy
            .as_ref()
            .and_then(|state| state.retained_mask(layer))
    }

    /// Reset the sequence position (KV cache contents are logically discarded;
    /// new appends overwrite old entries).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.kv.reset();
        self.backend.reset_kv();
        #[cfg(feature = "moe-page-policy")]
        if let Some(state) = self.scratch.moe_page_policy.as_mut() {
            state.reset();
        }
    }

    /// Roll the KV cache and logical position back to `new_len` tokens
    /// (zero heap allocations; exact F16/Q8_0 metadata restoration).
    pub fn truncate(&mut self, new_len: usize) -> Result<(), CoreError> {
        if new_len > self.pos {
            return Err(CoreError::Format(format!(
                "engine truncate to {new_len} beyond current position {}",
                self.pos
            )));
        }
        self.kv.truncate(new_len)?;
        self.backend.truncate_kv(new_len);
        self.pos = new_len;
        Ok(())
    }

    /// Run batched prefill over `tokens` starting at the current position and
    /// return the logits for the last token in `logits_out` (`n_vocab` floats).
    ///
    /// Long prompts are processed in chunks of `prefill_batch` tokens; KV cache
    /// entries for earlier chunks remain valid across chunks.
    pub fn prefill(&mut self, tokens: &[u32], logits_out: &mut [f32]) -> Result<(), CoreError> {
        if tokens.is_empty() {
            return Err(CoreError::Config("prefill requires at least one token".into()));
        }
        validate_logits_buffer(&self.cfg, logits_out)?;
        let start = self.pos;
        let total = tokens.len();
        validate_context_room(start, total, self.max_seq)?;
        validate_token_ids(&self.cfg, tokens)?;

        // In offline-sidecar mode, release any resident packed sidecar pages
        // before prefill reads the raw GGUF matrix rows (prefill still uses
        // the zero-copy rows; decode uses the packed sidecar).
        self.model.release_sidecar_pages();
        #[cfg(feature = "moe-trace")]
        {
            self.scratch.moe_trace_phase = crate::moe_trace::MoeTracePhase::Prefill;
        }
        let stream_plan = self.model.stream_plan();
        let stream_file_cache = self.stream_file_cache.as_ref();
        #[cfg(feature = "moe-page-policy")]
        let moe_page_plan = self.model.moe_page_plan();
        let mut off = 0usize;
        while off < total {
            let n = (total - off).min(self.prefill_batch);
            let is_last = off + n == total;
            let chunk = &tokens[off..off + n];
            // For intermediate chunks the logits buffer is not touched.
            let gguf = self.model.gguf();
            if is_last {
                forward_chunk(
                    &self.cfg,
                    &self.weights,
                    &self.backend,
                    &mut self.kv,
                    &mut self.scratch,
                    &mut self.moe_cache,
                    &self.prefetcher,
                    gguf,
                    stream_plan,
                    stream_file_cache,
                    start + off,
                    chunk,
                    true,
                    false,
                    true,
                    false,
                    logits_out,
                    #[cfg(feature = "moe-page-policy")]
                    moe_page_plan,
                )?;
            } else {
                forward_chunk(
                    &self.cfg,
                    &self.weights,
                    &self.backend,
                    &mut self.kv,
                    &mut self.scratch,
                    &mut self.moe_cache,
                    &self.prefetcher,
                    gguf,
                    stream_plan,
                    stream_file_cache,
                    start + off,
                    chunk,
                    false,
                    false,
                    true,
                    false,
                    &mut [],
                    #[cfg(feature = "moe-page-policy")]
                    moe_page_plan,
                )?;
            }
            off += n;
        }
        self.model.release_raw_packed_pages();
        self.pos = start + total;
        Ok(())
    }

    /// Append `tokens` at the current position and run one batched forward
    /// pass, writing full-vocabulary logits for EVERY token into `logits_all`
    /// (`tokens.len() * n_vocab` floats, token-major). Used by speculative
    /// verification; zero heap allocations.
    pub fn verify_tokens(
        &mut self,
        tokens: &[u32],
        logits_all: &mut [f32],
    ) -> Result<(), CoreError> {
        if tokens.is_empty() {
            return Err(CoreError::Config("verify_tokens requires at least one token".into()));
        }
        let vocab = self.cfg.n_vocab;
        if logits_all.len() != tokens.len() * vocab {
            return Err(CoreError::Format(format!(
                "verify logits length {} != tokens {} * vocab {vocab}",
                logits_all.len(),
                tokens.len()
            )));
        }
        let start = self.pos;
        let total = tokens.len();
        validate_context_room(start, total, self.max_seq)?;
        validate_token_ids(&self.cfg, tokens)?;
        self.model.release_sidecar_pages();
        #[cfg(feature = "moe-trace")]
        {
            self.scratch.moe_trace_phase = crate::moe_trace::MoeTracePhase::Verify;
        }
        let stream_plan = self.model.stream_plan();
        let stream_file_cache = self.stream_file_cache.as_ref();
        #[cfg(feature = "moe-page-policy")]
        let moe_page_plan = self.model.moe_page_plan();
        let mut off = 0usize;
        while off < total {
            let n = (total - off).min(self.prefill_batch);
            let chunk = &tokens[off..off + n];
            let out = &mut logits_all[off * vocab..(off + n) * vocab];
            forward_chunk(
                &self.cfg,
                &self.weights,
                &self.backend,
                &mut self.kv,
                &mut self.scratch,
                &mut self.moe_cache,
                &self.prefetcher,
                self.model.gguf(),
                stream_plan,
                stream_file_cache,
                start + off,
                chunk,
                true,
                true,
                true,
                true,
                out,
                #[cfg(feature = "moe-page-policy")]
                moe_page_plan,
            )?;
            off += n;
        }
        self.model.release_raw_packed_pages();
        self.pos = start + total;
        Ok(())
    }

    /// Decode a single token at the current position. Zero heap allocations.
    pub fn decode(&mut self, token: u32, logits_out: &mut [f32]) -> Result<(), CoreError> {
        validate_logits_buffer(&self.cfg, logits_out)?;
        validate_token_ids(&self.cfg, &[token])?;
        validate_context_room(self.pos, 1, self.max_seq)?;
        #[cfg(feature = "moe-trace")]
        {
            self.scratch.moe_trace_phase = crate::moe_trace::MoeTracePhase::Decode;
        }
        let stream_plan = self.model.stream_plan();
        let stream_file_cache = self.stream_file_cache.as_ref();
        #[cfg(feature = "moe-page-policy")]
        let moe_page_plan = self.model.moe_page_plan();
        forward_chunk(
            &self.cfg,
            &self.weights,
            &self.backend,
            &mut self.kv,
            &mut self.scratch,
            &mut self.moe_cache,
            &self.prefetcher,
            self.model.gguf(),
            stream_plan,
            stream_file_cache,
            self.pos,
            &[token],
            true,
            false,
            true,
            false,
            logits_out,
            #[cfg(feature = "moe-page-policy")]
            moe_page_plan,
        )?;
        self.pos += 1;
        Ok(())
    }
}

#[inline]
fn fill_rope_tables(
    inv_freq: &[f32],
    cos: &mut [f32],
    sin: &mut [f32],
    pos: usize,
    mscale: f32,
) {
    let pos_f = pos as f32;
    for j in 0..inv_freq.len() {
        let angle = pos_f * inv_freq[j];
        let (s, c) = angle.sin_cos();
        cos[j] = c * mscale;
        sin[j] = s * mscale;
    }
}

/// Process one batch (`tokens.len() <= prefill_batch`) through all layers.
/// All buffers live in `sc`; no heap allocation occurs.
#[allow(clippy::too_many_arguments)]
fn forward_chunk<B: Backend>(
    cfg: &ModelConfig,
    w: &ModelWeights<'_>,
    backend: &B,
    kv: &mut KvCache,
    sc: &mut Scratch,
    moe_cache: &mut MoeHotCache,
    prefetcher: &MmapPrefetcher,
    gguf: &GgufFile,
    stream_plan: Option<&StreamPlan>,
    stream_file_cache: Option<&StreamFileCachePlan>,
    start_pos: usize,
    tokens: &[u32],
    want_logits: bool,
    all_logits: bool,
    prefix_exact_q8_k: bool,
    exact_batch: bool,
    logits_out: &mut [f32],
    #[cfg(feature = "moe-page-policy")]
    moe_page_plan: Option<&MoeExpertPagePlan>,
) -> Result<(), CoreError> {
    let n = tokens.len();
    debug_assert!(n >= 1 && n <= sc.max_batch);
    let ne = cfg.n_embd;
    let qd = cfg.q_dim;
    let kvd = cfg.kv_dim;
    let ffn = cfg.n_ffn;
    let hd = cfg.head_dim;
    let n_head = cfg.n_head;
    let n_kv = cfg.n_head_kv;
    let total_len = start_pos + n;
    if total_len > sc.max_seq || total_len > kv.max_seq() {
        return Err(CoreError::ContextOverflow {
            used: start_pos,
            requested: n,
            capacity: kv.max_seq(),
        });
    }
    if want_logits {
        let need = if all_logits { n * cfg.n_vocab } else { cfg.n_vocab };
        if logits_out.len() != need {
            return Err(CoreError::Format("logits buffer size mismatch".into()));
        }
    }

    #[cfg(feature = "moe-trace")]
    {
        let phase = sc.moe_trace_phase;
        let chunk = sc
            .moe_trace
            .as_mut()
            .and_then(|trace| trace.begin_chunk(phase, start_pos, n));
        sc.moe_trace_chunk = chunk;
    }

    // ---- Token embeddings (dequantize one row per token into the arena) ----
    let emb_ty = w.token_embd.ty();
    let emb_row_bytes = emb_ty
        .row_bytes(ne)
        .ok_or_else(|| CoreError::Config(format!("unsupported token embedding type {}", emb_ty.name())))?;
    let emb_data = w.token_embd.data();
    for (t, &tok) in tokens.iter().enumerate() {
        let off = tok as usize * emb_row_bytes;
        let row = &emb_data[off..off + emb_row_bytes];
        kernels::dequantize_raw(emb_ty, row, &mut sc.x[t * ne..(t + 1) * ne])
            .map_err(CoreError::Kernel)?;
    }

    // Cache RoPE tables for every token in this chunk once; all layers reuse
    // the same positions.
    let rope_half = sc.rope_inv_freq.len();
    for t in 0..n {
        let (cos_t, sin_t) = {
            let base = t * rope_half;
            let (cos_all, sin_all) = (&mut sc.rope_cos, &mut sc.rope_sin);
            (
                &mut cos_all[base..base + rope_half],
                &mut sin_all[base..base + rope_half],
            )
        };
        fill_rope_tables(
            &sc.rope_inv_freq,
            cos_t,
            sin_t,
            start_pos + t,
            cfg.rope_attn_factor,
        );
    }

    // Device-resident GPU prefix: when the backend can run the leading
    // GPU-pinned dense layers without host round-trips it uploads the chunk's
    // hidden state once, executes those layers (and the LM head when every
    // layer is on the GPU) on device, and downloads either the boundary hidden
    // state or the final logits once.
    let mut gpu_done = 0usize;
    if rope_half > 0 || cfg.n_layers > 0 {
        let cos_slice = &sc.rope_cos[..n * rope_half];
        let sin_slice = &sc.rope_sin[..n * rope_half];
        let hidden_slice = &mut sc.x[..n * ne];
        let logits_slice: &mut [f32] = if want_logits { logits_out } else { &mut [] };
        gpu_done = backend.gpu_forward_resident(
            cfg,
            w,
            kv.dtype(),
            start_pos,
            n,
            hidden_slice,
            cos_slice,
            sin_slice,
            want_logits,
            all_logits,
            logits_slice,
        )?;
    }
    let gpu_logits_done = want_logits && gpu_done == cfg.n_layers;

    for l in gpu_done..cfg.n_layers {
        backend.begin_layer(l);
        let lw = &w.layers[l];

        // ---- Pre-attention RMSNorm ----
        for t in 0..n {
            let (before, after) = sc.x.split_at(t * ne);
            let _ = before;
            let x_t = &after[..ne];
            let (xb_before, xb_after) = sc.xb.split_at_mut(t * ne);
            let _ = xb_before;
            backend.rmsnorm(x_t, lw.attn_norm, &mut xb_after[..ne], cfg.rms_eps);
        }

        // ---- Fused QKV projections ----
        {
            let xs: &[f32] = &sc.xb[..n * ne];
            let mut ys: [&mut [f32]; 3] = [
                &mut sc.q[..n * qd],
                &mut sc.k[..n * kvd],
                &mut sc.v[..n * kvd],
            ];
            let ws = [lw.attn_q, lw.attn_k, lw.attn_v];
            backend.matmul_quant(&ws, xs, n, &mut ys, &mut sc.quant, exact_batch)?;
        }

        // ---- Optional Q/K RMSNorm before RoPE ----
        // Qwen3 stores per-head weights (`[head_dim]`); OLMoE stores
        // full-projection weights (`[q_dim]` / `[kv_dim]`).
        if let (Some(qn), Some(kn)) = (lw.q_norm, lw.k_norm) {
            let q_whole = qn.len() == qd;
            let k_whole = kn.len() == kvd;
            for t in 0..n {
                if q_whole {
                    let off = t * qd;
                    let xq = &sc.q[off..off + qd];
                    backend.rmsnorm(xq, qn, &mut sc.qk_norm_tmp[..qd], cfg.rms_eps);
                    sc.q[off..off + qd].copy_from_slice(&sc.qk_norm_tmp[..qd]);
                } else {
                    for h in 0..n_head {
                        let off = t * qd + h * hd;
                        let xq = &sc.q[off..off + hd];
                        backend.rmsnorm(xq, qn, &mut sc.qk_norm_tmp[..hd], cfg.rms_eps);
                        sc.q[off..off + hd].copy_from_slice(&sc.qk_norm_tmp[..hd]);
                    }
                }
                if k_whole {
                    let off = t * kvd;
                    let xk = &sc.k[off..off + kvd];
                    backend.rmsnorm(xk, kn, &mut sc.qk_norm_tmp[..kvd], cfg.rms_eps);
                    sc.k[off..off + kvd].copy_from_slice(&sc.qk_norm_tmp[..kvd]);
                } else {
                    for h in 0..n_kv {
                        let off = t * kvd + h * hd;
                        let xk = &sc.k[off..off + hd];
                        backend.rmsnorm(xk, kn, &mut sc.qk_norm_tmp[..hd], cfg.rms_eps);
                        sc.k[off..off + hd].copy_from_slice(&sc.qk_norm_tmp[..hd]);
                    }
                }
            }
        }

        // ---- RoPE for Q and K at each token's absolute position ----
        for t in 0..n {
            let base = t * rope_half;
            let cos_t = &sc.rope_cos[base..base + rope_half];
            let sin_t = &sc.rope_sin[base..base + rope_half];
            let q_slice = &mut sc.q[t * qd..(t + 1) * qd];
            backend.rope(
                cfg.rope_layout,
                q_slice,
                n_head,
                hd,
                cfg.rope_dim,
                cos_t,
                sin_t,
            );
            let k_slice = &mut sc.k[t * kvd..(t + 1) * kvd];
            backend.rope(
                cfg.rope_layout,
                k_slice,
                n_kv,
                hd,
                cfg.rope_dim,
                cos_t,
                sin_t,
            );
        }

        // ---- Append the whole chunk to the KV cache before attention ----
        backend.copy_kv(
            cfg,
            kv,
            l,
            start_pos,
            &sc.k[..n * kvd],
            &sc.v[..n * kvd],
            n,
        )?;

        // ---- GQA causal attention ----
        // Each KV head is dequantized once per layer/chunk into F32 scratch
        // and shared by every query token and query head in its GQA group.
        backend.attention_gqa(
            cfg,
            kv,
            l,
            &sc.q[..n * qd],
            n,
            start_pos,
            &mut sc.attn_k,
            &mut sc.attn_v,
            &mut sc.attn_scores,
            &mut sc.attn_out[..n * qd],
            prefix_exact_q8_k,
        )?;

        // ---- Attention output projection + residual ----
        {
            let mut ys: [&mut [f32]; 1] = [&mut sc.proj[..n * ne]];
            let ws = [lw.attn_output];
            backend.matmul_quant(&ws, &sc.attn_out[..n * qd], n, &mut ys, &mut sc.quant, exact_batch)?;
        }
        for t in 0..n {
            let (_, x_after) = sc.x.split_at_mut(t * ne);
            backend.add_residual(&mut x_after[..ne], &sc.proj[t * ne..(t + 1) * ne]);
        }

        // ---- Pre-FFN RMSNorm ----
        for t in 0..n {
            let x_t = &sc.x[t * ne..(t + 1) * ne];
            let (_, xb_after) = sc.xb.split_at_mut(t * ne);
            backend.rmsnorm(x_t, lw.ffn_norm, &mut xb_after[..ne], cfg.rms_eps);
        }

        // ---- Feed-forward block (dense SwiGLU or MoE) ----
        match &lw.ffn {
            FfnWeights::Dense { gate, up, down } => {
                // Fused SwiGLU gate + up projections.
                {
                    let xs: &[f32] = &sc.xb[..n * ne];
                    let mut ys: [&mut [f32]; 2] =
                        [&mut sc.gate[..n * ffn], &mut sc.up[..n * ffn]];
                    let ws = [*gate, *up];
                    backend.matmul_quant(&ws, xs, n, &mut ys, &mut sc.quant, exact_batch)?;
                }
                if n > 1 {
                    let gate_ptr = sc.gate.as_mut_ptr() as usize;
                    let up = &sc.up[..n * ffn];
                    let threads = backend.threads();
                    backend.parallel_for(n, threads, &|_, t| unsafe {
                        let gate = core::slice::from_raw_parts_mut(
                            (gate_ptr as *mut f32).add(t * ffn),
                            ffn,
                        );
                        backend.swiglu(gate, &up[t * ffn..(t + 1) * ffn]);
                    });
                } else {
                    for t in 0..n {
                        let (_, gate_after) = sc.gate.split_at_mut(t * ffn);
                        backend.swiglu(&mut gate_after[..ffn], &sc.up[t * ffn..(t + 1) * ffn]);
                    }
                }

                // Down projection into `proj`.
                {
                    let xs: &[f32] = &sc.gate[..n * ffn];
                    let mut ys: [&mut [f32]; 1] = [&mut sc.proj[..n * ne]];
                    let ws = [*down];
                    backend.matmul_quant(&ws, xs, n, &mut ys, &mut sc.quant, exact_batch)?;
                }
            }
            FfnWeights::Moe(m) => {
                forward_moe_into_proj(
                    cfg, m, backend, sc, moe_cache, prefetcher, gguf, l as u32, n,
                    exact_batch,
                )?;
            }
        }
        for t in 0..n {
            let (_, x_after) = sc.x.split_at_mut(t * ne);
            backend.add_residual(&mut x_after[..ne], &sc.proj[t * ne..(t + 1) * ne]);
        }

        // Every consumer of layer `l` (attention, norms, dense/MoE/shared FFN
        // and biases) has completed and the backend's worker tasks have joined.
        // Drop this completed layer's full weight pages before moving on so
        // resident streaming weights stay bounded to one layer plus readahead.
        if let Some(plan) = stream_plan {
            let evict_file_cache = stream_file_cache
                .is_some_and(|cache| cache.evicts_layer(l));
            #[cfg(feature = "moe-page-policy")]
            {
                let policy_active = sc
                    .moe_page_policy
                    .as_ref()
                    .is_some_and(|state| state.enabled());
                if policy_active {
                    if let (Some(moe_plan), Some(state)) =
                        (moe_page_plan, sc.moe_page_policy.as_mut())
                    {
                        if moe_plan.is_moe_layer(l) {
                            state.release_layer(moe_plan, gguf, l, evict_file_cache);
                        } else {
                            plan.release_layer(gguf, l, evict_file_cache);
                        }
                    } else {
                        plan.release_layer(gguf, l, evict_file_cache);
                    }
                } else {
                    plan.release_layer(gguf, l, evict_file_cache);
                }
            }
            #[cfg(not(feature = "moe-page-policy"))]
            plan.release_layer(gguf, l, evict_file_cache);
        }
    }

    // ---- Final norm + LM head for the last token (or all tokens) ----
    if want_logits && !gpu_logits_done {
        if all_logits {
            debug_assert_eq!(logits_out.len(), n * cfg.n_vocab);
            for t in 0..n {
                let x_t = &sc.x[ne * t..ne * (t + 1)];
                let (_, xb_after) = sc.xb.split_at_mut(ne * t);
                backend.rmsnorm(x_t, w.output_norm, &mut xb_after[..ne], cfg.rms_eps);
            }
            let mut ys: [&mut [f32]; 1] = [logits_out];
            let ws = [w.output];
            backend.matmul_quant(&ws, &sc.xb[..ne * n], n, &mut ys, &mut sc.quant, exact_batch)?;
        } else {
            let last = n - 1;
            {
                let x_last = &sc.x[last * ne..(last + 1) * ne];
                backend.rmsnorm(x_last, w.output_norm, &mut sc.xb[..ne], cfg.rms_eps);
            }
            let mut ys: [&mut [f32]; 1] = [logits_out];
            let ws = [w.output];
            backend.matmul_quant(&ws, &sc.xb[..ne], 1, &mut ys, &mut sc.quant, exact_batch)?;
        }
    }

    Ok(())
}

/// Run one MoE layer's router, optional mmap prefetch, hot-expert cache
/// insertion/lookup and expert SwiGLU blocks, accumulating the weighted sum
/// plus optional shared-expert branch into `sc.proj[..n * n_embd]`.
/// Zero heap allocations: all state lives in `sc` and the pre-allocated cache.
#[allow(clippy::too_many_arguments)]
fn forward_moe_into_proj<B: Backend>(
    cfg: &ModelConfig,
    moe: &MoeWeights<'_>,
    backend: &B,
    sc: &mut Scratch,
    cache: &mut MoeHotCache,
    prefetcher: &MmapPrefetcher,
    gguf: &GgufFile,
    layer: u32,
    n: usize,
    exact_batch: bool,
) -> Result<(), CoreError> {
    let ne = cfg.n_embd;
    let n_exp = cfg.n_expert;
    let k = cfg.n_expert_used;
    let width = moe.experts.n_ff_exp;
    let max_pairs = n * k;
    debug_assert!(n * n_exp <= sc.moe_logits.len());
    debug_assert!(max_pairs <= sc.moe_selected.len());
    debug_assert!(width <= sc.moe_hidden.len());
    debug_assert!(n <= sc.moe_gather_tokens.len());

    // 1. Batched router logits for all tokens in the chunk.
    {
        let xs: &[f32] = &sc.xb[..n * ne];
        let mut ys: [&mut [f32]; 1] = [&mut sc.moe_logits[..n * n_exp]];
        let ws = [moe.router];
        backend.matmul_quant(&ws, xs, n, &mut ys, &mut sc.quant, exact_batch)?;
    }

    // 2. Gating + deterministic top-k selection per token.
    for t in 0..n {
        let logits = &mut sc.moe_logits[t * n_exp..(t + 1) * n_exp];
        let sel_off = t * k;
        let selected = &mut sc.moe_selected[sel_off..sel_off + k];
        let weights = &mut sc.moe_weights[sel_off..sel_off + k];
        moe::route_token(logits, cfg, selected, weights);
    }

    // Zero the residual destination; routed and shared experts accumulate here.
    for v in sc.proj[..n * ne].iter_mut() {
        *v = 0.0;
    }

    // 3. Build the ordered unique-expert list for this chunk (one weight
    //    lookup/matmul group per expert regardless of how many tokens chose it).
    let mut unique = 0usize;
    for idx in 0..max_pairs {
        let e = sc.moe_selected[idx];
        let w = sc.moe_weights[idx];
        if w == 0.0 {
            continue;
        }
        let mut seen = false;
        for prev in 0..unique {
            if sc.moe_unique_experts[prev] == e {
                seen = true;
                break;
            }
        }
        if !seen {
            sc.moe_unique_experts[unique] = e;
            unique += 1;
        }
    }

    #[cfg(feature = "moe-page-policy")]
    if let Some(state) = sc.moe_page_policy.as_mut() {
        if state.enabled() {
            for ui in 0..unique {
                state.observe(layer, sc.moe_unique_experts[ui]);
            }
        }
    }

    #[cfg(feature = "moe-trace")]
    {
        if let (Some(trace), Some(chunk)) = (sc.moe_trace.as_mut(), sc.moe_trace_chunk) {
            let bytes = moe.experts.expert_total_bytes() as u64;
            for ui in 0..unique {
                let e = sc.moe_unique_experts[ui];
                trace.record_event(layer, e, bytes, chunk);
            }
        }
    }

    // 4. Advise the OS to prefetch unique selected experts that are not
    //    resident in the hot cache (background MADV_WILLNEED worker; falls
    //    back to synchronous advice if the worker queue is full/disabled).
    for ui in 0..unique {
        let e = sc.moe_unique_experts[ui] as usize;
        if cache.contains(layer, e as u32) {
            continue;
        }
        let ex = &moe.experts;
        let ranges = [
            (
                ex.gate_file_offset + e * ex.gate_expert_bytes,
                ex.gate_expert_bytes,
            ),
            (
                ex.up_file_offset + e * ex.up_expert_bytes,
                ex.up_expert_bytes,
            ),
            (
                ex.down_file_offset + e * ex.down_expert_bytes,
                ex.down_expert_bytes,
            ),
        ];
        let mut issued = false;
        for (off, len) in ranges {
            if prefetcher.enqueue(off, len) {
                issued = true;
            } else {
                let _ = gguf.advise_range_willneed(off, len);
                issued = true;
            }
        }
        if issued {
            cache.note_prefetch();
        }
    }

    // 5. Routed experts. Single-token decode parallelizes all active experts
    //    in ONE thread-pool dispatch (each task runs serial gate+up/down with
    //    a private pre-allocated scratch lane, eliminating per-expert
    //    barriers). Batched prefill/verification groups tokens per unique
    //    expert and runs the 4-token SIMD GEMM tile inside matmul_multi.
    // 5a. Fused single-token decode: every selected expert's gate/up/SwiGLU
    //     and down rows are load-balanced across the pool in two dynamic
    //     dispatches with one shared activation quantization. Fine-grained
    //     row tasks use all threads even when few experts are selected.
    const FUSED_MAX_EXPERTS: usize = 16;
    let mut fused_done = false;
    if n == 1
        && unique > 0
        && unique <= FUSED_MAX_EXPERTS
        && backend.moe_decode_supported(
            moe.experts.gate.ty,
            moe.experts.up.ty,
            moe.experts.down.ty,
            ne,
            width,
        )
    {
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            let status = match cache.access(layer, e as u32) {
                CacheAccess::Hit(slot) => slot as i32,
                CacheAccess::Miss { admit: false } => -1,
                CacheAccess::Miss { admit: true } => -2,
            };
            sc.moe_expert_status[ui] = status;
        }
        let dummy = MatWeight::new(TensorType::F32, &[], 0, 0).map_err(CoreError::Kernel)?;
        let mut fused_experts = [MoeFfnExpert {
            gate: dummy,
            up: dummy,
            down: dummy,
        }; FUSED_MAX_EXPERTS];
        {
            let ex = &moe.experts;
            for ui in 0..unique {
                let e = sc.moe_unique_experts[ui] as usize;
                let status = sc.moe_expert_status[ui];
                let (gate_bytes, up_bytes, down_bytes) = if status >= 0 {
                    let slot = status as usize;
                    let g = ex.gate_expert_bytes;
                    let u = ex.up_expert_bytes;
                    let d = ex.down_expert_bytes;
                    (
                        cache.slot_slice(slot, 0, g),
                        cache.slot_slice(slot, g, u),
                        cache.slot_slice(slot, g + u, d),
                    )
                } else {
                    (
                        ex.gate_expert_slice(e),
                        ex.up_expert_slice(e),
                        ex.down_expert_slice(e),
                    )
                };
                let gate_mw =
                    MatWeight::new(ex.gate.ty, gate_bytes, width, ne).map_err(CoreError::Kernel)?;
                let up_mw =
                    MatWeight::new(ex.up.ty, up_bytes, width, ne).map_err(CoreError::Kernel)?;
                let down_mw =
                    MatWeight::new(ex.down.ty, down_bytes, ne, width).map_err(CoreError::Kernel)?;
                fused_experts[ui] = MoeFfnExpert {
                    gate: gate_mw,
                    up: up_mw,
                    down: down_mw,
                };
            }
        }
        let ok = {
            let mut fused_scratch = MoeDecodeScratch {
                hidden: &mut sc.moe_fused_hidden,
                down: &mut sc.moe_down,
                worker_up: &mut sc.moe_worker_up,
                q8_k_in: &mut sc.moe_q8k_in,
                q8_0_in: &mut sc.moe_q8_0_in,
                q8_k_hidden: &mut sc.moe_fused_hidden_q8k,
                q8_0_hidden: &mut sc.moe_fused_hidden_q8_0,
            };
            backend.moe_decode(&fused_experts[..unique], &sc.xb[..ne], &mut fused_scratch)?
        };
        if !ok {
            return Err(CoreError::Kernel(
                "fused MoE decode unexpectedly declined eligible experts".into(),
            ));
        }
        sc.moe_fused_steps += 1;
        let ex = &moe.experts;
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            if sc.moe_expert_status[ui] == -2 {
                cache.insert(
                    layer,
                    e as u32,
                    ex.gate_expert_slice(e),
                    ex.up_expert_slice(e),
                    ex.down_expert_slice(e),
                );
            }
            let mut w = 0.0f32;
            for j in 0..k {
                if sc.moe_selected[j] as usize == e {
                    w = sc.moe_weights[j];
                    break;
                }
            }
            let cell = ui * ne;
            let (_, src_after) = sc.moe_down.split_at(cell);
            backend.axpy(&mut sc.proj[..ne], &src_after[..ne], w);
        }
        fused_done = true;
    }

    // 5b. Fused batched prefill/verification decode: same pair-grouped expert
    //     rows, one shared per-token activation quantization and two dynamic
    //     row-chunk dispatches over all unique experts. Only used when cache
    //     state cannot change during the chunk (streaming cache or all-hit
    //     warm cache) so cache admission/eviction semantics stay identical.
    const FUSED_BATCH_MAX_EXPERTS: usize = 64;
    let mut fused_batch_done = false;
    if !fused_done
        && n > 1
        && unique > 0
        && unique <= FUSED_BATCH_MAX_EXPERTS
        && backend.moe_decode_supported(
            moe.experts.gate.ty,
            moe.experts.up.ty,
            moe.experts.down.ty,
            ne,
            width,
        )
        && (cache.stats().capacity == 0
            || (0..unique).all(|ui| {
                cache.contains(layer, sc.moe_unique_experts[ui])
            }))
    {
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            let status = match cache.access(layer, e as u32) {
                CacheAccess::Hit(slot) => slot as i32,
                CacheAccess::Miss { admit: false } => -1,
                CacheAccess::Miss { admit: true } => -2,
            };
            sc.moe_expert_status[ui] = status;
        }
        let dummy = MatWeight::new(TensorType::F32, &[], 0, 0).map_err(CoreError::Kernel)?;
        let mut fused_experts = [MoeFfnExpert {
            gate: dummy,
            up: dummy,
            down: dummy,
        }; FUSED_BATCH_MAX_EXPERTS];
        {
            let ex = &moe.experts;
            for ui in 0..unique {
                let e = sc.moe_unique_experts[ui] as usize;
                let status = sc.moe_expert_status[ui];
                let (gate_bytes, up_bytes, down_bytes) = if status >= 0 {
                    let slot = status as usize;
                    let g = ex.gate_expert_bytes;
                    let u = ex.up_expert_bytes;
                    let d = ex.down_expert_bytes;
                    (
                        cache.slot_slice(slot, 0, g),
                        cache.slot_slice(slot, g, u),
                        cache.slot_slice(slot, g + u, d),
                    )
                } else {
                    (
                        ex.gate_expert_slice(e),
                        ex.up_expert_slice(e),
                        ex.down_expert_slice(e),
                    )
                };
                let gate_mw =
                    MatWeight::new(ex.gate.ty, gate_bytes, width, ne).map_err(CoreError::Kernel)?;
                let up_mw =
                    MatWeight::new(ex.up.ty, up_bytes, width, ne).map_err(CoreError::Kernel)?;
                let down_mw =
                    MatWeight::new(ex.down.ty, down_bytes, ne, width).map_err(CoreError::Kernel)?;
                fused_experts[ui] = MoeFfnExpert {
                    gate: gate_mw,
                    up: up_mw,
                    down: down_mw,
                };
            }
        }
        let ok = {
            let mut batch_scratch = MoeBatchScratch {
                hidden: &mut sc.moe_batch_hidden,
                up: &mut sc.moe_batch_up,
                down: &mut sc.moe_batch_down,
                pair_tokens: &mut sc.moe_pair_tokens,
                pair_weights: &mut sc.moe_pair_weights,
                pair_offsets: &mut sc.moe_pair_offsets,
                x_q8_k: &mut sc.moe_batch_x_q8k,
                x_q8_0: &mut sc.moe_batch_x_q8_0,
                gathered_q8_k: &mut sc.moe_batch_gather_q8k,
                gathered_q8_0: &mut sc.moe_batch_gather_q8_0,
                hidden_q8_k: &mut sc.moe_batch_hidden_q8k,
                hidden_q8_0: &mut sc.moe_batch_hidden_q8_0,
            };
            backend.moe_decode_batch(
                &fused_experts[..unique],
                &sc.xb[..n * ne],
                n,
                &sc.moe_selected[..n * k],
                &sc.moe_weights[..n * k],
                &sc.moe_unique_experts[..unique],
                &mut batch_scratch,
            )?
        };
        if !ok {
            return Err(CoreError::Kernel(
                "fused batched MoE decode unexpectedly declined eligible experts".into(),
            ));
        }
        sc.moe_fused_steps += 1;
        let ex = &moe.experts;
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            if sc.moe_expert_status[ui] == -2 {
                cache.insert(
                    layer,
                    e as u32,
                    ex.gate_expert_slice(e),
                    ex.up_expert_slice(e),
                    ex.down_expert_slice(e),
                );
            }
        }
        let total_pairs = sc.moe_pair_offsets[unique] as usize;
        for s_idx in 0..total_pairs {
            let t = sc.moe_pair_tokens[s_idx] as usize;
            let w = sc.moe_pair_weights[s_idx];
            let cell = t * ne;
            let (_, out) = sc.proj.split_at_mut(cell);
            let (_, src_after) = sc.moe_batch_down.split_at(s_idx * ne);
            backend.axpy(&mut out[..ne], &src_after[..ne], w);
        }
        fused_batch_done = true;
    }

    let parallel_decode = n == 1 && unique > 1 && backend.threads() > 1;
    if fused_done {
        // Routed experts already accumulated into sc.proj.
    } else if fused_batch_done {
        // Batched routed experts already accumulated into sc.proj.
    } else if parallel_decode {
        let max_workers = backend.threads().min(MOE_WORKERS).max(1);
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            let status = match cache.access(layer, e as u32) {
                CacheAccess::Hit(slot) => slot as i32,
                CacheAccess::Miss { admit: false } => -1,
                CacheAccess::Miss { admit: true } => -2,
            };
            sc.moe_expert_status[ui] = status;
        }
        let xb_ptr = sc.xb.as_ptr() as usize;
        let hidden_ptr = sc.moe_worker_hidden.as_mut_ptr() as usize;
        let up_ptr = sc.moe_worker_up.as_mut_ptr() as usize;
        let down_ptr = sc.moe_down.as_mut_ptr() as usize;
        let quant_ptr = sc.moe_worker_quant.as_mut_ptr() as usize;
        let unique_ptr = sc.moe_unique_experts.as_ptr() as usize;
        let status_ptr = sc.moe_expert_status.as_ptr() as usize;
        let failed = std::sync::atomic::AtomicBool::new(false);
        {
            let cache_ref: &MoeHotCache = cache;
            let failed_ref = &failed;
            let backend_ref = backend;
            backend.parallel_for(unique, max_workers, &|wid, ui| {
                // SAFETY: each task writes its own `ui` down slot and its
                // worker id maps to a private hidden/up/quant scratch lane.
                // Cache slots and mmap expert slices are immutable here;
                // admitted misses are inserted after the barrier completes.
                unsafe {
                    let e = *(unique_ptr as *const u32).add(ui) as usize;
                    let status = *(status_ptr as *const i32).add(ui);
                    let ex = &moe.experts;
                    let gate_src = ex.gate_expert_slice(e);
                    let up_src = ex.up_expert_slice(e);
                    let down_src = ex.down_expert_slice(e);
                    let (gate_bytes, up_bytes, down_bytes) = if status >= 0 {
                        let slot = status as usize;
                        let g = ex.gate_expert_bytes;
                        let u = ex.up_expert_bytes;
                        let d = ex.down_expert_bytes;
                        (
                            cache_ref.slot_slice(slot, 0, g),
                            cache_ref.slot_slice(slot, g, u),
                            cache_ref.slot_slice(slot, g + u, d),
                        )
                    } else {
                        (gate_src, up_src, down_src)
                    };
                    let gate_mw = match MatWeight::new(ex.gate.ty, gate_bytes, width, ne) {
                        Ok(m) => m,
                        Err(_) => {
                            failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    };
                    let up_mw = match MatWeight::new(ex.up.ty, up_bytes, width, ne) {
                        Ok(m) => m,
                        Err(_) => {
                            failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    };
                    let down_mw = match MatWeight::new(ex.down.ty, down_bytes, ne, width) {
                        Ok(m) => m,
                        Err(_) => {
                            failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    };
                    let lane = wid.min(MOE_WORKERS - 1);
                    let hidden = core::slice::from_raw_parts_mut(
                        (hidden_ptr as *mut f32).add(lane * width),
                        width,
                    );
                    let upbuf = core::slice::from_raw_parts_mut(
                        (up_ptr as *mut f32).add(lane * width),
                        width,
                    );
                    let down = core::slice::from_raw_parts_mut(
                        (down_ptr as *mut f32).add(ui * ne),
                        ne,
                    );
                    let quant = &mut *(quant_ptr as *mut QuantScratch).add(lane);
                    let x = core::slice::from_raw_parts(xb_ptr as *const f32, ne);
                    let mut ys: [&mut [f32]; 2] = [hidden, upbuf];
                    if backend_ref
                        .matmul_quant_serial(&[gate_mw, up_mw], x, 1, &mut ys, quant)
                        .is_err()
                    {
                        failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    backend_ref.swiglu(hidden, upbuf);
                    let mut yd: [&mut [f32]; 1] = [down];
                    if backend_ref
                        .matmul_quant_serial(&[down_mw], hidden, 1, &mut yd, quant)
                        .is_err()
                    {
                        failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(CoreError::Kernel("parallel MoE expert dispatch failed".into()));
        }
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            let status = sc.moe_expert_status[ui];
            let ex = &moe.experts;
            if status == -2 {
                cache.insert(
                    layer,
                    e as u32,
                    ex.gate_expert_slice(e),
                    ex.up_expert_slice(e),
                    ex.down_expert_slice(e),
                );
            }
            let mut w = 0.0f32;
            for j in 0..k {
                if sc.moe_selected[j] as usize == e {
                    w = sc.moe_weights[j];
                    break;
                }
            }
            let cell = ui * ne;
            let (_, src_after) = sc.moe_down.split_at(cell);
            backend.axpy(&mut sc.proj[..ne], &src_after[..ne], w);
        }
    } else {
        for ui in 0..unique {
            let e = sc.moe_unique_experts[ui] as usize;
            let mut batch_t = 0usize;
            for idx in 0..max_pairs {
                if sc.moe_selected[idx] as usize == e && sc.moe_weights[idx] != 0.0 {
                    let t = idx / k;
                    sc.moe_gather_tokens[batch_t] = t as u32;
                    sc.moe_gather_weights[batch_t] = sc.moe_weights[idx];
                    batch_t += 1;
                }
            }
            if batch_t == 0 {
                continue;
            }
            for i in 0..batch_t {
                let t = sc.moe_gather_tokens[i] as usize;
                sc.moe_xbatch[i * ne..(i + 1) * ne]
                    .copy_from_slice(&sc.xb[t * ne..(t + 1) * ne]);
            }
            let ex = &moe.experts;
            let gate_src = ex.gate_expert_slice(e);
            let up_src = ex.up_expert_slice(e);
            let down_src = ex.down_expert_slice(e);
            let access = cache.access(layer, e as u32);
            {
                let (gate_bytes, up_bytes, down_bytes) = match access {
                    CacheAccess::Hit(s) => {
                        let g = ex.gate_expert_bytes;
                        let u = ex.up_expert_bytes;
                        let d = ex.down_expert_bytes;
                        (
                            cache.slot_slice(s, 0, g),
                            cache.slot_slice(s, g, u),
                            cache.slot_slice(s, g + u, d),
                        )
                    }
                    CacheAccess::Miss { .. } => (gate_src, up_src, down_src),
                };
                let gate_mw = MatWeight::new(ex.gate.ty, gate_bytes, width, ne)
                    .map_err(CoreError::Kernel)?;
                let up_mw =
                    MatWeight::new(ex.up.ty, up_bytes, width, ne).map_err(CoreError::Kernel)?;
                let down_mw =
                    MatWeight::new(ex.down.ty, down_bytes, ne, width).map_err(CoreError::Kernel)?;

                {
                    let mut ys: [&mut [f32]; 2] = [
                        &mut sc.moe_hidden[..batch_t * width],
                        &mut sc.moe_up[..batch_t * width],
                    ];
                    backend.matmul_quant(
                        &[gate_mw, up_mw],
                        &sc.moe_xbatch[..batch_t * ne],
                        batch_t,
                        &mut ys,
                        &mut sc.quant,
                        exact_batch,
                    )?;
                }
                for i in 0..batch_t {
                    let off = i * width;
                    backend.swiglu(
                        &mut sc.moe_hidden[off..off + width],
                        &sc.moe_up[off..off + width],
                    );
                }
                {
                    let mut ys: [&mut [f32]; 1] = [&mut sc.moe_down[..batch_t * ne]];
                    backend.matmul_quant(
                        &[down_mw],
                        &sc.moe_hidden[..batch_t * width],
                        batch_t,
                        &mut ys,
                        &mut sc.quant,
                        exact_batch,
                    )?;
                }
            }
            if let CacheAccess::Miss { admit: true } = access {
                cache.insert(layer, e as u32, gate_src, up_src, down_src);
            }
            for i in 0..batch_t {
                let t = sc.moe_gather_tokens[i] as usize;
                let w = sc.moe_gather_weights[i];
                let cell = t * ne;
                let (_, out) = sc.proj.split_at_mut(cell);
                let (src_before, src_after) = sc.moe_down.split_at(i * ne);
                let _ = src_before;
                backend.axpy(&mut out[..ne], &src_after[..ne], w);
            }
        }
    }

    // 6. Optional dense shared expert (Qwen2-MoE): sigmoid-gated SwiGLU
    //    branch added to the routed output.
    if let (Some(g_inp), Some(sgate), Some(sup), Some(sdown)) = (
        moe.shared_gate_inp,
        moe.shared_gate,
        moe.shared_up,
        moe.shared_down,
    ) {
        let sw = cfg.n_ff_shexp;
        debug_assert!(n * sw <= sc.moe_hidden.len());
        {
            let xs: &[f32] = &sc.xb[..n * ne];
            let mut ys: [&mut [f32]; 2] = [
                &mut sc.moe_hidden[..n * sw],
                &mut sc.moe_up[..n * sw],
            ];
            backend.matmul_quant(&[sgate, sup], xs, n, &mut ys, &mut sc.quant, exact_batch)?;
        }
        for t in 0..n {
            let off = t * sw;
            backend.swiglu(
                &mut sc.moe_hidden[off..off + sw],
                &sc.moe_up[off..off + sw],
            );
        }
        {
            let mut ys: [&mut [f32]; 1] = [&mut sc.moe_down[..n * ne]];
            backend.matmul_quant(
                &[sdown],
                &sc.moe_hidden[..n * sw],
                n,
                &mut ys,
                &mut sc.quant,
                exact_batch,
            )?;
        }
        for t in 0..n {
            let cell = t * ne;
            let gate_logit = backend.dot(&sc.xb[cell..cell + ne], g_inp);
            let alpha = moe::sigmoid(gate_logit);
            backend.axpy(
                &mut sc.proj[cell..cell + ne],
                &sc.moe_down[cell..cell + ne],
                alpha,
            );
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Qwen4 hybrid runtime state container + unsupported-path guards (Q11)
// ---------------------------------------------------------------------------

/// Reject execution modes that Qwen4 does not support yet. Qwen4 kernels are
/// CPU-only FP32 block implementations, and recurrent/convolution/PLE state
/// rollback (needed by speculative verification) is not implemented. Default
/// `GpuLayersMode::Auto` with no active GPU backend is equivalent to zero
/// pinned layers and is allowed; requesting pinned GPU layers or an active GPU
/// backend is rejected instead of silently falling back.
#[cfg(feature = "qwen4")]
pub fn validate_qwen4_execution_path(
    gpu_backend_active: bool,
    gpu_layers: crate::budget::GpuLayersMode,
    speculative: bool,
) -> Result<(), CoreError> {
    if gpu_backend_active {
        return Err(CoreError::Unsupported(
            "qwen4: GPU execution is not implemented; use the CPU-only path with --gpu-layers off"
                .into(),
        ));
    }
    if let crate::budget::GpuLayersMode::Fixed(n) = gpu_layers {
        if n > 0 {
            return Err(CoreError::Unsupported(
                "qwen4: GPU layer pinning is not implemented; use --gpu-layers off".into(),
            ));
        }
    }
    if speculative {
        return Err(CoreError::Unsupported(
            "qwen4: hybrid recurrent/convolution/PLE state rollback is not implemented; speculative decoding is disabled for qwen4"
                .into(),
        ));
    }
    Ok(())
}

/// Owned per-session Qwen4 hybrid state plus reusable workspaces. This is the
/// state/workspace bundle the future I01 model execution path will use; no
/// weights or logits are loaded here, so generation remains disabled.
#[cfg(feature = "qwen4")]
pub struct Qwen4RuntimeState {
    pub sequence: crate::kv_cache::Qwen4HybridState,
    pub scratch: crate::scratch::Qwen4Scratch,
}

#[cfg(feature = "qwen4")]
impl Qwen4RuntimeState {
    pub fn new(
        config: &crate::config::Qwen4Config,
        max_seq: usize,
        prefill_batch: usize,
    ) -> Result<Self, CoreError> {
        let sequence = crate::kv_cache::Qwen4HybridState::new(config, max_seq)?;
        let scratch = crate::scratch::Qwen4Scratch::new(config, max_seq, prefill_batch)?;
        Ok(Self { sequence, scratch })
    }

    /// Exact heap bytes allocated by [`Qwen4RuntimeState::new`].
    pub fn allocation_bytes(
        config: &crate::config::Qwen4Config,
        max_seq: usize,
        prefill_batch: usize,
    ) -> Result<usize, CoreError> {
        let state = crate::kv_cache::Qwen4HybridState::allocation_bytes(config, max_seq)?;
        let scratch = crate::scratch::Qwen4Scratch::allocation_bytes(config, max_seq, prefill_batch)?;
        state
            .checked_add(scratch)
            .ok_or_else(|| CoreError::Config("qwen4: runtime state size overflow".into()))
    }

    pub fn max_seq(&self) -> usize {
        self.sequence.max_seq()
    }

    pub fn max_batch(&self) -> usize {
        self.scratch.max_batch
    }

    pub fn position(&self) -> usize {
        self.sequence.position()
    }

    pub fn heap_bytes(&self) -> usize {
        self.sequence.heap_bytes() + self.scratch.scratch_bytes()
    }

    /// Validate that all layers have workspace capacity for `tokens` and the
    /// sequence has room, returning the starting token position.
    pub fn begin_chunk(&mut self, tokens: usize) -> Result<usize, CoreError> {
        if tokens > self.scratch.max_batch {
            return Err(CoreError::Format(format!(
                "qwen4 chunk of {tokens} tokens exceeds prefill batch {}",
                self.scratch.max_batch
            )));
        }
        self.sequence.begin_chunk(tokens)
    }

    /// Finish a processed chunk after every layer kernel has advanced.
    pub fn finish_chunk(&mut self, tokens: usize) -> Result<(), CoreError> {
        if tokens > self.scratch.max_batch {
            return Err(CoreError::Format(format!(
                "qwen4 chunk of {tokens} tokens exceeds prefill batch {}",
                self.scratch.max_batch
            )));
        }
        self.sequence.finish_chunk(tokens)
    }

    /// Reset all per-layer and PLE state and prompt position in place.
    pub fn reset(&mut self) {
        self.sequence.reset();
    }

    /// Exact rollback is deliberately rejected until recurrent/convolution/PLE
    /// checkpointing is implemented.
    pub fn truncate(&mut self, _new_len: usize) -> Result<(), CoreError> {
        self.sequence.truncate(_new_len)
    }

    /// Alias matching speculative-decoding call sites.
    pub fn rollback_to(&mut self, _new_len: usize) -> Result<(), CoreError> {
        self.sequence.truncate(_new_len)
    }
}

#[cfg(test)]
mod tests {
    use super::fill_rope_tables;

    #[test]
    fn rope_tables_apply_magnitude_scale() {
        let inv = [0.5f32, 0.25];
        let mut cos = [0.0f32; 2];
        let mut sin = [0.0f32; 2];
        fill_rope_tables(&inv, &mut cos, &mut sin, 2, 1.25);
        for (j, &f) in inv.iter().enumerate() {
            let angle = 2.0f32 * f;
            let (s, c) = angle.sin_cos();
            assert!((cos[j] - c * 1.25).abs() < 1e-6);
            assert!((sin[j] - s * 1.25).abs() < 1e-6);
        }
    }
}
