use crate::budget::select_cold_layers;
use crate::config::ModelConfig;
use crate::error::{CoreError, GgufError};
use crate::gguf::{AlignmentPolicy, GgufFile, TensorView};
#[cfg(feature = "moe-page-policy")]
use crate::moe_page_policy::MoeExpertPagePlan;
use crate::packfile::{eligible_jobs, try_map_pack_file, MappedPackFile};
use rustllm_kernels::packed::{pack_tensor, PackedTensorData};
use rustllm_kernels::{MatWeight, TensorType};
use std::collections::HashMap;
use std::path::Path;

/// All routed experts of one MoE layer, stored as three stacked 3D tensors.
///
/// GGUF layout per expert is contiguous along the second dimension:
/// * gate/up: `[n_embd, n_ff_exp, n_expert]` -> each expert has `n_ff_exp`
///   rows of `n_embd` columns;
/// * down: `[n_ff_exp, n_embd, n_expert]` -> each expert has `n_embd` rows of
///   `n_ff_exp` columns.
#[derive(Clone, Copy)]
pub struct StackedExperts<'m> {
    pub gate: MatWeight<'m>,
    pub up: MatWeight<'m>,
    pub down: MatWeight<'m>,
    pub n_expert: usize,
    pub n_ff_exp: usize,
    pub n_embd: usize,
    /// Absolute file offsets of the stacked tensor starts (for mmap prefetch).
    pub gate_file_offset: usize,
    pub up_file_offset: usize,
    pub down_file_offset: usize,
    /// Byte size of one expert's gate/up/down matrix.
    pub gate_expert_bytes: usize,
    pub up_expert_bytes: usize,
    pub down_expert_bytes: usize,
}

impl<'m> StackedExperts<'m> {
    #[inline]
    pub fn gate_expert_slice(&self, expert: usize) -> &'m [u8] {
        let start = expert * self.gate_expert_bytes;
        let data: &'m [u8] = self.gate.data;
        &data[start..start + self.gate_expert_bytes]
    }

    #[inline]
    pub fn up_expert_slice(&self, expert: usize) -> &'m [u8] {
        let start = expert * self.up_expert_bytes;
        let data: &'m [u8] = self.up.data;
        &data[start..start + self.up_expert_bytes]
    }

    #[inline]
    pub fn down_expert_slice(&self, expert: usize) -> &'m [u8] {
        let start = expert * self.down_expert_bytes;
        let data: &'m [u8] = self.down.data;
        &data[start..start + self.down_expert_bytes]
    }

    #[inline]
    pub fn expert_total_bytes(&self) -> usize {
        self.gate_expert_bytes
            .saturating_add(self.up_expert_bytes)
            .saturating_add(self.down_expert_bytes)
    }
}

/// Borrowed weight handles for one MoE layer (router + routed experts +
/// optional shared expert), all pointing into the mmap.
#[derive(Clone, Copy)]
pub struct MoeWeights<'m> {
    /// Router matrix `ffn_gate_inp.weight` (`n_expert` rows x `n_embd` cols).
    pub router: MatWeight<'m>,
    pub experts: StackedExperts<'m>,
    /// Shared-expert scalar gate input (`ffn_gate_inp_shexp.weight`, F32).
    pub shared_gate_inp: Option<&'m [f32]>,
    pub shared_gate: Option<MatWeight<'m>>,
    pub shared_up: Option<MatWeight<'m>>,
    pub shared_down: Option<MatWeight<'m>>,
}

impl<'m> MoeWeights<'m> {
    #[inline]
    pub fn has_shared(&self) -> bool {
        self.shared_gate.is_some()
    }
}

impl<'m> LayerWeights<'m> {
    #[inline]
    pub fn ffn_is_moe(&self) -> bool {
        matches!(self.ffn, FfnWeights::Moe(_))
    }
}

/// Feed-forward weights of a layer: either a dense SwiGLU MLP or an MoE block.
#[derive(Clone, Copy)]
pub enum FfnWeights<'m> {
    Dense {
        gate: MatWeight<'m>,
        up: MatWeight<'m>,
        down: MatWeight<'m>,
    },
    Moe(MoeWeights<'m>),
}

/// Borrowed references to all weights of one transformer block.
#[derive(Clone, Copy)]
pub struct LayerWeights<'m> {
    pub attn_norm: &'m [f32],
    pub ffn_norm: &'m [f32],
    pub attn_q: MatWeight<'m>,
    pub attn_k: MatWeight<'m>,
    pub attn_v: MatWeight<'m>,
    pub attn_output: MatWeight<'m>,
    /// Optional per-head RMSNorm weights applied to Q/K before RoPE
    /// (Qwen3 / Qwen3-MoE: `attn_q_norm.weight`, `attn_k_norm.weight`).
    pub q_norm: Option<&'m [f32]>,
    pub k_norm: Option<&'m [f32]>,
    /// Dense SwiGLU projections or an MoE router/expert block.
    pub ffn: FfnWeights<'m>,
}

/// Borrowed, validated weight handles for the whole model. Building this
/// structure performs no weight copies; `MatWeight` only points into the mmap.
pub struct ModelWeights<'m> {
    pub token_embd: TensorView<'m>,
    pub token_embd_mat: MatWeight<'m>,
    pub output_norm: &'m [f32],
    pub output: MatWeight<'m>,
    pub output_is_tied: bool,
    pub layers: Vec<LayerWeights<'m>>,
}

/// Weight-repacking policy at model load time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RepackMode {
    /// Prefer a valid offline sidecar. Otherwise repack eligible tensors in
    /// memory where the target kernels consume the packed layout; sidecar
    /// files remain portable across targets.
    #[default]
    Auto,
    /// Keep every tensor as a zero-copy GGUF view (no extra memory).
    Off,
    /// Constrained-RAM CPU streaming on Linux/Android: no sidecar/repacking;
    /// completed layer weight ranges are dropped from mapping residency with
    /// page-aligned `MADV_DONTNEED` (page cache is not evicted, and this is not
    /// a hard RAM cap). Output head/embedding/norm pages and metadata stay
    /// resident. Rejected on unsupported platforms/backends.
    Stream,
}

/// The AMX prefill path only runs for batches of 2..=32 tokens. The model
/// output head (or a tied embedding used as the head) is evaluated with a
/// single token during normal prefill/decode, so expanded AMX tiles for it
/// are unused in default inference; verification falls back to the regular
/// slow path for that one matrix.
#[inline]
fn amx_weight_unused(name: &str) -> bool {
    matches!(name, "token_embd.weight" | "output.weight")
}

/// With a separate `output.weight`, `token_embd` is only used as raw rows for
/// embedding lookup, so its in-memory packed copy is dead weight.
#[inline]
fn in_memory_pack_skipped(name: &str, untied_output: bool) -> bool {
    untied_output && name == "token_embd.weight"
}

/// A loaded GGUF model: memory map + validated hyper-parameters.
enum PackedStore {
    None,
    Memory {
        portable: HashMap<String, PackedTensorData>,
        x86: HashMap<String, rustllm_kernels::X86Packed>,
        amx: HashMap<String, rustllm_kernels::AmxPacked>,
    },
    /// Offline `.rustllm-pack` sidecar mapped read-only (no duplicate
    /// resident weight buffers; raw GGUF weight pages are never touched for
    /// packed tensors).
    Mapped(MappedPackFile),
}

#[derive(Clone, Copy)]
struct StreamPageRange {
    offset: usize,
    len: usize,
}

/// Compact CSR of precomputed per-layer page-aligned discard ranges, built
/// from tensor metadata at load with no weight-page access.
pub(crate) struct StreamPlan {
    ranges: Vec<StreamPageRange>,
    layer_starts: Vec<usize>,
    layer_bytes: Vec<u64>,
}

impl StreamPlan {
    fn build(gguf: &GgufFile, n_layers: usize) -> Self {
        let mut counts = vec![0usize; n_layers];
        let mut layer_bytes = vec![0u64; n_layers];
        for view in gguf.tensors() {
            let info = view.info();
            if let Some(layer) = stream_layer_index(view.name(), n_layers) {
                layer_bytes[layer] = layer_bytes[layer].saturating_add(info.byte_len as u64);
                if gguf
                    .full_page_subrange(info.abs_offset, info.byte_len)
                    .is_some()
                {
                    counts[layer] += 1;
                }
            }
        }
        let mut layer_starts = Vec::with_capacity(n_layers + 1);
        let mut total = 0usize;
        layer_starts.push(0);
        for &c in &counts {
            total += c;
            layer_starts.push(total);
        }
        for (i, c) in counts.iter_mut().enumerate() {
            *c = layer_starts[i];
        }
        let mut ranges = vec![StreamPageRange { offset: 0, len: 0 }; total];
        for view in gguf.tensors() {
            let Some(layer) = stream_layer_index(view.name(), n_layers) else {
                continue;
            };
            let info = view.info();
            if let Some((offset, len)) =
                gguf.full_page_subrange(info.abs_offset, info.byte_len)
            {
                let pos = counts[layer];
                ranges[pos] = StreamPageRange { offset, len };
                counts[layer] = pos + 1;
            }
        }
        Self {
            ranges,
            layer_starts,
            layer_bytes,
        }
    }

    #[inline]
    pub(crate) fn layer_bytes(&self) -> &[u64] {
        &self.layer_bytes
    }

    #[inline]
    pub(crate) fn release_layer(&self, gguf: &GgufFile, layer: usize, evict_file_cache: bool) {
        let Some(&start) = self.layer_starts.get(layer) else {
            return;
        };
        let Some(&end) = self.layer_starts.get(layer + 1) else {
            return;
        };
        for r in &self.ranges[start..end] {
            // Drop mapping residency for every completed layer first, then
            // evict file-cache pages only for layers selected as cold.
            gguf.advise_discard_aligned(r.offset, r.len);
            if evict_file_cache {
                gguf.advise_file_cache_dontneed(r.offset, r.len);
            }
        }
    }
}

/// Per-engine bounded cold-layer subset for adaptive Stream file cache.
pub(crate) struct StreamFileCachePlan {
    cold: Vec<bool>,
}

impl StreamFileCachePlan {
    pub(crate) fn new(stream: &StreamPlan, retained_bytes: u64) -> Option<Self> {
        let cold = select_cold_layers(stream.layer_bytes(), retained_bytes);
        if cold.iter().any(|&c| c) {
            Some(Self { cold })
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn evicts_layer(&self, layer: usize) -> bool {
        self.cold.get(layer).copied().unwrap_or(false)
    }
}

fn stream_layer_index(name: &str, n_layers: usize) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let digits = &rest[..dot];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = digits.parse::<usize>().ok()?;
    (idx < n_layers).then_some(idx)
}

pub struct Model {
    gguf: GgufFile,
    config: ModelConfig,
    packed: PackedStore,
    repacked_bytes: usize,
    stream: Option<StreamPlan>,
    #[cfg(feature = "moe-page-policy")]
    moe_pages: Option<MoeExpertPagePlan>,
}

impl Model {
    /// Memory-map a GGUF v3 model and extract its configuration.
    ///
    /// `AlignmentPolicy::Gguf` accepts standard GGUF alignment (32 bytes by
    /// default) while recording whether weights are 64-byte cache-line aligned;
    /// `AlignmentPolicy::Require64` rejects files whose tensor data section or
    /// tensor offsets are not 64-byte aligned.
    pub fn load(path: impl AsRef<Path>, policy: AlignmentPolicy) -> Result<Self, CoreError> {
        Self::load_with_repack(path, policy, RepackMode::Auto)
    }

    /// Memory-map a GGUF model with an explicit weight-repacking policy.
    pub fn load_with_repack(
        path: impl AsRef<Path>,
        policy: AlignmentPolicy,
        repack: RepackMode,
    ) -> Result<Self, CoreError> {
        Self::load_with_repack_skip(path, policy, repack, 0, false)
    }

    /// Like [`Model::load_with_repack`] but skips CPU repacking for the first
    /// `skip_layers` transformer layers (and `token_embd`/`output` when
    /// `skip_output` is true). Used when those weights are uploaded to a GPU
    /// backend so the CPU does not allocate unused packed copies.
    pub fn load_with_repack_skip(
        path: impl AsRef<Path>,
        policy: AlignmentPolicy,
        repack: RepackMode,
        skip_layers: usize,
        skip_output: bool,
    ) -> Result<Self, CoreError> {
        if repack == RepackMode::Stream
            && !cfg!(any(target_os = "linux", target_os = "android"))
        {
            return Err(CoreError::Unsupported(
                "RepackMode::Stream requires Linux/Android MADV_DONTNEED support".into(),
            ));
        }
        let path = path.as_ref();
        let gguf = {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                if repack == RepackMode::Stream {
                    GgufFile::open_stream(path, policy)?
                } else {
                    GgufFile::open(path, policy)?
                }
            }
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            {
                GgufFile::open(path, policy)?
            }
        };
        let config = ModelConfig::from_gguf(&gguf)?;
        let mut packed = PackedStore::None;
        let mut repacked_bytes = 0usize;
        let mut stream = None;
        #[cfg(feature = "moe-page-policy")]
        let mut moe_pages = None;
        match repack {
            RepackMode::Auto => {
                // Prefer a valid offline sidecar next to the model: it is mapped
                // read-only, avoiding resident duplicate packed buffers and load
                // time. Fall back to in-memory repacking when absent/stale.
                let sidecar = crate::packfile::default_pack_path(path);
                let skip_any = skip_layers > 0 || skip_output;
                let mapped_sidecar = if skip_any {
                    Ok(None)
                } else {
                    try_map_pack_file(&sidecar, path, &gguf)
                };
                match mapped_sidecar {
                    Ok(Some(mapped)) => {
                        repacked_bytes = mapped.packed_bytes;
                        packed = PackedStore::Mapped(mapped);
                    }
                    _ => {
                        let jobs = eligible_jobs(&gguf);
                        let untied_output = gguf.tensor("output.weight").is_some();
                        let mut portable: HashMap<String, PackedTensorData> = HashMap::new();
                        let mut x86: HashMap<String, rustllm_kernels::X86Packed> = HashMap::new();
                        let mut amx: HashMap<String, rustllm_kernels::AmxPacked> = HashMap::new();
                        // AMX tiles expand quants to int8, so cap the side allocation
                        // to leave headroom for raw mmap pages and decode weights.
                        let mut amx_est = 0usize;
                        let mut amx_ok = rustllm_kernels::x86_amx_available();
                        for (name, ty, rows, cols) in &jobs {
                            if amx_weight_unused(name) {
                                continue;
                            }
                            if matches!(ty, TensorType::Q4_K | TensorType::Q6_K) {
                                let block = 4416usize;
                                if rows.is_multiple_of(32) && cols.is_multiple_of(256) {
                                    amx_est = amx_est.saturating_add(
                                        (rows / 16) * (cols / 256) * block,
                                    );
                                } else {
                                    amx_ok = false;
                                }
                            }
                        }
                        if amx_est > 4_500_000_000 {
                            amx_ok = false;
                        }
                        for (name, ty, rows, cols) in jobs {
                            // Layers pinned to a GPU backend read raw weights
                            // uploaded to VRAM; skip their CPU packed copies.
                            if stream_layer_index(&name, config.n_layers)
                                .is_some_and(|l| l < skip_layers)
                            {
                                continue;
                            }
                            if skip_output
                                && (name == "output.weight" || name == "token_embd.weight")
                            {
                                continue;
                            }
                            // With an explicit output head, token_embd is only read
                            // as raw rows by the embedding lookup; its packed copy
                            // is never consumed by inference.
                            if in_memory_pack_skipped(&name, untied_output) {
                                continue;
                            }
                            let data = gguf
                                .tensor(&name)
                                .ok_or_else(|| CoreError::Config(format!("missing tensor `{name}`")))?
                                .data();
                            if amx_ok && !amx_weight_unused(&name) {
                                if let Some(packed) =
                                    rustllm_kernels::pack_tensor_amx(ty, data, rows, cols)
                                        .map_err(CoreError::Kernel)?
                                {
                                    amx.insert(name.clone(), packed);
                                }
                            }
                            if let Some(packed) = rustllm_kernels::pack_tensor_x86(ty, data, rows, cols)
                                .map_err(CoreError::Kernel)?
                            {
                                repacked_bytes += packed.len();
                                x86.insert(name, packed);
                                continue;
                            }
                            let packed_data =
                                pack_tensor(ty, data, rows, cols).map_err(CoreError::Kernel)?;
                            repacked_bytes += packed_data.byte_len();
                            portable.insert(name, packed_data);
                        }
                        if !portable.is_empty() || !x86.is_empty() || !amx.is_empty() {
                            packed = PackedStore::Memory { portable, x86, amx };
                        }
                    }
                }
            }
            RepackMode::Off => {}
            RepackMode::Stream => {
                // Precompute page-aligned per-layer discard ranges from tensor
                // metadata. Never probe the sidecar or pack any weights.
                stream = Some(StreamPlan::build(&gguf, config.n_layers));
                #[cfg(feature = "moe-page-policy")]
                if config.n_expert > 0 {
                    moe_pages = Some(MoeExpertPagePlan::build(&gguf, &config)?);
                }
            }
        }
        let model = Self {
            gguf,
            config,
            packed,
            repacked_bytes,
            stream,
            #[cfg(feature = "moe-page-policy")]
            moe_pages,
        };
        // Validate all weight tensors eagerly so configuration errors surface
        // at load time rather than inside the first forward pass.
        let _ = model.weights()?;
        Ok(model)
    }

    /// Total bytes of in-memory repacked weight buffers (0 when disabled or
    /// when the model has no supported tensors).
    pub fn repacked_bytes(&self) -> usize {
        self.repacked_bytes
    }

    #[inline]
    pub(crate) fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    #[inline]
    pub(crate) fn stream_plan(&self) -> Option<&StreamPlan> {
        self.stream.as_ref()
    }

    /// M03 experimental expert-level mapped-page metadata (Stream MoE models).
    #[cfg(feature = "moe-page-policy")]
    pub fn moe_page_plan(&self) -> Option<&MoeExpertPagePlan> {
        self.moe_pages.as_ref()
    }

    #[inline]
    fn packed_bytes<'a>(&'a self, name: &str) -> Option<&'a [u8]> {
        match &self.packed {
            PackedStore::None => None,
            PackedStore::Memory { portable, .. } => portable.get(name).map(|p| p.as_bytes()),
            PackedStore::Mapped(mapped) => mapped.get(name),
        }
    }

    #[inline]
    fn x86_packed_bytes<'a>(&'a self, name: &str) -> Option<&'a [u8]> {
        match &self.packed {
            PackedStore::Memory { x86, .. } => x86.get(name).map(|p| p.as_slice()),
            _ => None,
        }
    }

    #[inline]
    fn amx_packed_bytes<'a>(&'a self, name: &str) -> Option<&'a [u8]> {
        match &self.packed {
            PackedStore::Memory { amx, .. } => amx.get(name).map(|p| p.as_bytes()),
            _ => None,
        }
    }

    /// Whether packed weights came from an mmap'd offline sidecar.
    pub fn using_pack_sidecar(&self) -> bool {
        matches!(self.packed, PackedStore::Mapped(_))
    }

    /// Ask the OS to drop resident sidecar pages before a prefill switches back
    /// to raw GGUF matrix rows (keeps peak RSS bounded in sidecar mode).
    pub(crate) fn release_sidecar_pages(&self) {
        if let PackedStore::Mapped(mapped) = &self.packed {
            mapped.drop_resident_pages();
        }
    }

    /// After prefill finishes, drop resident raw GGUF pages for tensors that
    /// decode reads from the packed sidecar, so the two copies are not
    /// simultaneously resident.
    pub(crate) fn release_raw_packed_pages(&self) {
        if let PackedStore::Mapped(mapped) = &self.packed {
            for name in mapped.names() {
                let _ = self.gguf.advise_tensor_dontneed(name);
            }
        }
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn file_path_metadata(&self) -> Result<&str, GgufError> {
        self.gguf.get_str("general.name")
    }

    /// Resolve and validate all weight tensors as zero-copy views (with
    /// optional packed Q4_K handles attached when repacking is enabled).
    pub fn weights<'a>(&'a self) -> Result<ModelWeights<'a>, CoreError> {
        let gguf = &self.gguf;
        let cfg = &self.config;

        let token_embd = required_tensor(gguf, "token_embd.weight")?;
        let token_embd_mat = make_mat(
            token_embd,
            cfg.n_vocab,
            cfg.n_embd,
            "token_embd.weight",
            self.packed_bytes("token_embd.weight"),
            self.x86_packed_bytes("token_embd.weight"),
            self.amx_packed_bytes("token_embd.weight"),
        )?;
        if !token_embd.ty().supports_dequant() {
            return Err(CoreError::Unsupported(format!(
                "token_embd.weight type {} cannot be dequantized for embedding lookup",
                token_embd.ty().name()
            )));
        }
        let output_norm = norm_weight(gguf, "output_norm.weight", cfg.n_embd)?;
        let (output, output_is_tied) = match gguf.tensor("output.weight") {
            Some(view) => (
                make_mat(
                    view,
                    cfg.n_vocab,
                    cfg.n_embd,
                    "output.weight",
                    self.packed_bytes("output.weight"),
                    self.x86_packed_bytes("output.weight"),
                    self.amx_packed_bytes("output.weight"),
                )?,
                false,
            ),
            None => (token_embd_mat, true),
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            let attn_norm = norm_weight(gguf, &p("attn_norm.weight"), cfg.n_embd)?;
            let ffn_norm = norm_weight(gguf, &p("ffn_norm.weight"), cfg.n_embd)?;
            let attn_q_name = p("attn_q.weight");
            let attn_k_name = p("attn_k.weight");
            let attn_v_name = p("attn_v.weight");
            let attn_o_name = p("attn_output.weight");
            let attn_q = projection(gguf, &attn_q_name, cfg.q_dim, cfg.n_embd, &p("attn_q.bias"), self.packed_bytes(&attn_q_name), self.x86_packed_bytes(&attn_q_name), self.amx_packed_bytes(&attn_q_name))?;
            let attn_k = projection(gguf, &attn_k_name, cfg.kv_dim, cfg.n_embd, &p("attn_k.bias"), self.packed_bytes(&attn_k_name), self.x86_packed_bytes(&attn_k_name), self.amx_packed_bytes(&attn_k_name))?;
            let attn_v = projection(gguf, &attn_v_name, cfg.kv_dim, cfg.n_embd, &p("attn_v.bias"), self.packed_bytes(&attn_v_name), self.x86_packed_bytes(&attn_v_name), self.amx_packed_bytes(&attn_v_name))?;
            let attn_output = projection(gguf, &attn_o_name, cfg.n_embd, cfg.q_dim, &p("attn_output.bias"), self.packed_bytes(&attn_o_name), self.x86_packed_bytes(&attn_o_name), self.amx_packed_bytes(&attn_o_name))?;
            let q_norm = optional_norm_weight(
                gguf,
                &p("attn_q_norm.weight"),
                &[cfg.head_dim, cfg.q_dim],
            )?;
            let k_norm = optional_norm_weight(
                gguf,
                &p("attn_k_norm.weight"),
                &[cfg.head_dim, cfg.kv_dim],
            )?;
            if q_norm.is_some() != k_norm.is_some() {
                return Err(CoreError::Config(format!(
                    "layer {i}: attn_q_norm.weight and attn_k_norm.weight must both be present"
                )));
            }
            let ffn = if cfg.n_expert > 0 {
                FfnWeights::Moe(moe_weights(gguf, cfg, &p, |name| {
                    (
                        self.packed_bytes(name),
                        self.x86_packed_bytes(name),
                        self.amx_packed_bytes(name),
                    )
                })?)
            } else {
                let gate_name = p("ffn_gate.weight");
                let up_name = p("ffn_up.weight");
                let down_name = p("ffn_down.weight");
                FfnWeights::Dense {
                    gate: projection(gguf, &gate_name, cfg.n_ffn, cfg.n_embd, &p("ffn_gate.bias"), self.packed_bytes(&gate_name), self.x86_packed_bytes(&gate_name), self.amx_packed_bytes(&gate_name))?,
                    up: projection(gguf, &up_name, cfg.n_ffn, cfg.n_embd, &p("ffn_up.bias"), self.packed_bytes(&up_name), self.x86_packed_bytes(&up_name), self.amx_packed_bytes(&up_name))?,
                    down: projection(gguf, &down_name, cfg.n_embd, cfg.n_ffn, &p("ffn_down.bias"), self.packed_bytes(&down_name), self.x86_packed_bytes(&down_name), self.amx_packed_bytes(&down_name))?,
                }
            };
            layers.push(LayerWeights {
                attn_norm,
                ffn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                q_norm,
                k_norm,
                ffn,
            });
        }

        Ok(ModelWeights {
            token_embd,
            token_embd_mat,
            output_norm,
            output,
            output_is_tied,
            layers,
        })
    }
}

fn optional_norm_weight<'a>(
    gguf: &'a GgufFile,
    name: &str,
    allowed_dims: &[usize],
) -> Result<Option<&'a [f32]>, CoreError> {
    match gguf.tensor(name) {
        None => Ok(None),
        Some(view) => {
            let dims = view.dims();
            let ok = dims.len() == 1
                && allowed_dims.iter().any(|&d| d as u64 == dims[0]);
            if !ok {
                return Err(CoreError::Config(format!(
                    "tensor `{name}` has dims {:?}, expected one of {allowed_dims:?}",
                    dims
                )));
            }
            if view.ty() != rustllm_kernels::TensorType::F32 {
                return Err(CoreError::Unsupported(format!(
                    "norm tensor `{name}` has type {}, expected F32",
                    view.ty().name()
                )));
            }
            Ok(Some(view.as_f32()?))
        }
    }
}

fn stacked_expert_info<'a>(
    gguf: &'a GgufFile,
    name: &str,
    n_expert: usize,
    rows_per_expert: usize,
    cols: usize,
) -> Result<(MatWeight<'a>, usize, usize), CoreError> {
    let view = required_tensor(gguf, name)?;
    let dims = view.dims();
    if dims.len() != 3
        || dims[0] as usize != cols
        || dims[1] as usize != rows_per_expert
        || dims[2] as usize != n_expert
    {
        return Err(CoreError::Config(format!(
            "tensor `{name}` has dims {:?}, expected [{cols}, {rows_per_expert}, {n_expert}]",
            dims
        )));
    }
    let ty = view.ty();
    if !ty.supports_matvec() {
        return Err(CoreError::Unsupported(format!(
            "tensor `{name}` uses {}, which has no matvec kernel",
            ty.name()
        )));
    }
    let total_rows = n_expert
        .checked_mul(rows_per_expert)
        .ok_or_else(|| CoreError::Config(format!("tensor `{name}` row count overflow")))?;
    let rb = ty
        .row_bytes(cols)
        .ok_or_else(|| CoreError::Config(format!("unsupported shape {cols} cols for {}", ty.name())))?;
    let expert_bytes = rows_per_expert
        .checked_mul(rb)
        .ok_or_else(|| CoreError::Config(format!("tensor `{name}` expert size overflow")))?;
    let mat = MatWeight::new(ty, view.data(), total_rows, cols).map_err(CoreError::Kernel)?;
    Ok((mat, view.file_offset(), expert_bytes))
}

fn moe_weights<'a, P>(
    gguf: &'a GgufFile,
    cfg: &ModelConfig,
    p: &P,
    packed_bytes: impl Fn(&str) -> (Option<&'a [u8]>, Option<&'a [u8]>, Option<&'a [u8]>),
) -> Result<MoeWeights<'a>, CoreError>
where
    P: Fn(&str) -> String,
{
    let router_name = p("ffn_gate_inp.weight");
    let router = make_mat(
        required_tensor(gguf, &router_name)?,
        cfg.n_expert,
        cfg.n_embd,
        &router_name,
        packed_bytes(&router_name).0,
        packed_bytes(&router_name).1,
        packed_bytes(&router_name).2,
    )?;
    let gate_name = p("ffn_gate_exps.weight");
    let up_name = p("ffn_up_exps.weight");
    let down_name = p("ffn_down_exps.weight");
    let (gate, gate_file_offset, gate_expert_bytes) =
        stacked_expert_info(gguf, &gate_name, cfg.n_expert, cfg.n_ff_exp, cfg.n_embd)?;
    let (up, up_file_offset, up_expert_bytes) =
        stacked_expert_info(gguf, &up_name, cfg.n_expert, cfg.n_ff_exp, cfg.n_embd)?;
    let (down, down_file_offset, down_expert_bytes) =
        stacked_expert_info(gguf, &down_name, cfg.n_expert, cfg.n_embd, cfg.n_ff_exp)?;
    let experts = StackedExperts {
        gate,
        up,
        down,
        n_expert: cfg.n_expert,
        n_ff_exp: cfg.n_ff_exp,
        n_embd: cfg.n_embd,
        gate_file_offset,
        up_file_offset,
        down_file_offset,
        gate_expert_bytes,
        up_expert_bytes,
        down_expert_bytes,
    };

    let (shared_gate_inp, shared_gate, shared_up, shared_down) = if cfg.n_expert_shared > 0 {
        let sg_name = p("ffn_gate_inp_shexp.weight");
        let sg_view = required_tensor(gguf, &sg_name)?;
        let dims = sg_view.dims();
        if !(dims == [cfg.n_embd as u64] || dims == [cfg.n_embd as u64, 1]) {
            return Err(CoreError::Config(format!(
                "tensor `{sg_name}` has dims {:?}, expected [{}] or [{}, 1]",
                dims, cfg.n_embd, cfg.n_embd
            )));
        }
        if sg_view.ty() != rustllm_kernels::TensorType::F32 {
            return Err(CoreError::Unsupported(format!(
                "shared-expert router `{sg_name}` has type {}, expected F32",
                sg_view.ty().name()
            )));
        }
        let sg = Some(sg_view.as_f32()?);
        let gate_name = p("ffn_gate_shexp.weight");
        let up_name = p("ffn_up_shexp.weight");
        let down_name = p("ffn_down_shexp.weight");
        let sgate = Some(projection(
            gguf,
            &gate_name,
            cfg.n_ff_shexp,
            cfg.n_embd,
            &p("ffn_gate_shexp.bias"),
            packed_bytes(&gate_name).0,
            packed_bytes(&gate_name).1,
            packed_bytes(&gate_name).2,
        )?);
        let sup = Some(projection(
            gguf,
            &up_name,
            cfg.n_ff_shexp,
            cfg.n_embd,
            &p("ffn_up_shexp.bias"),
            packed_bytes(&up_name).0,
            packed_bytes(&up_name).1,
            packed_bytes(&up_name).2,
        )?);
        let sdown = Some(projection(
            gguf,
            &down_name,
            cfg.n_embd,
            cfg.n_ff_shexp,
            &p("ffn_down_shexp.bias"),
            packed_bytes(&down_name).0,
            packed_bytes(&down_name).1,
            packed_bytes(&down_name).2,
        )?);
        (sg, sgate, sup, sdown)
    } else {
        (None, None, None, None)
    };

    Ok(MoeWeights {
        router,
        experts,
        shared_gate_inp,
        shared_gate,
        shared_up,
        shared_down,
    })
}

fn required_tensor<'a>(gguf: &'a GgufFile, name: &str) -> Result<TensorView<'a>, CoreError> {
    gguf.tensor(name)
        .ok_or_else(|| CoreError::Config(format!("required tensor `{name}` is missing")))
}

fn norm_weight<'a>(gguf: &'a GgufFile, name: &str, n_embd: usize) -> Result<&'a [f32], CoreError> {
    let view = required_tensor(gguf, name)?;
    if view.dims() != [n_embd as u64] {
        return Err(CoreError::Config(format!(
            "tensor `{name}` has dims {:?}, expected [{n_embd}]",
            view.dims()
        )));
    }
    if view.ty() != rustllm_kernels::TensorType::F32 {
        return Err(CoreError::Unsupported(format!(
            "norm tensor `{name}` has type {}, expected F32",
            view.ty().name()
        )));
    }
    Ok(view.as_f32()?)
}

fn make_mat<'a>(
    view: TensorView<'a>,
    rows: usize,
    cols: usize,
    what: &str,
    packed: Option<&'a [u8]>,
    x86_packed: Option<&'a [u8]>,
    amx_packed: Option<&'a [u8]>,
) -> Result<MatWeight<'a>, CoreError> {
    if view.dims().len() != 2 || view.dims()[0] as usize != cols || view.dims()[1] as usize != rows {
        return Err(CoreError::Config(format!(
            "tensor `{what}` has dims {:?}, expected [{cols}, {rows}] (ne0, ne1)",
            view.dims()
        )));
    }
    if !view.ty().supports_matvec() {
        return Err(CoreError::Unsupported(format!(
            "tensor `{what}` uses {}, which has no matvec kernel",
            view.ty().name()
        )));
    }
    MatWeight::new(view.ty(), view.data(), rows, cols)
        .and_then(|m| m.with_packed(packed))
        .and_then(|m| m.with_x86_packed(x86_packed))
        .and_then(|m| m.with_amx_packed(amx_packed))
        .map_err(CoreError::Kernel)
}

fn projection<'a>(
    gguf: &'a GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    bias_name: &str,
    packed: Option<&'a [u8]>,
    x86_packed: Option<&'a [u8]>,
    amx_packed: Option<&'a [u8]>,
) -> Result<MatWeight<'a>, CoreError> {
    let view = required_tensor(gguf, name)?;
    let mat = make_mat(view, rows, cols, name, packed, x86_packed, amx_packed)?;
    let bias = match gguf.tensor(bias_name) {
        Some(bv) => {
            if bv.dims() != [rows as u64] {
                return Err(CoreError::Config(format!(
                    "bias tensor `{bias_name}` has dims {:?}, expected [{rows}]",
                    bv.dims()
                )));
            }
            if bv.ty() != rustllm_kernels::TensorType::F32 {
                return Err(CoreError::Unsupported(format!(
                    "bias tensor `{bias_name}` has type {}, expected F32",
                    bv.ty().name()
                )));
            }
            Some(bv.as_f32()?)
        }
        None => None,
    };
    mat.with_bias(bias).map_err(CoreError::Config)
}

// ---------------------------------------------------------------------------
// Experimental Qwen4 layout validation (Q05, opt-in `qwen4` feature)
// ---------------------------------------------------------------------------
#[cfg(feature = "qwen4")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4LayoutSummary {
    pub tensor_count: usize,
    pub total_bytes: usize,
}

#[cfg(feature = "qwen4")]
mod qwen4_layout {
    use super::*;
    use crate::config::Qwen4Config;
    use crate::split_gguf::SplitGguf;
    use std::collections::HashSet;

    const F32: &[TensorType] = &[TensorType::F32];
    const Q8: &[TensorType] = &[TensorType::Q8_0];
    const Q4K: &[TensorType] = &[TensorType::Q4_K];
    const IQ4NL: &[TensorType] = &[TensorType::IQ4_NL];
    const BF16: &[TensorType] = &[TensorType::BF16];
    const Q8_OR_BF16: &[TensorType] = &[TensorType::Q8_0, TensorType::BF16];

    type ExpectedTensor = (Vec<u64>, &'static [TensorType]);

    fn expected_tensor(
        cfg: &Qwen4Config,
        name: &str,
    ) -> Result<Option<ExpectedTensor>, CoreError> {
        let hidden = cfg.n_embd as u64;
        let hc_dim = cfg.hc_dim as u64;
        let low = cfg.hc_lowrank as u64;
        let hc = cfg.hc_count as u64;
        let global = match name {
            "token_embd.weight" => Some((vec![hidden, cfg.n_vocab as u64], Q8)),
            "output.weight" => Some((vec![hidden, cfg.n_vocab as u64], Q8)),
            "output_hc_norm.weight" => Some((vec![hc_dim], F32)),
            "output_hc_down.weight" => Some((vec![hc_dim, low], BF16)),
            "output_hc_up.weight" => Some((vec![low, hc_dim], BF16)),
            "per_layer_token_embd.weight" => Some((
                vec![cfg.ple_head_dim as u64, cfg.ple_padded_rows],
                IQ4NL,
            )),
            _ => None,
        };
        if let Some(spec) = global {
            return Ok(Some(spec));
        }
        let Some((layer_s, suffix)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
            return Ok(None);
        };
        if layer_s.is_empty() || !layer_s.bytes().all(|b| b.is_ascii_digit()) {
            return Ok(None);
        }
        let layer: usize = layer_s
            .parse()
            .map_err(|_| CoreError::Config(format!("qwen4exp: invalid layer index in `{name}`")))?;
        if layer >= cfg.n_layers {
            return Err(CoreError::Config(format!(
                "qwen4exp: tensor `{name}` layer {layer} out of range (layers {})",
                cfg.n_layers
            )));
        }
        let full = !cfg.recurrent_layers[layer];
        let ple = cfg.ple_layers.contains(&layer);
        let spec = match suffix {
            // Every block has two hyper-connections and one MoE block.
            "hc_attn_norm.weight" | "hc_ffn_norm.weight" => (vec![hc_dim], F32),
            "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
                (vec![hc_dim, low + hc], Q8_OR_BF16)
            }
            "hc_attn_up.weight" | "hc_ffn_up.weight" => (vec![low, hc_dim], Q8_OR_BF16),
            "ffn_gate_inp.weight" => (vec![hidden, cfg.expert_count as u64], F32),
            "ffn_gate_inp_shexp.weight" => (vec![hidden], F32),
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" => (
                vec![hidden, cfg.expert_ff_exp as u64, cfg.expert_count as u64],
                Q4K,
            ),
            "ffn_down_exps.weight" => (
                vec![cfg.expert_ff_exp as u64, hidden, cfg.expert_count as u64],
                Q4K,
            ),
            "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => {
                (vec![hidden, cfg.expert_ff_shexp as u64], Q8)
            }
            "ffn_down_shexp.weight" => (vec![cfg.expert_ff_shexp as u64, hidden], Q8),
            // Linear-attention layers.
            "attn_qkv_gate.weight" if !full => (
                vec![hidden, (2 * cfg.key_dim + 2 * cfg.value_dim) as u64],
                Q8,
            ),
            "ssm_conv1d.weight" if !full => (
                vec![cfg.linear_conv_kernel as u64, cfg.conv_dim as u64],
                F32,
            ),
            "ssm_beta_alpha.weight" if !full => (
                vec![hidden, 2 * cfg.linear_value_heads as u64],
                BF16,
            ),
            "ssm_a" | "ssm_dt.bias" if !full => (vec![cfg.linear_value_heads as u64], F32),
            "ssm_norm.weight" if !full => (vec![cfg.linear_value_head_dim as u64], F32),
            "ssm_out.weight" if !full => (vec![cfg.value_dim as u64, hidden], Q8),
            // Full-attention + QSA indexer layers.
            "attn_q.weight" if full => (vec![hidden, 2 * cfg.q_dim as u64], Q8),
            "attn_k.weight" | "attn_v.weight" if full => (vec![hidden, cfg.kv_dim as u64], Q8),
            "attn_output.weight" if full => (vec![cfg.q_dim as u64, hidden], Q8),
            "attn_q_norm.weight" | "attn_k_norm.weight" if full => (vec![cfg.head_dim as u64], F32),
            "indexer.q_proj.weight" if full => (
                vec![hidden, (cfg.indexer_heads * cfg.indexer_head_dim) as u64],
                BF16,
            ),
            "indexer.k_proj.weight" if full => (
                vec![hidden, (cfg.indexer_kv_heads * cfg.indexer_head_dim) as u64],
                BF16,
            ),
            "indexer.q_norm.weight" | "indexer.k_norm.weight" if full => (
                vec![cfg.indexer_head_dim as u64],
                F32,
            ),
            // PLE layer(s).
            "ple_key.weight" if ple => (vec![cfg.ple_embed_dim as u64, hc_dim], Q8),
            "ple_value.weight" if ple => (vec![cfg.ple_embed_dim as u64, hidden], Q8),
            "ple_conv1d.weight" if ple => (vec![cfg.ple_conv_kernel as u64, hc_dim], BF16),
            "ple_norm_conv.weight" | "ple_norm_key.weight" | "ple_norm_query.weight" if ple => {
                (vec![hc_dim], F32)
            }
            _ => {
                return Err(CoreError::Config(format!(
                    "qwen4exp: tensor `{name}` is not valid for {} layer {layer}",
                    if full { "full-attention" } else { "linear-attention" }
                )))
            }
        };
        Ok(Some(spec))
    }

    fn expected_tensor_count(cfg: &Qwen4Config) -> usize {
        let linear = cfg.recurrent_layers.iter().filter(|&&r| r).count();
        let full = cfg.n_layers - linear;
        5 + 1 + cfg.n_layers * 14 + linear * 7 + full * 10 + cfg.ple_layers.len() * 6
    }

    pub fn validate_shapes<I>(
        cfg: &Qwen4Config,
        tensors: I,
    ) -> Result<Qwen4LayoutSummary, CoreError>
    where
        I: IntoIterator<Item = (String, Vec<u64>, TensorType)>,
    {
        let mut seen: HashSet<String> = HashSet::new();
        let mut count = 0usize;
        let mut total_bytes = 0usize;
        for (name, dims, ty) in tensors {
            if !seen.insert(name.clone()) {
                return Err(CoreError::Config(format!("qwen4exp: duplicate tensor `{name}`")));
            }
            let spec = expected_tensor(cfg, &name)?.ok_or_else(|| {
                CoreError::Config(format!("qwen4exp: unexpected tensor `{name}`"))
            })?;
            let (expected_dims, allowed) = spec;
            if dims != expected_dims {
                return Err(CoreError::Config(format!(
                    "qwen4exp: tensor `{name}` dims {dims:?}, expected {expected_dims:?}"
                )));
            }
            if !allowed.contains(&ty) {
                return Err(CoreError::Unsupported(format!(
                    "qwen4exp: tensor `{name}` has type {}, expected {:?}",
                    ty.name(),
                    allowed.iter().map(|t| t.name()).collect::<Vec<_>>()
                )));
            }
            let cols = *dims.first().ok_or_else(|| CoreError::Config(format!("qwen4exp: tensor `{name}` has no dims")))?;
            let be = ty.block_elems().ok_or_else(|| CoreError::Unsupported(format!("qwen4exp: unsupported type {}", ty.name())))? as u64;
            let bb = ty.block_bytes().ok_or_else(|| CoreError::Unsupported(format!("qwen4exp: unsupported type {}", ty.name())))? as u64;
            if cols == 0 || cols % be != 0 {
                return Err(CoreError::Config(format!("qwen4exp: tensor `{name}` cols {cols} not divisible by block {be}")));
            }
            let rows = dims[1..].iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).ok_or_else(|| CoreError::Config(format!("qwen4exp: tensor `{name}` row overflow")))?;
            let row_bytes = (cols / be).checked_mul(bb).ok_or_else(|| CoreError::Config(format!("qwen4exp: tensor `{name}` row byte overflow")))?;
            let bytes = usize::try_from(row_bytes.checked_mul(rows).ok_or_else(|| CoreError::Config(format!("qwen4exp: tensor `{name}` byte overflow")))?)
                .map_err(|_| CoreError::Config(format!("qwen4exp: tensor `{name}` bytes exceed usize")))?;
            total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| CoreError::Config("qwen4exp: total tensor bytes overflow".into()))?;
            count += 1;
        }
        let expected = expected_tensor_count(cfg);
        if count != expected {
            return Err(CoreError::Config(format!(
                "qwen4exp: expected {expected} tensors in the complete layout, found {count}"
            )));
        }
        Ok(Qwen4LayoutSummary { tensor_count: count, total_bytes })
    }

    pub fn validate_layout(
        cfg: &Qwen4Config,
        split: &SplitGguf,
    ) -> Result<Qwen4LayoutSummary, CoreError> {
        validate_shapes(
            cfg,
            split.tensors().map(|v| (v.name().to_string(), v.dims().to_vec(), v.ty())),
        )
    }
}

#[cfg(feature = "qwen4")]
pub use qwen4_layout::{validate_layout as validate_qwen4_layout, validate_shapes as validate_qwen4_shapes};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_head_and_untied_embedding_allocations_are_skipped() {
        assert!(amx_weight_unused("token_embd.weight"));
        assert!(amx_weight_unused("output.weight"));
        assert!(!amx_weight_unused("blk.0.attn_q.weight"));
        assert!(in_memory_pack_skipped("token_embd.weight", true));
        assert!(!in_memory_pack_skipped("token_embd.weight", false));
        assert!(!in_memory_pack_skipped("output.weight", true));
        assert!(!in_memory_pack_skipped("blk.0.attn_q.weight", true));
    }
}
