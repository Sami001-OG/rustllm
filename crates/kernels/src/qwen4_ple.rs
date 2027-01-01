//! Storage-backed Qwen4 PLE n-gram embedding block (feature `qwen4-ple`).
//!
//! Implements the exact n-gram token history/hashing row mapping and PLE layer
//! math (`Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`) from the pinned
//! Transformers source at commit `312d00aad03056da5ae56c1302b5db594b92e711`.
//! Table rows are obtained through a [`PleRowSource`] abstraction so only the
//! selected rows are fetched/dequantized by the caller; no table-sized buffer
//! or scan is ever allocated or performed here.
//!
//! Pinned semantics implemented:
//! * token history is the previous `ngram_size - 1` tokens (initialized/reset
//!   to EOS); `_shift_right_ignore_eos` resets n-grams at start and after EOS;
//! * for n-gram order `n = 2..=ngram_size`, mixed = XOR of
//!   `shifted[p] * layer_multiplier[p]`; each head row id is
//!   `mixed % head_vocab_size[h] + head_offset[h]`;
//! * embeddings concatenated over heads (head dim = ple_embed_dim / ngram_heads);
//! * `key_norm = grouped_zero_centred_RMSNorm(embeddings @ key_proj, group=hidden)`;
//!   `value = embeddings @ value_proj`; `query_norm = grouped_norm(hyper_input)`;
//!   `gate = sign(g) * sqrt(max(|g|, 1e-6))` with
//!   `g = mean_stream_dim(key_norm * query_norm) / sqrt(hidden)`;
//!   `gated_value = sigmoid(gate) * value` per stream;
//! * `gated_norm = grouped_norm(gated_value)` then depthwise causal convolution
//!   with dilation `ngram_size`, kernel `ple_conv_kernel_size`, SiLU;
//!   output = `gated_value + conv_out`.
//!
//! All arithmetic is FP32; output/state stages use FP32 reference tolerances.
//! This block is not wired into the engine/model loader yet; generation stays
//! disabled until integration.

use crate::qwen4_linear::{Qwen4LinearWeight, Qwen4VectorWeight};
use crate::{ComputeContext, KernelBackend, QuantScratch};

/// Row source abstraction for the PLE n-gram table. A storage-backed
/// implementation resolves the table shard once and reads/dequantizes only
/// the requested row into `dst` (length `head_dim`).
pub trait PleRowSource {
    fn row_count(&self) -> usize;
    fn head_dim(&self) -> usize;
    /// Fetch one row into `dst` (length `head_dim`). Returns false if `row` is
    /// out of range or `dst` has the wrong length.
    fn read_row(&self, row: u64, dst: &mut [f32]) -> bool;
}

/// Scalar PLE geometry. Unlike [`PleConfig`] this has no heap-allocated
/// metadata tables, so state/workspace sizing can use it without allocating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PleShape {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: u32,
    pub rms_eps: f32,
}

impl PleShape {
    pub fn validate(self) {
        assert!(self.hidden_size > 0, "hidden_size must be positive");
        assert!(self.hc_count > 0, "hc_count must be positive");
        assert!(self.ple_embed_dim > 0, "ple_embed_dim must be positive");
        assert!(self.conv_kernel >= 2, "conv_kernel must be >= 2");
        assert!(self.ngram_size >= 2, "ngram_size must be >= 2");
        assert!(self.heads_per_ngram > 0, "heads_per_ngram must be positive");
        assert!(
            self.rms_eps.is_finite() && self.rms_eps >= 0.0,
            "rms_eps must be finite and non-negative"
        );
        let heads = self.ngram_heads();
        assert!(
            self.ple_embed_dim.is_multiple_of(heads),
            "ple_embed_dim must be divisible by ngram_heads"
        );
    }

    pub fn ngram_heads(self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    pub fn context_len(self) -> usize {
        self.ngram_size - 1
    }

    pub fn hc_dim(self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn short_conv_state_len(self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// Qwen4 PLE configuration. Real Qwen4-35B-A3B: hidden 2048, hc 4,
/// ple_embed_dim 2048, conv kernel 4, ngram size 3, heads_per_ngram 8,
/// 4 n-gram heads with dim 128, eos_token_id 248044 (PLE metadata).
#[derive(Clone, Debug, PartialEq)]
pub struct PleConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: u32,
    pub rms_eps: f32,
    pub layer_multipliers: Vec<i64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    pub fn shape(&self) -> PleShape {
        PleShape {
            hidden_size: self.hidden_size,
            hc_count: self.hc_count,
            ple_embed_dim: self.ple_embed_dim,
            conv_kernel: self.conv_kernel,
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            eos_token_id: self.eos_token_id,
            rms_eps: self.rms_eps,
        }
    }

    pub fn validate(&self) {
        self.shape().validate();
        assert_eq!(
            self.layer_multipliers.len(),
            self.ngram_size,
            "layer_multipliers length == ngram_size"
        );
        assert!(
            self.layer_multipliers.iter().all(|&m| m > 0),
            "layer_multipliers must be positive"
        );
        let heads = self.ngram_heads();
        assert_eq!(self.head_offsets.len(), heads, "head_offsets length");
        assert_eq!(self.head_vocab_sizes.len(), heads, "head_vocab_sizes length");
        assert!(self.head_vocab_sizes.iter().all(|&s| s > 0), "head vocab sizes positive");
        let mut expected = 0u64;
        for i in 0..heads {
            assert_eq!(self.head_offsets[i], expected, "head offsets must be contiguous");
            expected = expected
                .checked_add(self.head_vocab_sizes[i])
                .expect("head offset overflow");
        }
    }

    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn short_conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// Persistent PLE sequence state: previous token context and the raw
/// gated-value-normalized short-convolution history. Stores only scalar EOS
/// plus the two state vectors (no cloned config allocation).
pub struct PleState {
    eos_token_id: u32,
    history: Vec<u32>,
    /// `[short_conv_state_len, hc_dim]`, oldest row first.
    short_conv_state: Vec<f32>,
}

impl PleState {
    pub fn new(config: &PleConfig) -> Self {
        config.validate();
        Self::new_shape(config.shape())
    }

    /// Construct state from scalar geometry without cloning metadata tables.
    pub fn new_shape(shape: PleShape) -> Self {
        shape.validate();
        let ctx = shape.context_len();
        let state_len = shape.short_conv_state_len() * shape.hc_dim();
        Self {
            history: vec![shape.eos_token_id; ctx],
            short_conv_state: vec![0.0; state_len],
            eos_token_id: shape.eos_token_id,
        }
    }

    pub fn reset(&mut self) {
        self.history.fill(self.eos_token_id);
        self.short_conv_state.fill(0.0);
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn short_conv_state(&self) -> &[f32] {
        &self.short_conv_state
    }

    pub fn state_bytes(&self) -> usize {
        self.history.len() * core::mem::size_of::<u32>()
            + self.short_conv_state.len() * core::mem::size_of::<f32>()
    }

    /// Exact heap payload bytes allocated by a `PleState::new(config)`.
    pub fn allocation_bytes(config: &PleConfig) -> usize {
        config.validate();
        Self::allocation_bytes_shape(config.shape())
    }

    /// Exact heap payload bytes allocated by `PleState::new_shape(shape)`.
    pub fn allocation_bytes_shape(shape: PleShape) -> usize {
        shape.validate();
        shape.context_len() * core::mem::size_of::<u32>()
            + shape.short_conv_state_len() * shape.hc_dim() * core::mem::size_of::<f32>()
    }
}

/// Preallocated scratch for one PLE block.
pub struct PleWorkspace {
    geometry: PleShape,
    max_tokens: usize,
    shifted: Vec<u32>,
    ngram_ids: Vec<u64>,
    all_ngram_ids: Vec<u64>,
    embeddings_all: Vec<f32>,
    key_all: Vec<f32>,
    key_normed: Vec<f32>,
    value_all: Vec<f32>,
    query_normed: Vec<f32>,
    gate: Vec<f32>,
    gated_value: Vec<f32>,
    gated_normed: Vec<f32>,
    conv_out: Vec<f32>,
    ctx: ComputeContext,
    quant: QuantScratch,
}

impl PleWorkspace {
    pub fn new(config: &PleConfig, max_tokens: usize) -> Self {
        config.validate();
        Self::new_shape(config.shape(), max_tokens)
    }

    /// Construct scratch from scalar geometry without cloning metadata tables.
    pub fn new_shape(shape: PleShape, max_tokens: usize) -> Self {
        shape.validate();
        let t = max_tokens.max(1);
        let hc_dim = shape.hc_dim();
        let h = shape.hidden_size;
        let heads = shape.ngram_heads();
        let ctx = ComputeContext::new(KernelBackend::Auto, 1)
            .expect("single-threaded PLE compute context");
        let quant = QuantScratch::new(shape.ple_embed_dim, t);
        Self {
            shifted: vec![0; shape.ngram_size],
            ngram_ids: vec![0; heads],
            all_ngram_ids: vec![0; t * heads],
            embeddings_all: vec![0.0; t * shape.ple_embed_dim],
            key_all: vec![0.0; t * hc_dim],
            key_normed: vec![0.0; hc_dim],
            value_all: vec![0.0; t * h],
            query_normed: vec![0.0; hc_dim],
            gate: vec![0.0; shape.hc_count],
            gated_value: vec![0.0; hc_dim],
            gated_normed: vec![0.0; hc_dim],
            conv_out: vec![0.0; hc_dim],
            max_tokens,
            geometry: shape,
            ctx,
            quant,
        }
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn shape(&self) -> PleShape {
        self.geometry
    }

    /// Exact heap payload bytes allocated by `PleWorkspace::new(config, max_tokens)`.
    pub fn allocation_bytes(config: &PleConfig, max_tokens: usize) -> usize {
        config.validate();
        Self::allocation_bytes_shape(config.shape(), max_tokens)
    }

    /// Exact heap payload bytes allocated by `PleWorkspace::new_shape(shape, max_tokens)`.
    pub fn allocation_bytes_shape(shape: PleShape, max_tokens: usize) -> usize {
        shape.validate();
        let t = max_tokens.max(1);
        let hc_dim = shape.hc_dim();
        let heads = shape.ngram_heads();
        shape.ngram_size * core::mem::size_of::<u32>()
            + (heads + t * heads) * core::mem::size_of::<u64>()
            + (t * shape.ple_embed_dim
                + t * hc_dim
                + hc_dim
                + t * shape.hidden_size
                + hc_dim
                + shape.hc_count
                + hc_dim
                + hc_dim
                + hc_dim)
                * core::mem::size_of::<f32>()
            + QuantScratch::bytes_for(shape.ple_embed_dim, t)
    }

    pub fn scratch_bytes(&self) -> usize {
        self.shifted.len() * core::mem::size_of::<u32>()
            + (self.ngram_ids.len() + self.all_ngram_ids.len()) * core::mem::size_of::<u64>()
            + (self.embeddings_all.len()
                + self.key_all.len()
                + self.key_normed.len()
                + self.value_all.len()
                + self.query_normed.len()
                + self.gate.len()
                + self.gated_value.len()
                + self.gated_normed.len()
                + self.conv_out.len())
                * core::mem::size_of::<f32>()
            + self.quant.bytes()
    }
}

/// Borrowed FP32 PLE weights in HF output-major layout:
/// `key_proj [hc_dim, ple_embed_dim]`, `value_proj [hidden, ple_embed_dim]`,
/// zero-centred grouped RMSNorm weights `norm_key/norm_query/norm_conv [hc_dim]`,
/// and depthwise `conv1d` flattened `[hc_dim, conv_kernel]`.
#[derive(Clone, Copy)]
pub struct PleBlockWeights<'a> {
    pub key_proj: Qwen4LinearWeight<'a>,
    pub value_proj: Qwen4LinearWeight<'a>,
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv1d: Qwen4VectorWeight<'a>,
}

/// Borrowed stage outputs of a PLE forward call. `ngram_ids` is
/// `[T, ngram_heads]`; `output` is `[T, hc_dim]`; `last_*` are the last token's
/// stage values (`embeddings [ple_embed_dim]`, `key [hc_dim]`,
/// `key_normed [hc_dim]`, `value [hidden]`, `query_normed [hc_dim]`,
/// `gate [hc_count]`, `gated_value [hc_dim]`, `gated_value_normed [hc_dim]`,
/// `conv_output [hc_dim]`).
pub struct PleBlockStages<'a> {
    pub ngram_ids: &'a [u64],
    pub output: &'a [f32],
    pub last_embeddings: &'a [f32],
    pub last_key: &'a [f32],
    pub last_key_normed: &'a [f32],
    pub last_value: &'a [f32],
    pub last_query_normed: &'a [f32],
    pub last_gate: &'a [f32],
    pub last_gated_value: &'a [f32],
    pub last_gated_value_normed: &'a [f32],
    pub last_conv_output: &'a [f32],
}

#[inline]
fn ple_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn ple_silu(x: f32) -> f32 {
    x * ple_sigmoid(x)
}

fn ple_linear_batch(
    src: &[f32],
    weight: &Qwen4LinearWeight<'_>,
    rows_out: usize,
    cols: usize,
    tokens: usize,
    dst: &mut [f32],
    ctx: &ComputeContext,
    scratch: &mut QuantScratch,
) {
    assert_eq!(src.len(), tokens * cols, "PLE linear batch input length");
    assert!(weight.is_shape(rows_out, cols), "PLE linear weight shape");
    assert_eq!(dst.len(), tokens * rows_out, "PLE linear batch output length");
    weight
        .matvec_batch(ctx, src, tokens, dst, scratch)
        .expect("PLE batched linear matmul failed");
}

/// Grouped zero-centred RMSNorm (effective scale `1 + weight`) matching
/// `Qwen4MoeTextRMSNorm(..., group_size=hidden_size)`.
fn ple_rms_norm_grouped(
    src: &[f32],
    weight: &[f32],
    group_size: usize,
    eps: f32,
    dst: &mut [f32],
) {
    assert_eq!(src.len(), dst.len());
    assert_eq!(src.len(), weight.len());
    let groups = src.len() / group_size;
    for g in 0..groups {
        let off = g * group_size;
        let s = &src[off..off + group_size];
        let mut sum = 0.0f32;
        for &x in s {
            sum += x * x;
        }
        let inv = (sum / group_size as f32 + eps).sqrt().recip();
        for d in 0..group_size {
            dst[off + d] = s[d] * inv * (1.0 + weight[off + d]);
        }
    }
}

/// Pure shifted-token helper for one token given the previous context:
/// `previous_context` has length `context_len`, `token` is the current token;
/// `shifted[0] = token`, `shifted[s]` is the token `s` places back or EOS when
/// crossing start/EOS/reset (matching `_shift_right_ignore_eos`).
pub fn ple_shifted_tokens(
    config: &PleConfig,
    previous_context: &[u32],
    token: u32,
    shifted_out: &mut [u32],
) {
    config.validate();
    let ctx = config.context_len();
    assert_eq!(previous_context.len(), ctx, "previous_context length");
    assert_eq!(shifted_out.len(), config.ngram_size, "shifted_out length");
    shifted_out[0] = token;
    let eos = config.eos_token_id;
    let mut prev_eos: Option<usize> = None;
    for (i, &t) in previous_context.iter().enumerate() {
        if t == eos {
            prev_eos = Some(i);
        }
    }
    let seg_start = prev_eos.map(|p| p + 1).unwrap_or(0);
    let pos = ctx; // position of current token in previous_context + [token]
    let pos_in_segment = pos - seg_start;
    for shift in 1..config.ngram_size {
        let valid = pos_in_segment >= shift && ctx >= shift;
        shifted_out[shift] = if valid {
            previous_context[ctx - shift]
        } else {
            eos
        };
    }
}

/// Pure hash/row-id mapping for one token: writes `ngram_heads` row IDs into
/// `ids_out`. Uses exact integer arithmetic (XOR of `token * multiplier`,
/// remainder by head vocab size, plus head offset).
pub fn ple_row_ids(config: &PleConfig, shifted: &[u32], ids_out: &mut [u64]) {
    config.validate();
    assert_eq!(shifted.len(), config.ngram_size, "shifted length");
    let heads = config.ngram_heads();
    assert_eq!(ids_out.len(), heads, "ids_out length");
    for ngram in 2..=config.ngram_size {
        let start = (ngram - 2) * config.heads_per_ngram;
        let end = start + config.heads_per_ngram;
        let mut mixed: u128 = 0;
        for (p, &tok) in shifted.iter().enumerate().take(ngram) {
            let term = (tok as u128) * (config.layer_multipliers[p] as u128);
            if p == 0 {
                mixed = term;
            } else {
                mixed ^= term;
            }
        }
        for h in start..end {
            let size = config.head_vocab_sizes[h] as u128;
            let offset = config.head_offsets[h];
            ids_out[h] = (mixed % size) as u64 + offset;
        }
    }
}

fn ple_short_conv_step(
    state: &mut [f32],
    config: &PleConfig,
    conv_weight: &Qwen4VectorWeight<'_>,
    normed: &[f32],
    out: &mut [f32],
) {
    let hc_dim = config.hc_dim();
    let k = config.conv_kernel;
    let dilation = config.ngram_size;
    let state_len = config.short_conv_state_len();
    assert_eq!(state.len(), state_len * hc_dim, "short conv state length");
    assert_eq!(conv_weight.len(), hc_dim * k, "conv weight length");
    assert_eq!(normed.len(), hc_dim);
    assert_eq!(out.len(), hc_dim);
    // Window = [state rows..., normed]; channel c output uses window[j*dilation][c].
    for c in 0..hc_dim {
        let w_off = c * k;
        let mut acc = 0.0f32;
        for j in 0..k {
            let row = j * dilation;
            let val = if row < state_len {
                state[row * hc_dim + c]
            } else {
                normed[c]
            };
            acc += conv_weight.get(w_off + j) * val;
        }
        out[c] = ple_silu(acc);
    }
    // Shift window left by one row and append current normed row.
    state.copy_within(hc_dim.., 0);
    let last = (state_len - 1) * hc_dim;
    state[last..last + hc_dim].copy_from_slice(normed);
}

/// Run one complete PLE layer on `tokens.len()` consecutive tokens. `hidden`
/// is `[T, hc_count * hidden_size]` (hyper-connection streams entering the
/// layer before the PLE residual add); `out` receives the PLE layer output
/// `[T, hc_dim]` (caller adds it to the hyper streams per decoder-layer code).
/// Table rows are fetched on demand through `table` (only selected rows, no
/// scan or table-sized allocation). No heap allocation occurs in this
/// function after state/workspace construction.
pub fn qwen4_ple_forward<'a>(
    config: &PleConfig,
    weights: &PleBlockWeights<'_>,
    workspace: &'a mut PleWorkspace,
    state: &mut PleState,
    table: &dyn PleRowSource,
    hidden: &[f32],
    tokens: &[u32],
    out: &'a mut [f32],
) -> PleBlockStages<'a> {
    config.validate();
    assert_eq!(
        workspace.geometry,
        config.shape(),
        "PLE workspace/config mismatch"
    );
    assert_eq!(state.history.len(), config.context_len(), "PLE state history length mismatch");
    assert_eq!(
        state.short_conv_state.len(),
        config.short_conv_state_len() * config.hc_dim(),
        "PLE state short-conv length mismatch"
    );
    let h = config.hidden_size;
    let hc = config.hc_count;
    let hc_dim = config.hc_dim();
    let heads = config.ngram_heads();
    let head_dim = config.head_dim();
    let ple_dim = config.ple_embed_dim;
    let t_count = tokens.len();
    assert_eq!(hidden.len(), t_count * hc_dim, "hidden must be [T, hc_dim]");
    assert_eq!(out.len(), t_count * hc_dim, "out must be [T, hc_dim]");
    assert!(t_count <= workspace.max_tokens, "tokens exceed workspace capacity");
    assert_eq!(table.head_dim(), head_dim, "PLE table head dim mismatch");
    assert!(weights.key_proj.is_shape(hc_dim, ple_dim), "key_proj shape");
    assert!(weights.value_proj.is_shape(h, ple_dim), "value_proj shape");
    assert_eq!(weights.norm_key.len(), hc_dim, "norm_key length");
    assert_eq!(weights.norm_query.len(), hc_dim, "norm_query length");
    assert_eq!(weights.norm_conv.len(), hc_dim, "norm_conv length");
    assert_eq!(weights.conv1d.len(), hc_dim * config.conv_kernel, "conv1d length");

    if t_count == 0 {
        return PleBlockStages {
            ngram_ids: &workspace.all_ngram_ids[..0],
            output: &out[..0],
            last_embeddings: &workspace.embeddings_all[..0],
            last_key: &workspace.key_all[..0],
            last_key_normed: &workspace.key_normed[..0],
            last_value: &workspace.value_all[..0],
            last_query_normed: &workspace.query_normed[..0],
            last_gate: &workspace.gate[..0],
            last_gated_value: &workspace.gated_value[..0],
            last_gated_value_normed: &workspace.gated_normed[..0],
            last_conv_output: &workspace.conv_out[..0],
        };
    }
    let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();

    // 1-2. Shifted history/row IDs and selected PLE table rows for all
    // tokens in the chunk (history is advanced exactly as a sequential loop
    // would; only selected rows are fetched).
    let ctx_len = config.context_len();
    let rows = table.row_count() as u64;
    for local_t in 0..t_count {
        let token = tokens[local_t];
        ple_shifted_tokens(config, &state.history, token, &mut workspace.shifted);
        ple_row_ids(config, &workspace.shifted, &mut workspace.ngram_ids);
        let ids_all_off = local_t * heads;
        workspace.all_ngram_ids[ids_all_off..ids_all_off + heads]
            .copy_from_slice(&workspace.ngram_ids);
        let emb_t = &mut workspace.embeddings_all
            [local_t * ple_dim..(local_t + 1) * ple_dim];
        for hd in 0..heads {
            let row = workspace.ngram_ids[hd];
            assert!(row < rows, "PLE row id {row} out of range ({rows} rows)");
            let dst = &mut emb_t[hd * head_dim..(hd + 1) * head_dim];
            let ok = table.read_row(row, dst);
            assert!(ok, "PLE table row read failed for row {row}");
        }
        // Advance token-history context (last context_len tokens).
        state.history.copy_within(1.., 0);
        state.history[ctx_len - 1] = token;
    }

    // 3a. Batched projections for the whole token chunk.
    ple_linear_batch(
        &workspace.embeddings_all[..t_count * ple_dim],
        &weights.key_proj,
        hc_dim,
        ple_dim,
        t_count,
        &mut workspace.key_all[..t_count * hc_dim],
        &workspace.ctx,
        &mut workspace.quant,
    );
    ple_linear_batch(
        &workspace.embeddings_all[..t_count * ple_dim],
        &weights.value_proj,
        h,
        ple_dim,
        t_count,
        &mut workspace.value_all[..t_count * h],
        &workspace.ctx,
        &mut workspace.quant,
    );

    for local_t in 0..t_count {
        // 3b. Per-token grouped norms, gating and recurrent depthwise conv.
        let key_t = &workspace.key_all[local_t * hc_dim..(local_t + 1) * hc_dim];
        let value_t = &workspace.value_all[local_t * h..(local_t + 1) * h];
        ple_rms_norm_grouped(
            key_t,
            weights.norm_key,
            h,
            config.rms_eps,
            &mut workspace.key_normed,
        );
        let x = &hidden[local_t * hc_dim..(local_t + 1) * hc_dim];
        ple_rms_norm_grouped(
            x,
            weights.norm_query,
            h,
            config.rms_eps,
            &mut workspace.query_normed,
        );
        for stream in 0..hc {
            let off = stream * h;
            let mut dot = 0.0f32;
            for d in 0..h {
                dot += workspace.key_normed[off + d] * workspace.query_normed[off + d];
            }
            let g = dot * inv_sqrt_h;
            let sign = if g > 0.0 {
                1.0f32
            } else if g < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            workspace.gate[stream] = sign * g.abs().max(1e-6f32).sqrt();
        }
        for stream in 0..hc {
            let s = ple_sigmoid(workspace.gate[stream]);
            let off = stream * h;
            for d in 0..h {
                workspace.gated_value[off + d] = s * value_t[d];
            }
        }
        ple_rms_norm_grouped(
            &workspace.gated_value,
            weights.norm_conv,
            h,
            config.rms_eps,
            &mut workspace.gated_normed,
        );
        // 4. Depthwise causal short convolution (dilation = ngram_size).
        ple_short_conv_step(
            &mut state.short_conv_state,
            config,
            &weights.conv1d,
            &workspace.gated_normed,
            &mut workspace.conv_out,
        );
        let ot = &mut out[local_t * hc_dim..(local_t + 1) * hc_dim];
        for i in 0..hc_dim {
            ot[i] = workspace.gated_value[i] + workspace.conv_out[i];
        }
    }

    let last = t_count - 1;
    PleBlockStages {
        ngram_ids: &workspace.all_ngram_ids[..t_count * heads],
        output: &out[..t_count * hc_dim],
        last_embeddings: &workspace.embeddings_all[last * ple_dim..(last + 1) * ple_dim],
        last_key: &workspace.key_all[last * hc_dim..(last + 1) * hc_dim],
        last_key_normed: &workspace.key_normed[..hc_dim],
        last_value: &workspace.value_all[last * h..(last + 1) * h],
        last_query_normed: &workspace.query_normed[..hc_dim],
        last_gate: &workspace.gate[..hc],
        last_gated_value: &workspace.gated_value[..hc_dim],
        last_gated_value_normed: &workspace.gated_normed[..hc_dim],
        last_conv_output: &workspace.conv_out[..hc_dim],
    }
}
