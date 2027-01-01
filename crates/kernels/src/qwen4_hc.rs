//! Qwen4 hyper-connection residual streams and final mixer (feature `qwen4-hc`).
//!
//! Scope: exact FP32 Qwen4 `Qwen4MoeTextGatedResidual` equations and residual
//! join (Q08). This is a standalone kernel block; it is not wired into the
//! engine or model loader, and generation remains disabled.
//!
//! Equations follow the pinned Hugging Face Transformers source at commit
//! `312d00aad03056da5ae56c1302b5db594b92e711`
//! (`Qwen4MoeTextGatedResidual.forward` and `Qwen4MoeTextDecoderLayer.forward`):
//!
//! ```text
//! normed = RMSNormGrouped(hyper_input, hidden_size, eps) * (1 + hc_norm_weight)
//! mix    = sigmoid(up(silu(down(normed) / hc_count)))
//! mixed  = mean_stream(mix * normed)                       # [T, hidden]
//! inject = 2 * sigmoid(block_inject(normed) / hc_count)     # combine blocks only
//! joined = hyper_input + (block_out[:, None, :] * inject[:, :, None]).flatten_streams
//! ```
//!
//! The final mixer uses the same normalize/down/up/mix path with no block
//! injection and returns the mixed `[T, hidden]` hidden state.
//!
//! No DeepSeek mixer is substituted.

use crate::qwen4_linear::Qwen4LinearWeight;
use crate::{ComputeContext, KernelBackend, QuantScratch};

/// Hyper-connection configuration. Real Qwen4-35B-A3B:
/// `hidden_size=2048`, `hc_count=4`, `hc_lowrank=256`, `rms_eps=1e-6`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4HcConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_eps: f32,
}

impl Qwen4HcConfig {
    pub fn validate(self) {
        assert!(self.hidden_size > 0, "hidden_size must be positive");
        assert!(self.hc_count > 0, "hc_count must be positive");
        assert!(self.hc_lowrank > 0, "hc_lowrank must be positive");
        assert!(
            self.rms_eps.is_finite() && self.rms_eps >= 0.0,
            "rms_eps must be finite and non-negative"
        );
    }

    /// Total stream feature width (`hc_count * hidden_size`).
    pub fn hc_dim(self) -> usize {
        self.validate();
        self.hc_count * self.hidden_size
    }
}

/// Borrowed FP32 hyper-connection weights in HF linear layout (output-major
/// `[out_features, in_features]`). `hc_norm` is the stored zero-based RMSNorm
/// parameter (effective scale `1 + weight`).
#[derive(Clone, Copy)]
pub struct Qwen4HcWeights<'a> {
    /// `[hc_count * hidden_size]`
    pub hc_norm: &'a [f32],
    /// `input_mix_weight_down.weight` `[hc_lowrank, hc_count * hidden_size]`
    pub down: Qwen4LinearWeight<'a>,
    /// `input_mix_weight_up.weight` `[hc_count * hidden_size, hc_lowrank]`
    pub up: Qwen4LinearWeight<'a>,
    /// `block_inject_weight.weight` `[hc_count, hc_count * hidden_size]`.
    /// `None` for the final hyper-connection mixer.
    pub block_inject: Option<Qwen4LinearWeight<'a>>,
}

/// Reusable batched scratch for the three HC projections (`down`, `up`,
/// optional `block_inject`), sized for up to `max_tokens` tokens.
pub struct Qwen4HcWorkspace {
    config: Qwen4HcConfig,
    max_tokens: usize,
    normed: Vec<f32>,
    low: Vec<f32>,
    gate: Vec<f32>,
    ctx: ComputeContext,
    quant: QuantScratch,
}

impl Qwen4HcWorkspace {
    pub fn new(config: Qwen4HcConfig, max_tokens: usize) -> Self {
        config.validate();
        let t = max_tokens.max(1);
        let ctx = ComputeContext::new(KernelBackend::Auto, 1)
            .expect("single-threaded HC compute context");
        let quant = QuantScratch::new(config.hc_dim(), t);
        Self {
            config,
            max_tokens,
            normed: vec![0.0; t * config.hc_dim()],
            low: vec![0.0; t * config.hc_lowrank],
            gate: vec![0.0; t * config.hc_dim()],
            ctx,
            quant,
        }
    }

    pub fn config(&self) -> Qwen4HcConfig {
        self.config
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn scratch_bytes(&self) -> usize {
        let elems = self.normed.len() + self.low.len() + self.gate.len();
        elems * core::mem::size_of::<f32>() + self.quant.bytes()
    }

    pub fn allocation_bytes(config: Qwen4HcConfig, max_tokens: usize) -> usize {
        config.validate();
        let t = max_tokens.max(1);
        t * (2 * config.hc_dim() + config.hc_lowrank) * core::mem::size_of::<f32>()
            + QuantScratch::bytes_for(config.hc_dim(), t)
    }
}

#[inline]
fn hc_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn hc_silu(x: f32) -> f32 {
    x * hc_sigmoid(x)
}

/// Grouped zero-centred RMSNorm over `hc_count` streams of length `hidden_size`
/// (same semantics as `Qwen4MoeTextRMSNorm(hc_count * hidden_size,
/// group_size=hidden_size)`): variance per stream, normalize, then elementwise
/// multiply by `1 + hc_norm_weight`.
fn hc_norm_row(src: &[f32], weight: &[f32], hidden_size: usize, eps: f32, dst: &mut [f32]) {
    let hc = src.len() / hidden_size;
    for stream in 0..hc {
        let off = stream * hidden_size;
        let s = &src[off..off + hidden_size];
        let mut sum = 0.0f32;
        for &x in s {
            sum += x * x;
        }
        let inv = (sum / hidden_size as f32 + eps).sqrt().recip();
        for d in 0..hidden_size {
            dst[off + d] = s[d] * inv * (1.0 + weight[off + d]);
        }
    }
}

/// Run the Qwen4 pre-block hyper-connection mixing and optional injection on
/// `[T, hc_count * hidden_size]` hyper inputs.
///
/// * `mixed_out` receives `[T, hidden_size]` stream-mixed input for the block.
/// * `injection_out` (combine blocks) receives `[T, hc_count]` injection
///   weights; requires `weights.block_inject = Some(..)`.
/// * `normed_debug` optionally receives `[T, hc_count * hidden_size]` normed
///   hyper inputs for verification; pass `None` in production hot paths.
///
/// No heap allocation occurs in this function.
pub fn qwen4_hc_prepare(
    config: Qwen4HcConfig,
    weights: &Qwen4HcWeights<'_>,
    workspace: &mut Qwen4HcWorkspace,
    hyper_input: &[f32],
    mixed_out: &mut [f32],
    injection_out: Option<&mut [f32]>,
    normed_debug: Option<&mut [f32]>,
) {
    config.validate();
    assert_eq!(config, workspace.config, "HC workspace/config mismatch");
    let h = config.hidden_size;
    let hc = config.hc_count;
    let low_rank = config.hc_lowrank;
    let hc_dim = config.hc_dim();
    assert_eq!(hyper_input.len() % hc_dim, 0, "hyper_input must be [T, hc_dim]");
    let tokens = hyper_input.len() / hc_dim;
    assert!(tokens <= workspace.max_tokens.max(1), "tokens exceed workspace capacity");
    assert_eq!(mixed_out.len(), tokens * h, "mixed_out must be [T, hidden]");
    if let Some(inj) = &injection_out {
        assert_eq!(inj.len(), tokens * hc, "injection_out must be [T, hc_count]");
        assert!(
            weights.block_inject.is_some(),
            "injection output requested for a mixer without block_inject"
        );
    }
    if let Some(db) = &normed_debug {
        assert_eq!(db.len(), tokens * hc_dim, "normed_debug must be [T, hc_dim]");
    }
    assert_eq!(weights.hc_norm.len(), hc_dim, "hc_norm length");
    assert!(weights.down.is_shape(low_rank, hc_dim), "down weight shape");
    assert!(weights.up.is_shape(hc_dim, low_rank), "up weight shape");
    if let Some(inj_w) = weights.block_inject {
        assert!(inj_w.is_shape(hc, hc_dim), "block_inject weight shape");
    }
    if tokens == 0 {
        return;
    }
    let inv_hc = 1.0f32 / hc as f32;
    let normed_len = tokens * hc_dim;
    let low_len = tokens * low_rank;
    // Grouped norms for all tokens first.
    for t in 0..tokens {
        let x = &hyper_input[t * hc_dim..(t + 1) * hc_dim];
        hc_norm_row(
            x,
            weights.hc_norm,
            h,
            config.rms_eps,
            &mut workspace.normed[t * hc_dim..(t + 1) * hc_dim],
        );
    }
    if let Some(db) = normed_debug {
        db[..normed_len].copy_from_slice(&workspace.normed[..normed_len]);
    }
    // Batched down -> SiLU -> up -> sigmoid projections across the chunk.
    weights
        .down
        .matvec_batch(
            &workspace.ctx,
            &workspace.normed[..normed_len],
            tokens,
            &mut workspace.low[..low_len],
            &mut workspace.quant,
        )
        .expect("HC batched down matmul failed");
    for v in workspace.low[..low_len].iter_mut() {
        *v = hc_silu(*v * inv_hc);
    }
    weights
        .up
        .matvec_batch(
            &workspace.ctx,
            &workspace.low[..low_len],
            tokens,
            &mut workspace.gate[..normed_len],
            &mut workspace.quant,
        )
        .expect("HC batched up matmul failed");
    for v in workspace.gate[..normed_len].iter_mut() {
        *v = hc_sigmoid(*v);
    }
    // Batched block injection projection when requested.
    if let (Some(inj_w), Some(inj)) =
        (weights.block_inject, injection_out)
    {
        let inj_len = tokens * hc;
        inj_w
            .matvec_batch(
                &workspace.ctx,
                &workspace.normed[..normed_len],
                tokens,
                &mut inj[..inj_len],
                &mut workspace.quant,
            )
            .expect("HC batched block_inject matmul failed");
        for v in inj[..inj_len].iter_mut() {
            *v = 2.0 * hc_sigmoid(*v * inv_hc);
        }
    }
    // mixed = mean over streams of gate * normed.
    for t in 0..tokens {
        let base = t * hc_dim;
        let mixed = &mut mixed_out[t * h..(t + 1) * h];
        for d in 0..h {
            let mut sum = 0.0f32;
            for stream in 0..hc {
                let i = base + stream * h + d;
                sum += workspace.gate[i] * workspace.normed[i];
            }
            mixed[d] = sum * inv_hc;
        }
    }
}

/// Residual hyper-connection join after a block:
/// `hyper_out = hyper_input + (block_out[:, None, :] * injection[:, :, None])`
/// flattened over the `hc_count` streams.
///
/// `hyper_input`/`hyper_out` are `[T, hc_count * hidden_size]`, `block_out` is
/// `[T, hidden_size]`, and `injection` is `[T, hc_count]`. No heap allocation.
pub fn qwen4_hc_join(
    config: Qwen4HcConfig,
    hyper_input: &[f32],
    block_out: &[f32],
    injection: &[f32],
    hyper_out: &mut [f32],
) {
    config.validate();
    let h = config.hidden_size;
    let hc = config.hc_count;
    let hc_dim = config.hc_dim();
    assert_eq!(hyper_input.len() % hc_dim, 0, "hyper_input must be [T, hc_dim]");
    let tokens = hyper_input.len() / hc_dim;
    assert_eq!(hyper_out.len(), hyper_input.len(), "hyper_out length");
    assert_eq!(block_out.len(), tokens * h, "block_out must be [T, hidden]");
    assert_eq!(injection.len(), tokens * hc, "injection must be [T, hc_count]");
    for t in 0..tokens {
        let x = &hyper_input[t * hc_dim..(t + 1) * hc_dim];
        let y = &block_out[t * h..(t + 1) * h];
        let inj = &injection[t * hc..(t + 1) * hc];
        let dst = &mut hyper_out[t * hc_dim..(t + 1) * hc_dim];
        for stream in 0..hc {
            let scale = inj[stream];
            let off = stream * h;
            for d in 0..h {
                dst[off + d] = x[off + d] + y[d] * scale;
            }
        }
    }
}

/// In-place variant of [`qwen4_hc_join`] for the hybrid model inner loop:
/// updates each element from itself and the block/injection terms without a
/// second hyper-stream buffer. No heap allocation.
pub fn qwen4_hc_join_in_place(
    config: Qwen4HcConfig,
    hyper: &mut [f32],
    block_out: &[f32],
    injection: &[f32],
) {
    config.validate();
    let h = config.hidden_size;
    let hc = config.hc_count;
    let hc_dim = config.hc_dim();
    assert_eq!(hyper.len() % hc_dim, 0, "hyper must be [T, hc_dim]");
    let tokens = hyper.len() / hc_dim;
    assert_eq!(block_out.len(), tokens * h, "block_out must be [T, hidden]");
    assert_eq!(injection.len(), tokens * hc, "injection must be [T, hc_count]");
    for t in 0..tokens {
        let y = &block_out[t * h..(t + 1) * h];
        let inj = &injection[t * hc..(t + 1) * hc];
        let dst = &mut hyper[t * hc_dim..(t + 1) * hc_dim];
        for stream in 0..hc {
            let scale = inj[stream];
            let off = stream * h;
            for d in 0..h {
                dst[off + d] += y[d] * scale;
            }
        }
    }
}

/// Final hyper-connection mixer (`use_combine=False`): runs the exact same
/// grouped norm/down/up/mix path with no block injection and returns
/// `[T, hidden_size]` in `out`. Pass weights with `block_inject = None`; if a
/// block-inject weight is supplied it is ignored (the final mixer never
/// injects). No heap allocation.
pub fn qwen4_hc_final_mix(
    config: Qwen4HcConfig,
    weights: &Qwen4HcWeights<'_>,
    workspace: &mut Qwen4HcWorkspace,
    hyper_input: &[f32],
    out: &mut [f32],
) {
    qwen4_hc_prepare(config, weights, workspace, hyper_input, out, None, None);
}
