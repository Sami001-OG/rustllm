//! Mixed-quant Qwen4 split-GGUF tensor binding (opt-in `qwen4` feature).
//!
//! Binds the pinned Q4_K_M `qwen4exp` layout directly from [`SplitGguf`]
//! mappings into the block kernels' borrowed weight views:
//!
//! * Q8_0 / Q4_K / BF16 matrices stay zero-copy as `MatWeight` handles and
//!   execute through the raw quantized `matvec` kernels with each block
//!   workspace's preallocated scratch;
//! * F32 matrices/vectors are borrowed directly;
//! * routed expert tensors (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`,
//!   Q4_K) are never expanded into FP32 or copied: [`Qwen4QuantExperts`]
//!   keeps only the three mapped tensor slices and touches the selected
//!   expert rows on demand;
//! * the IQ4_NL PLE table stays in its owning shard and is read row-by-row
//!   through [`Qwen4PleTable`];
//! * fused GGUF tensors are split by row exactly as llama.cpp's converter
//!   merged them: `attn_qkv_gate = [qkv | z]`, `ssm_beta_alpha = [beta |
//!   alpha]`, `hc_*_down_inject = [down | inject]`;
//! * zero-centred RMSNorm parameters that the converter stored as `1 + w`
//!   (`hc_*_norm`, `output_hc_norm`, `attn_q/k_norm`, `indexer.*_norm`,
//!   `ple_norm_*`) are converted back to the kernels' zero-centred convention
//!   (`stored_gain - 1`). `ssm_norm.weight` is a direct gated-RMSNorm gain and
//!   is not adjusted.
//!
//! Binding allocates only tiny owned buffers (adjusted norm vectors plus the
//! per-expert scratch/stats); all large weights remain borrowed from the
//! split mappings. No tensor payload is copied or dequantized at bind time.

use crate::config::Qwen4Config;
use crate::error::CoreError;
use crate::qwen4_model::{Qwen4AttentionWeights, Qwen4LayerWeights, Qwen4Model, Qwen4Weights};
use crate::qwen4_ple::Qwen4PleTable;
use crate::qwen4_shapes;
use crate::split_gguf::{SplitGguf, SplitTensorView};
use rustllm_kernels::gdn::GdnBlockWeights;
use rustllm_kernels::qwen4_hc::Qwen4HcWeights;
use rustllm_kernels::qwen4_linear::{Qwen4LinearWeight, Qwen4VectorWeight};
use rustllm_kernels::qwen4_moe::{Qwen4MoeConfig, Qwen4MoeExpertSource, Qwen4MoeWeights};
use rustllm_kernels::qwen4_ple::PleBlockWeights;
use rustllm_kernels::qwen4_qsa::QsaBlockWeights;
use rustllm_kernels::{
    matmul_multi, matvec, ComputeContext, KernelBackend, MatWeight, QuantScratch, TensorType,
};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

const F32: &[TensorType] = &[TensorType::F32];
const Q8: &[TensorType] = &[TensorType::Q8_0];
const Q4K: &[TensorType] = &[TensorType::Q4_K];
const BF16: &[TensorType] = &[TensorType::BF16];
const Q8_OR_BF16: &[TensorType] = &[TensorType::Q8_0, TensorType::BF16];

/// Streaming routed-expert bank over the three Q4_K GGUF tensors.
///
/// All three tensors stay borrowed for the lifetime of the bank; each
/// `expert_ffn` call slices only the requested expert and evaluates gate/up/
/// down through raw Q4_K `matvec` into preallocated scratch. Per-expert call
/// counters expose which experts were actually evaluated so tests can prove
/// unselected experts are never touched.
pub struct Qwen4QuantExperts<'a> {
    config: Qwen4MoeConfig,
    gate_ty: TensorType,
    gate_data: &'a [u8],
    up_ty: TensorType,
    up_data: &'a [u8],
    down_ty: TensorType,
    down_data: &'a [u8],
    gate_expert_bytes: usize,
    up_expert_bytes: usize,
    down_expert_bytes: usize,
    ctx: ComputeContext,
    quant: RefCell<QuantScratch>,
    calls: Vec<AtomicU64>,
}

fn expert_tensor_bytes(
    name: &str,
    ty: TensorType,
    rows: usize,
    cols: usize,
) -> Result<usize, CoreError> {
    if ty != TensorType::Q4_K {
        return Err(CoreError::Unsupported(format!(
            "qwen4 routed expert tensor `{name}` has type {}, expected Q4_K",
            ty.name()
        )));
    }
    let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
        CoreError::Config(format!(
            "qwen4 routed expert tensor `{name}` cols {cols} are incompatible with {}",
            ty.name()
        ))
    })?;
    row_bytes.checked_mul(rows).ok_or_else(|| {
        CoreError::Config(format!("qwen4 routed expert tensor `{name}` size overflow"))
    })
}

impl<'a> Qwen4QuantExperts<'a> {
    /// Construct a borrowed Q4_K expert bank for `config`.
    ///
    /// `gate_data`/`up_data` are laid out as `[experts, inter, hidden]` rows
    /// (`[hidden, inter, experts]` GGUF dims); `down_data` as
    /// `[experts, hidden, inter]` rows (`[inter, hidden, experts]` GGUF dims).
    pub fn new(
        config: Qwen4MoeConfig,
        gate_ty: TensorType,
        gate_data: &'a [u8],
        up_ty: TensorType,
        up_data: &'a [u8],
        down_ty: TensorType,
        down_data: &'a [u8],
    ) -> Result<Self, CoreError> {
        config.validate();
        let h = config.hidden_size;
        let inter = config.moe_intermediate;
        let experts = config.num_experts;
        let gate_expert_bytes = expert_tensor_bytes("ffn_gate_exps.weight", gate_ty, inter, h)?;
        let up_expert_bytes = expert_tensor_bytes("ffn_up_exps.weight", up_ty, inter, h)?;
        let down_expert_bytes = expert_tensor_bytes("ffn_down_exps.weight", down_ty, h, inter)?;
        for (name, got, per_expert) in [
            ("ffn_gate_exps.weight", gate_data.len(), gate_expert_bytes),
            ("ffn_up_exps.weight", up_data.len(), up_expert_bytes),
            ("ffn_down_exps.weight", down_data.len(), down_expert_bytes),
        ] {
            let expected = per_expert
                .checked_mul(experts)
                .ok_or_else(|| CoreError::Config(format!("qwen4 `{name}` byte size overflow")))?;
            if got != expected {
                return Err(CoreError::Config(format!(
                    "qwen4 routed expert tensor `{name}` byte length {got} != {experts} * {per_expert} ({expected})"
                )));
            }
        }
        let ctx = ComputeContext::new(KernelBackend::Auto, 1).map_err(CoreError::Kernel)?;
        let quant = QuantScratch::try_new(h.max(inter), 1).map_err(CoreError::Kernel)?;
        let calls = (0..experts).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            config,
            gate_ty,
            gate_data,
            up_ty,
            up_data,
            down_ty,
            down_data,
            gate_expert_bytes,
            up_expert_bytes,
            down_expert_bytes,
            ctx,
            quant: RefCell::new(quant),
            calls,
        })
    }

    pub fn config(&self) -> Qwen4MoeConfig {
        self.config
    }

    /// Number of completed expert FFN evaluations for `expert`.
    pub fn expert_calls(&self, expert: usize) -> u64 {
        self.calls
            .get(expert)
            .map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Total completed expert FFN evaluations across all experts.
    pub fn total_expert_calls(&self) -> u64 {
        self.calls.iter().map(|c| c.load(Ordering::Relaxed)).sum()
    }
}

impl Qwen4MoeExpertSource for Qwen4QuantExperts<'_> {
    fn validate(&self, config: Qwen4MoeConfig) -> bool {
        self.config == config
    }

    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let h = self.config.hidden_size;
        let inter = self.config.moe_intermediate;
        if expert >= self.config.num_experts
            || x.len() != h
            || gate_scratch.len() != inter
            || up_scratch.len() != inter
            || out.len() != h
        {
            return false;
        }
        let Some(gate_start) = expert.checked_mul(self.gate_expert_bytes) else {
            return false;
        };
        let Some(up_start) = expert.checked_mul(self.up_expert_bytes) else {
            return false;
        };
        let Some(down_start) = expert.checked_mul(self.down_expert_bytes) else {
            return false;
        };
        let Some(gate_bytes) = self
            .gate_data
            .get(gate_start..gate_start + self.gate_expert_bytes)
        else {
            return false;
        };
        let Some(up_bytes) = self.up_data.get(up_start..up_start + self.up_expert_bytes) else {
            return false;
        };
        let Some(down_bytes) = self
            .down_data
            .get(down_start..down_start + self.down_expert_bytes)
        else {
            return false;
        };
        let Ok(gate_w) = MatWeight::new(self.gate_ty, gate_bytes, inter, h) else {
            return false;
        };
        let Ok(up_w) = MatWeight::new(self.up_ty, up_bytes, inter, h) else {
            return false;
        };
        let Ok(down_w) = MatWeight::new(self.down_ty, down_bytes, h, inter) else {
            return false;
        };
        let Ok(mut quant) = self.quant.try_borrow_mut() else {
            return false;
        };
        if matvec(
            &self.ctx,
            &gate_w,
            x,
            &mut gate_scratch[..inter],
            &mut quant,
        )
        .is_err()
        {
            return false;
        }
        if matvec(&self.ctx, &up_w, x, &mut up_scratch[..inter], &mut quant).is_err() {
            return false;
        }
        for i in 0..inter {
            let g = gate_scratch[i];
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                e / (1.0 + e)
            };
            gate_scratch[i] = g * sig * up_scratch[i];
        }
        if matvec(
            &self.ctx,
            &down_w,
            &gate_scratch[..inter],
            &mut out[..h],
            &mut quant,
        )
        .is_err()
        {
            return false;
        }
        self.calls[expert].fetch_add(1, Ordering::Relaxed);
        true
    }

    fn expert_ffn_batch(
        &self,
        expert: usize,
        xs: &[f32],
        tokens: usize,
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
        scratch: &mut QuantScratch,
    ) -> bool {
        let h = self.config.hidden_size;
        let inter = self.config.moe_intermediate;
        if tokens == 0 {
            return xs.is_empty()
                && gate_scratch.is_empty()
                && up_scratch.is_empty()
                && out.is_empty();
        }
        if expert >= self.config.num_experts
            || xs.len() != tokens * h
            || gate_scratch.len() != tokens * inter
            || up_scratch.len() != tokens * inter
            || out.len() != tokens * h
        {
            return false;
        }
        let Some(gate_start) = expert.checked_mul(self.gate_expert_bytes) else {
            return false;
        };
        let Some(up_start) = expert.checked_mul(self.up_expert_bytes) else {
            return false;
        };
        let Some(down_start) = expert.checked_mul(self.down_expert_bytes) else {
            return false;
        };
        let Some(gate_bytes) = self
            .gate_data
            .get(gate_start..gate_start + self.gate_expert_bytes)
        else {
            return false;
        };
        let Some(up_bytes) = self.up_data.get(up_start..up_start + self.up_expert_bytes) else {
            return false;
        };
        let Some(down_bytes) = self
            .down_data
            .get(down_start..down_start + self.down_expert_bytes)
        else {
            return false;
        };
        let Ok(gate_w) = MatWeight::new(self.gate_ty, gate_bytes, inter, h) else {
            return false;
        };
        let Ok(up_w) = MatWeight::new(self.up_ty, up_bytes, inter, h) else {
            return false;
        };
        let Ok(down_w) = MatWeight::new(self.down_ty, down_bytes, h, inter) else {
            return false;
        };
        let mut gate_up_out: [&mut [f32]; 2] = [gate_scratch, up_scratch];
        if matmul_multi(
            &self.ctx,
            &[gate_w, up_w],
            xs,
            tokens,
            &mut gate_up_out,
            scratch,
        )
        .is_err()
        {
            return false;
        }
        for i in 0..tokens * inter {
            let g = gate_up_out[0][i];
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                e / (1.0 + e)
            };
            gate_up_out[0][i] = g * sig * gate_up_out[1][i];
        }
        let mut down_out: [&mut [f32]; 1] = [out];
        if matmul_multi(
            &self.ctx,
            &[down_w],
            gate_up_out[0],
            tokens,
            &mut down_out,
            scratch,
        )
        .is_err()
        {
            return false;
        }
        self.calls[expert].fetch_add(tokens as u64, Ordering::Relaxed);
        true
    }
}

struct StoredHc<'a> {
    norm: Vec<f32>,
    down: Qwen4LinearWeight<'a>,
    up: Qwen4LinearWeight<'a>,
    inject: Option<Qwen4LinearWeight<'a>>,
}

impl StoredHc<'_> {
    fn view(&self) -> Qwen4HcWeights<'_> {
        Qwen4HcWeights {
            hc_norm: &self.norm,
            down: self.down,
            up: self.up,
            block_inject: self.inject,
        }
    }
}

struct StoredGdn<'a> {
    in_proj_qkv: Qwen4LinearWeight<'a>,
    in_proj_z: Qwen4LinearWeight<'a>,
    in_proj_b: Qwen4LinearWeight<'a>,
    in_proj_a: Qwen4LinearWeight<'a>,
    conv1d: &'a [f32],
    dt_bias: &'a [f32],
    a_log: &'a [f32],
    norm_weight: &'a [f32],
    out_proj: Qwen4LinearWeight<'a>,
}

impl StoredGdn<'_> {
    fn view(&self) -> GdnBlockWeights<'_> {
        GdnBlockWeights {
            in_proj_qkv: self.in_proj_qkv,
            in_proj_z: self.in_proj_z,
            in_proj_b: self.in_proj_b,
            in_proj_a: self.in_proj_a,
            conv1d: self.conv1d,
            dt_bias: self.dt_bias,
            a_log: self.a_log,
            norm_weight: self.norm_weight,
            out_proj: self.out_proj,
        }
    }
}

struct StoredQsa<'a> {
    q_proj: Qwen4LinearWeight<'a>,
    k_proj: Qwen4LinearWeight<'a>,
    v_proj: Qwen4LinearWeight<'a>,
    o_proj: Qwen4LinearWeight<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_q_proj: Qwen4LinearWeight<'a>,
    indexer_k_proj: Qwen4LinearWeight<'a>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
}

impl StoredQsa<'_> {
    fn view(&self) -> QsaBlockWeights<'_> {
        QsaBlockWeights {
            q_proj: self.q_proj,
            k_proj: self.k_proj,
            v_proj: self.v_proj,
            o_proj: self.o_proj,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            indexer_q_proj: self.indexer_q_proj,
            indexer_k_proj: self.indexer_k_proj,
            indexer_q_norm: &self.indexer_q_norm,
            indexer_k_norm: &self.indexer_k_norm,
        }
    }
}

struct StoredMoe<'a> {
    router: Qwen4LinearWeight<'a>,
    shared_gate: Qwen4LinearWeight<'a>,
    shared_up: Qwen4LinearWeight<'a>,
    shared_down: Qwen4LinearWeight<'a>,
    shared_gate_inp: &'a [f32],
}

impl StoredMoe<'_> {
    fn view(&self) -> Qwen4MoeWeights<'_> {
        Qwen4MoeWeights {
            router: self.router,
            shared_gate: self.shared_gate,
            shared_up: self.shared_up,
            shared_down: self.shared_down,
            shared_gate_inp: self.shared_gate_inp,
        }
    }
}

struct StoredPle<'a> {
    key_proj: Qwen4LinearWeight<'a>,
    value_proj: Qwen4LinearWeight<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Qwen4VectorWeight<'a>,
}

impl StoredPle<'_> {
    fn view(&self) -> PleBlockWeights<'_> {
        PleBlockWeights {
            key_proj: self.key_proj,
            value_proj: self.value_proj,
            norm_key: &self.norm_key,
            norm_query: &self.norm_query,
            norm_conv: &self.norm_conv,
            conv1d: self.conv1d,
        }
    }
}

enum StoredAttention<'a> {
    Linear(StoredGdn<'a>),
    Full(StoredQsa<'a>),
}

struct StoredLayer<'a> {
    attention: StoredAttention<'a>,
    attn_hc: StoredHc<'a>,
    mlp_hc: StoredHc<'a>,
    moe: StoredMoe<'a>,
    ple: Option<StoredPle<'a>>,
}

impl<'a> StoredLayer<'a> {
    fn view<'m>(&'m self, expert: &'m dyn Qwen4MoeExpertSource) -> Qwen4LayerWeights<'m>
    where
        'a: 'm,
    {
        let attention = match &self.attention {
            StoredAttention::Linear(g) => Qwen4AttentionWeights::Linear(g.view()),
            StoredAttention::Full(q) => Qwen4AttentionWeights::Full(q.view()),
        };
        Qwen4LayerWeights {
            attention,
            attn_hc: self.attn_hc.view(),
            mlp_hc: self.mlp_hc.view(),
            moe: self.moe.view(),
            experts: expert,
            ple: self.ple.as_ref().map(StoredPle::view),
        }
    }
}

/// Borrowed mixed-quant Qwen4 weights resolved from a validated split GGUF.
///
/// Construct with [`Qwen4SplitWeights::from_split`], then run a closure with a
/// validated [`Qwen4Model`] via [`Qwen4SplitWeights::with_model`]:
///
/// ```ignore
/// let cfg = Qwen4Config::from_shards(&split)?;
/// let bound = Qwen4SplitWeights::from_split(&cfg, &split)?;
/// bound.with_model(&cfg, |model| { /* forward_chunk(...) */ })?;
/// ```
pub struct Qwen4SplitWeights<'a> {
    token_embd: Qwen4LinearWeight<'a>,
    output: Qwen4LinearWeight<'a>,
    final_hc: StoredHc<'a>,
    layers: Vec<StoredLayer<'a>>,
    experts: Vec<Qwen4QuantExperts<'a>>,
    table: Qwen4PleTable<'a>,
}

fn required_tensor<'a>(split: &'a SplitGguf, name: &str) -> Result<SplitTensorView<'a>, CoreError> {
    split
        .tensor(name)
        .ok_or_else(|| CoreError::Config(format!("qwen4 tensor `{name}` is missing")))
}

fn expect_dims(
    view: &SplitTensorView<'_>,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<(), CoreError> {
    let dims = view.dims();
    if dims != [cols as u64, rows as u64] {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name}` dims {dims:?}, expected [{cols}, {rows}] (ne0, ne1)"
        )));
    }
    Ok(())
}

fn expect_allowed(ty: TensorType, name: &str, allowed: &[TensorType]) -> Result<(), CoreError> {
    if !allowed.contains(&ty) {
        return Err(CoreError::Unsupported(format!(
            "qwen4 tensor `{name}` has type {}, expected one of {:?}",
            ty.name(),
            allowed.iter().map(|t| t.name()).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

fn linear_from_view<'a>(
    view: SplitTensorView<'a>,
    name: &str,
    rows: usize,
    cols: usize,
    allowed: &[TensorType],
) -> Result<Qwen4LinearWeight<'a>, CoreError> {
    expect_dims(&view, name, cols, rows)?;
    let ty = view.ty();
    expect_allowed(ty, name, allowed)?;
    let tv = view.local_view();
    if ty == TensorType::F32 {
        let data = tv.as_f32().map_err(CoreError::Tensor)?;
        Ok(Qwen4LinearWeight::F32(data))
    } else {
        Qwen4LinearWeight::from_quant(ty, tv.data(), rows, cols)
            .map_err(|e| CoreError::Config(format!("qwen4 tensor `{name}`: {e}")))
    }
}

fn linear_from_raw<'a>(
    ty: TensorType,
    data: &'a [u8],
    name: &str,
    rows: usize,
    cols: usize,
    allowed: &[TensorType],
) -> Result<Qwen4LinearWeight<'a>, CoreError> {
    expect_allowed(ty, name, allowed)?;
    if ty == TensorType::F32 {
        return Err(CoreError::Unsupported(format!(
            "qwen4 tensor `{name}`: split F32 linear views are not supported"
        )));
    }
    Qwen4LinearWeight::from_quant(ty, data, rows, cols)
        .map_err(|e| CoreError::Config(format!("qwen4 tensor `{name}`: {e}")))
}

/// Resolve a two-dimensional tensor and split it into two output-major
/// matrices along the row axis (`first_rows`, remaining rows).
fn split_rows_linear<'a>(
    split: &'a SplitGguf,
    name: &str,
    total_rows: usize,
    cols: usize,
    first_rows: usize,
    allowed: &[TensorType],
) -> Result<(Qwen4LinearWeight<'a>, Qwen4LinearWeight<'a>), CoreError> {
    let view = required_tensor(split, name)?;
    expect_dims(&view, name, cols, total_rows)?;
    let ty = view.ty();
    expect_allowed(ty, name, allowed)?;
    if ty == TensorType::F32 {
        return Err(CoreError::Unsupported(format!(
            "qwen4 tensor `{name}`: split F32 linear views are not supported"
        )));
    }
    let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
        CoreError::Config(format!(
            "qwen4 tensor `{name}` cols {cols} are incompatible with {}",
            ty.name()
        ))
    })?;
    let total_bytes = row_bytes
        .checked_mul(total_rows)
        .ok_or_else(|| CoreError::Config(format!("qwen4 tensor `{name}` byte size overflow")))?;
    let first_bytes = row_bytes
        .checked_mul(first_rows)
        .ok_or_else(|| CoreError::Config(format!("qwen4 tensor `{name}` byte split overflow")))?;
    let second_rows = total_rows - first_rows;
    let data = view.local_view().data();
    if data.len() != total_bytes {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name}` byte length {} != expected {total_bytes}",
            data.len()
        )));
    }
    let first = linear_from_raw(ty, &data[..first_bytes], name, first_rows, cols, allowed)?;
    let second = linear_from_raw(ty, &data[first_bytes..], name, second_rows, cols, allowed)?;
    Ok((first, second))
}

fn f32_slice<'a>(split: &'a SplitGguf, name: &str, len: usize) -> Result<&'a [f32], CoreError> {
    let view = required_tensor(split, name)?;
    if view.ty() != TensorType::F32 {
        return Err(CoreError::Unsupported(format!(
            "qwen4 tensor `{name}` has type {}, expected F32",
            view.ty().name()
        )));
    }
    let data = view.local_view().as_f32().map_err(CoreError::Tensor)?;
    if data.len() != len {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name}` length {} != expected {len}",
            data.len()
        )));
    }
    Ok(data)
}

/// Read a GGUF-stored zero-centred RMSNorm gain (`converter wrote 1 + w`) and
/// restore the kernels' zero-centred parameter (`w = gain - 1`).
fn zero_centered_norm(split: &SplitGguf, name: &str, len: usize) -> Result<Vec<f32>, CoreError> {
    let gain = f32_slice(split, name, len)?;
    Ok(gain.iter().map(|&v| v - 1.0).collect())
}

fn build_hc<'a>(
    split: &'a SplitGguf,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    hc_dim: usize,
    low_rank: usize,
    hc_count: usize,
    inject: bool,
) -> Result<StoredHc<'a>, CoreError> {
    let norm = zero_centered_norm(split, norm_name, hc_dim)?;
    let (down, inject_w) = if inject {
        let (down, inject_w) = split_rows_linear(
            split,
            down_name,
            low_rank + hc_count,
            hc_dim,
            low_rank,
            Q8_OR_BF16,
        )?;
        (down, Some(inject_w))
    } else {
        (
            linear_from_view(
                required_tensor(split, down_name)?,
                down_name,
                low_rank,
                hc_dim,
                BF16,
            )?,
            None,
        )
    };
    let allowed_up = if inject { Q8_OR_BF16 } else { BF16 };
    let up = linear_from_view(
        required_tensor(split, up_name)?,
        up_name,
        hc_dim,
        low_rank,
        allowed_up,
    )?;
    Ok(StoredHc {
        norm,
        down,
        up,
        inject: inject_w,
    })
}

fn build_gdn<'a>(
    split: &'a SplitGguf,
    layer: usize,
    cfg: &Qwen4Config,
) -> Result<StoredGdn<'a>, CoreError> {
    let p = format!("blk.{layer}.");
    let h = cfg.n_embd;
    let vh = cfg.linear_value_heads;
    let conv_dim = cfg.conv_dim;
    let value_dim = cfg.value_dim;
    let qkv_name = format!("{p}attn_qkv_gate.weight");
    let (in_proj_qkv, in_proj_z) =
        split_rows_linear(split, &qkv_name, conv_dim + value_dim, h, conv_dim, Q8)?;
    let beta_alpha_name = format!("{p}ssm_beta_alpha.weight");
    let (in_proj_b, in_proj_a) = split_rows_linear(split, &beta_alpha_name, 2 * vh, h, vh, BF16)?;
    let conv1d = f32_slice(
        split,
        &format!("{p}ssm_conv1d.weight"),
        conv_dim * cfg.linear_conv_kernel,
    )?;
    let dt_bias = f32_slice(split, &format!("{p}ssm_dt.bias"), vh)?;
    let a_log = f32_slice(split, &format!("{p}ssm_a"), vh)?;
    // Gated DeltaNet norm is a direct gain (converter does not add 1).
    let norm_weight = f32_slice(
        split,
        &format!("{p}ssm_norm.weight"),
        cfg.linear_value_head_dim,
    )?;
    let out_name = format!("{p}ssm_out.weight");
    let out_proj = linear_from_view(
        required_tensor(split, &out_name)?,
        &out_name,
        h,
        value_dim,
        Q8,
    )?;
    Ok(StoredGdn {
        in_proj_qkv,
        in_proj_z,
        in_proj_b,
        in_proj_a,
        conv1d,
        dt_bias,
        a_log,
        norm_weight,
        out_proj,
    })
}

fn build_qsa<'a>(
    split: &'a SplitGguf,
    layer: usize,
    cfg: &Qwen4Config,
) -> Result<StoredQsa<'a>, CoreError> {
    let p = format!("blk.{layer}.");
    let h = cfg.n_embd;
    let d = cfg.head_dim;
    let idxd = cfg.indexer_head_dim;
    let name_q = format!("{p}attn_q.weight");
    let name_k = format!("{p}attn_k.weight");
    let name_v = format!("{p}attn_v.weight");
    let name_o = format!("{p}attn_output.weight");
    let name_iq = format!("{p}indexer.q_proj.weight");
    let name_ik = format!("{p}indexer.k_proj.weight");
    Ok(StoredQsa {
        q_proj: linear_from_view(
            required_tensor(split, &name_q)?,
            &name_q,
            2 * cfg.q_dim,
            h,
            Q8,
        )?,
        k_proj: linear_from_view(required_tensor(split, &name_k)?, &name_k, cfg.kv_dim, h, Q8)?,
        v_proj: linear_from_view(required_tensor(split, &name_v)?, &name_v, cfg.kv_dim, h, Q8)?,
        o_proj: linear_from_view(required_tensor(split, &name_o)?, &name_o, h, cfg.q_dim, Q8)?,
        q_norm: zero_centered_norm(split, &format!("{p}attn_q_norm.weight"), d)?,
        k_norm: zero_centered_norm(split, &format!("{p}attn_k_norm.weight"), d)?,
        indexer_q_proj: linear_from_view(
            required_tensor(split, &name_iq)?,
            &name_iq,
            cfg.indexer_heads * idxd,
            h,
            BF16,
        )?,
        indexer_k_proj: linear_from_view(
            required_tensor(split, &name_ik)?,
            &name_ik,
            cfg.indexer_kv_heads * idxd,
            h,
            BF16,
        )?,
        indexer_q_norm: zero_centered_norm(split, &format!("{p}indexer.q_norm.weight"), idxd)?,
        indexer_k_norm: zero_centered_norm(split, &format!("{p}indexer.k_norm.weight"), idxd)?,
    })
}

fn build_moe<'a>(
    split: &'a SplitGguf,
    layer: usize,
    cfg: &Qwen4Config,
) -> Result<(StoredMoe<'a>, Qwen4QuantExperts<'a>), CoreError> {
    let p = format!("blk.{layer}.");
    let h = cfg.n_embd;
    let name_router = format!("{p}ffn_gate_inp.weight");
    let name_sg = format!("{p}ffn_gate_shexp.weight");
    let name_su = format!("{p}ffn_up_shexp.weight");
    let name_sd = format!("{p}ffn_down_shexp.weight");
    let name_gi = format!("{p}ffn_gate_inp_shexp.weight");
    let moe = StoredMoe {
        router: linear_from_view(
            required_tensor(split, &name_router)?,
            &name_router,
            cfg.expert_count,
            h,
            F32,
        )?,
        shared_gate: linear_from_view(
            required_tensor(split, &name_sg)?,
            &name_sg,
            cfg.expert_ff_shexp,
            h,
            Q8,
        )?,
        shared_up: linear_from_view(
            required_tensor(split, &name_su)?,
            &name_su,
            cfg.expert_ff_shexp,
            h,
            Q8,
        )?,
        shared_down: linear_from_view(
            required_tensor(split, &name_sd)?,
            &name_sd,
            h,
            cfg.expert_ff_shexp,
            Q8,
        )?,
        shared_gate_inp: f32_slice(split, &name_gi, h)?,
    };
    let name_gate = format!("{p}ffn_gate_exps.weight");
    let name_up = format!("{p}ffn_up_exps.weight");
    let name_down = format!("{p}ffn_down_exps.weight");
    let gate = required_tensor(split, &name_gate)?;
    let up = required_tensor(split, &name_up)?;
    let down = required_tensor(split, &name_down)?;
    let expected_gate_up_dims = [h as u64, cfg.expert_ff_exp as u64, cfg.expert_count as u64];
    let expected_down_dims = [cfg.expert_ff_exp as u64, h as u64, cfg.expert_count as u64];
    if gate.dims() != expected_gate_up_dims {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name_gate}` dims {:?}, expected {expected_gate_up_dims:?}",
            gate.dims()
        )));
    }
    if up.dims() != expected_gate_up_dims {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name_up}` dims {:?}, expected {expected_gate_up_dims:?}",
            up.dims()
        )));
    }
    if down.dims() != expected_down_dims {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name_down}` dims {:?}, expected {expected_down_dims:?}",
            down.dims()
        )));
    }
    expect_allowed(gate.ty(), &name_gate, Q4K)?;
    expect_allowed(up.ty(), &name_up, Q4K)?;
    expect_allowed(down.ty(), &name_down, Q4K)?;
    let experts = Qwen4QuantExperts::new(
        qwen4_shapes::moe_config(cfg),
        gate.ty(),
        gate.local_view().data(),
        up.ty(),
        up.local_view().data(),
        down.ty(),
        down.local_view().data(),
    )?;
    Ok((moe, experts))
}

fn build_ple<'a>(
    split: &'a SplitGguf,
    layer: usize,
    cfg: &Qwen4Config,
) -> Result<StoredPle<'a>, CoreError> {
    let p = format!("blk.{layer}.");
    let h = cfg.n_embd;
    let hc_dim = cfg.hc_dim;
    let name_key = format!("{p}ple_key.weight");
    let name_value = format!("{p}ple_value.weight");
    let name_conv = format!("{p}ple_conv1d.weight");
    let conv_view = required_tensor(split, &name_conv)?;
    expect_dims(&conv_view, &name_conv, cfg.ple_conv_kernel, hc_dim)?;
    expect_allowed(conv_view.ty(), &name_conv, BF16)?;
    let expected_conv_bytes = hc_dim
        .checked_mul(cfg.ple_conv_kernel)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| {
            CoreError::Config(format!("qwen4 tensor `{name_conv}` byte size overflow"))
        })?;
    let conv_data = conv_view.local_view().data();
    if conv_data.len() != expected_conv_bytes {
        return Err(CoreError::Config(format!(
            "qwen4 tensor `{name_conv}` byte length {} != expected {expected_conv_bytes}",
            conv_data.len()
        )));
    }
    Ok(StoredPle {
        key_proj: linear_from_view(
            required_tensor(split, &name_key)?,
            &name_key,
            hc_dim,
            cfg.ple_embed_dim,
            Q8,
        )?,
        value_proj: linear_from_view(
            required_tensor(split, &name_value)?,
            &name_value,
            h,
            cfg.ple_embed_dim,
            Q8,
        )?,
        norm_key: zero_centered_norm(split, &format!("{p}ple_norm_key.weight"), hc_dim)?,
        norm_query: zero_centered_norm(split, &format!("{p}ple_norm_query.weight"), hc_dim)?,
        norm_conv: zero_centered_norm(split, &format!("{p}ple_norm_conv.weight"), hc_dim)?,
        conv1d: Qwen4VectorWeight::bf16(conv_data)
            .map_err(|e| CoreError::Config(format!("qwen4 tensor `{name_conv}`: {e}")))?,
    })
}

impl<'a> Qwen4SplitWeights<'a> {
    /// Validate the complete Qwen4 layout and bind all tensors from `split`.
    ///
    /// `cfg` must have been parsed from the same shard set (for example with
    /// [`Qwen4Config::from_shards`]). Large tensors stay borrowed; only tiny
    /// norm vectors are adjusted and copied.
    pub fn from_split(cfg: &Qwen4Config, split: &'a SplitGguf) -> Result<Self, CoreError> {
        crate::model::validate_qwen4_layout(cfg, split)?;
        qwen4_shapes::validate_runtime_config(cfg, cfg.n_ctx_train)?;
        let table = Qwen4PleTable::new(split)?;
        if table.head_dim() != cfg.ple_head_dim {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table head_dim {} != config ple_head_dim {}",
                table.head_dim(),
                cfg.ple_head_dim
            )));
        }
        let min_rows = cfg
            .ple_padded_rows
            .max(cfg.ple_vocab_sizes.iter().copied().max().unwrap_or(0));
        if (table.rows() as u64) < min_rows {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table rows {} < required {min_rows}",
                table.rows()
            )));
        }
        let h = cfg.n_embd;
        let token_embd = linear_from_view(
            required_tensor(split, "token_embd.weight")?,
            "token_embd.weight",
            cfg.n_vocab,
            h,
            Q8,
        )?;
        let output = linear_from_view(
            required_tensor(split, "output.weight")?,
            "output.weight",
            cfg.n_vocab,
            h,
            Q8,
        )?;
        let final_hc = build_hc(
            split,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            cfg.hc_dim,
            cfg.hc_lowrank,
            cfg.hc_count,
            false,
        )?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut experts = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let p = format!("blk.{layer}.");
            let attn_hc = build_hc(
                split,
                &format!("{p}hc_attn_norm.weight"),
                &format!("{p}hc_attn_down_inject.weight"),
                &format!("{p}hc_attn_up.weight"),
                cfg.hc_dim,
                cfg.hc_lowrank,
                cfg.hc_count,
                true,
            )?;
            let mlp_hc = build_hc(
                split,
                &format!("{p}hc_ffn_norm.weight"),
                &format!("{p}hc_ffn_down_inject.weight"),
                &format!("{p}hc_ffn_up.weight"),
                cfg.hc_dim,
                cfg.hc_lowrank,
                cfg.hc_count,
                true,
            )?;
            let attention = if cfg.recurrent_layers[layer] {
                StoredAttention::Linear(build_gdn(split, layer, cfg)?)
            } else {
                StoredAttention::Full(build_qsa(split, layer, cfg)?)
            };
            let (moe, expert_bank) = build_moe(split, layer, cfg)?;
            experts.push(expert_bank);
            let ple = if cfg.ple_layers.contains(&layer) {
                Some(build_ple(split, layer, cfg)?)
            } else {
                None
            };
            layers.push(StoredLayer {
                attention,
                attn_hc,
                mlp_hc,
                moe,
                ple,
            });
        }
        Ok(Self {
            token_embd,
            output,
            final_hc,
            layers,
            experts,
            table,
        })
    }

    /// Build a validated [`Qwen4Model`] borrowing these bound weights/table and
    /// run `f` with it. The temporary layer-view list is small and allocated
    /// once per call; forward/sampling inside `f` performs no heap allocation.
    pub fn with_model<'m, R>(
        &'m self,
        cfg: &'m Qwen4Config,
        f: impl FnOnce(&Qwen4Model<'m>) -> R,
    ) -> Result<R, CoreError>
    where
        'a: 'm,
    {
        let layer_views: Vec<Qwen4LayerWeights<'m>> = (0..self.layers.len())
            .map(|i| self.layers[i].view(&self.experts[i]))
            .collect();
        let weights = Qwen4Weights {
            token_embd: self.token_embd,
            output: self.output,
            final_hc: self.final_hc.view(),
            layers: layer_views,
        };
        let model = Qwen4Model::new(cfg, weights, &self.table)?;
        Ok(f(&model))
    }

    /// Borrow the streaming IQ4_NL PLE table reader (diagnostic row counters).
    pub fn table(&self) -> &Qwen4PleTable<'a> {
        &self.table
    }

    /// Number of completed routed-expert evaluations for `(layer, expert)`.
    pub fn expert_calls(&self, layer: usize, expert: usize) -> u64 {
        self.experts
            .get(layer)
            .map_or(0, |bank| bank.expert_calls(expert))
    }

    /// Total routed-expert evaluations for all experts in `layer`.
    pub fn total_expert_calls(&self, layer: usize) -> u64 {
        self.experts
            .get(layer)
            .map_or(0, |bank| bank.total_expert_calls())
    }
}
