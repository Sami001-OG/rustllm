//! Tiny complete Qwen4 hybrid model wiring (I01, opt-in `qwen4` feature).
//!
//! Composes the already-verified FP32 block kernels and the Q11 hybrid
//! sequence state/workspaces:
//! token embedding -> repeated hyper streams -> per-layer [PLE inject] ->
//! attention HC prepare -> GDN or QSA attention -> HC join -> MLP HC prepare ->
//! routed/shared MoE -> HC join -> final HC mixer -> lm_head logits.
//!
//! Weights are borrowed FP32 views (synthetic/tiny complete model scope for
//! I01); real Q4_K_M mixed-quant weight wrapping and CLI generation remain
//! later integration work. Forward allocates nothing after model/state/scratch
//! construction and supports split prefill + incremental decode through the
//! Q11 runtime state.

use crate::config::Qwen4Config;
use crate::engine::Qwen4RuntimeState;
use crate::error::CoreError;
use crate::qwen4_shapes;
use crate::scratch::Qwen4Scratch;
use rustllm_kernels::gdn::{gdn_block_forward, GdnBlockWeights};
use rustllm_kernels::qwen4_hc::{
    qwen4_hc_final_mix, qwen4_hc_join_in_place, qwen4_hc_prepare, Qwen4HcWeights,
};
use rustllm_kernels::qwen4_linear::Qwen4LinearWeight;
use rustllm_kernels::qwen4_moe::{qwen4_moe_forward, Qwen4MoeExpertSource, Qwen4MoeWeights};
use rustllm_kernels::qwen4_ple::{qwen4_ple_forward, PleBlockWeights, PleConfig, PleRowSource};
use rustllm_kernels::qwen4_qsa::{qsa_block_forward, QsaBlockWeights};
use rustllm_kernels::{ComputeContext, KernelBackend, QuantScratch};
use std::cell::RefCell;

/// Optional per-layer observer invoked as `(layer_idx, start_position,
/// hyper_streams_chunk)` after each decoder layer.
pub type Qwen4LayerObserver<'o> = dyn FnMut(usize, usize, &[f32]) + 'o;

/// Attention weights for one Qwen4 decoder layer (dense FP32 or zero-copy
/// quantized kernel views).
#[derive(Clone, Copy)]
pub enum Qwen4AttentionWeights<'a> {
    Linear(GdnBlockWeights<'a>),
    Full(QsaBlockWeights<'a>),
}

/// Complete per-layer weights for one Qwen4 decoder layer. Hyper-connection
/// weights for both mixers include `block_inject`; PLE weights are present iff
/// the layer is listed in `Qwen4Config::ple_layers`.
#[derive(Clone, Copy)]
pub struct Qwen4LayerWeights<'a> {
    pub attention: Qwen4AttentionWeights<'a>,
    pub attn_hc: Qwen4HcWeights<'a>,
    pub mlp_hc: Qwen4HcWeights<'a>,
    pub moe: Qwen4MoeWeights<'a>,
    pub experts: &'a dyn Qwen4MoeExpertSource,
    pub ple: Option<PleBlockWeights<'a>>,
}

/// Complete tiny Qwen4 model weights in FP32, output-major HF/GGUF orientation
/// (`token_embd`/`output` are `[vocab, hidden]`). `final_hc` is the
/// `hyper_connection_mixer` weight set with `block_inject = None`.
pub struct Qwen4Weights<'a> {
    pub token_embd: Qwen4LinearWeight<'a>,
    pub output: Qwen4LinearWeight<'a>,
    pub final_hc: Qwen4HcWeights<'a>,
    pub layers: Vec<Qwen4LayerWeights<'a>>,
}

/// Validated tiny Qwen4 model bound to its config, weights and PLE table.
pub struct Qwen4Model<'a> {
    cfg: &'a Qwen4Config,
    ple_cfg: PleConfig,
    weights: Qwen4Weights<'a>,
    table: &'a dyn PleRowSource,
    output_ctx: ComputeContext,
    output_quant: RefCell<QuantScratch>,
}

fn expect_len(name: &str, slice: &[f32], expected: usize) -> Result<(), CoreError> {
    if slice.len() != expected {
        return Err(CoreError::Config(format!(
            "qwen4 model weight `{name}` length {} != expected {expected}",
            slice.len()
        )));
    }
    Ok(())
}

fn expect_linear_shape(
    name: &str,
    weight: &Qwen4LinearWeight<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), CoreError> {
    if !weight.is_shape(rows, cols) {
        return Err(CoreError::Config(format!(
            "qwen4 model weight `{name}` shape does not match expected [{rows}, {cols}]"
        )));
    }
    Ok(())
}

fn validate_hc_weights(
    name: &str,
    w: &Qwen4HcWeights<'_>,
    cfg: &Qwen4Config,
    require_inject: bool,
) -> Result<(), CoreError> {
    let hc_dim = cfg.hc_dim;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    expect_len(&format!("{name}.hc_norm"), w.hc_norm, hc_dim)?;
    expect_linear_shape(&format!("{name}.down"), &w.down, lr, hc_dim)?;
    expect_linear_shape(&format!("{name}.up"), &w.up, hc_dim, lr)?;
    match (require_inject, w.block_inject) {
        (true, Some(inject)) => {
            expect_linear_shape(&format!("{name}.block_inject"), &inject, hc, hc_dim)?
        }
        (true, None) => {
            return Err(CoreError::Config(format!(
                "qwen4 model `{name}` requires block_inject weights"
            )))
        }
        (false, Some(_)) => {
            return Err(CoreError::Config(format!(
                "qwen4 model `{name}` final mixer must not carry block_inject weights"
            )))
        }
        (false, None) => {}
    }
    Ok(())
}

impl<'a> Qwen4Model<'a> {
    /// Build and validate a tiny complete FP32 Qwen4 model. All weight shapes
    /// are checked before any state/forward use; mismatches return
    /// `CoreError::Config` instead of panicking in a later kernel.
    pub fn new(
        cfg: &'a Qwen4Config,
        weights: Qwen4Weights<'a>,
        table: &'a dyn PleRowSource,
    ) -> Result<Self, CoreError> {
        qwen4_shapes::validate_runtime_config(cfg, cfg.n_ctx_train)?;
        let h = cfg.n_embd;
        let hc_dim = cfg.hc_dim;
        let vocab = cfg.n_vocab;
        expect_linear_shape("token_embd.weight", &weights.token_embd, vocab, h)?;
        expect_linear_shape("output.weight", &weights.output, vocab, h)?;
        validate_hc_weights("hyper_connection_mixer", &weights.final_hc, cfg, false)?;
        if weights.layers.len() != cfg.n_layers {
            return Err(CoreError::Config(format!(
                "qwen4 model layer count {} != config {}",
                weights.layers.len(),
                cfg.n_layers
            )));
        }
        if table.head_dim() != cfg.ple_head_dim {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table head_dim {} != config ple_head_dim {}",
                table.head_dim(),
                cfg.ple_head_dim
            )));
        }
        let min_rows = cfg.ple_padded_rows.max(
            cfg.ple_vocab_sizes
                .iter()
                .copied()
                .max()
                .unwrap_or(0),
        );
        if (table.row_count() as u64) < min_rows {
            return Err(CoreError::Config(format!(
                "qwen4 PLE table rows {} < required {min_rows}",
                table.row_count()
            )));
        }
        let ple_cfg = PleConfig {
            hidden_size: h,
            hc_count: cfg.hc_count,
            ple_embed_dim: cfg.ple_embed_dim,
            conv_kernel: cfg.ple_conv_kernel,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_token_id: cfg.ple_eos_token_id as u32,
            rms_eps: cfg.rms_eps,
            layer_multipliers: cfg.ple_multipliers.clone(),
            head_offsets: cfg.ple_offsets.clone(),
            head_vocab_sizes: cfg.ple_vocab_sizes.clone(),
        };
        ple_cfg.validate();
        let moe_cfg = qwen4_shapes::moe_config(cfg);
        for (layer_idx, lw) in weights.layers.iter().enumerate() {
            validate_hc_weights(&format!("layers[{layer_idx}].attn_hc"), &lw.attn_hc, cfg, true)?;
            validate_hc_weights(&format!("layers[{layer_idx}].mlp_hc"), &lw.mlp_hc, cfg, true)?;
            let is_linear = cfg.recurrent_layers[layer_idx];
            match (&lw.attention, is_linear) {
                (Qwen4AttentionWeights::Linear(w), true) => {
                    expect_linear_shape(&format!("layers[{layer_idx}].in_proj_qkv"), &w.in_proj_qkv, cfg.conv_dim, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].in_proj_z"), &w.in_proj_z, cfg.value_dim, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].in_proj_b"), &w.in_proj_b, cfg.linear_value_heads, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].in_proj_a"), &w.in_proj_a, cfg.linear_value_heads, h)?;
                    expect_len(&format!("layers[{layer_idx}].conv1d"), w.conv1d, cfg.conv_dim * cfg.linear_conv_kernel)?;
                    expect_len(&format!("layers[{layer_idx}].dt_bias"), w.dt_bias, cfg.linear_value_heads)?;
                    expect_len(&format!("layers[{layer_idx}].a_log"), w.a_log, cfg.linear_value_heads)?;
                    expect_len(&format!("layers[{layer_idx}].norm_weight"), w.norm_weight, cfg.linear_value_head_dim)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].out_proj"), &w.out_proj, h, cfg.value_dim)?;
                }
                (Qwen4AttentionWeights::Full(w), false) => {
                    expect_linear_shape(&format!("layers[{layer_idx}].q_proj"), &w.q_proj, 2 * cfg.q_dim, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].k_proj"), &w.k_proj, cfg.kv_dim, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].v_proj"), &w.v_proj, cfg.kv_dim, h)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].o_proj"), &w.o_proj, h, cfg.q_dim)?;
                    expect_len(&format!("layers[{layer_idx}].q_norm"), w.q_norm, cfg.head_dim)?;
                    expect_len(&format!("layers[{layer_idx}].k_norm"), w.k_norm, cfg.head_dim)?;
                    expect_linear_shape(
                        &format!("layers[{layer_idx}].indexer_q_proj"),
                        &w.indexer_q_proj,
                        cfg.indexer_heads * cfg.indexer_head_dim,
                        h,
                    )?;
                    expect_linear_shape(
                        &format!("layers[{layer_idx}].indexer_k_proj"),
                        &w.indexer_k_proj,
                        cfg.indexer_kv_heads * cfg.indexer_head_dim,
                        h,
                    )?;
                    expect_len(&format!("layers[{layer_idx}].indexer_q_norm"), w.indexer_q_norm, cfg.indexer_head_dim)?;
                    expect_len(&format!("layers[{layer_idx}].indexer_k_norm"), w.indexer_k_norm, cfg.indexer_head_dim)?;
                }
                _ => {
                    return Err(CoreError::Config(format!(
                        "qwen4 layer {layer_idx} attention weight type does not match recurrent_layers={is_linear}"
                    )))
                }
            }
            expect_linear_shape(&format!("layers[{layer_idx}].router"), &lw.moe.router, cfg.expert_count, h)?;
            expect_linear_shape(&format!("layers[{layer_idx}].shared_gate"), &lw.moe.shared_gate, cfg.expert_ff_shexp, h)?;
            expect_linear_shape(&format!("layers[{layer_idx}].shared_up"), &lw.moe.shared_up, cfg.expert_ff_shexp, h)?;
            expect_linear_shape(&format!("layers[{layer_idx}].shared_down"), &lw.moe.shared_down, h, cfg.expert_ff_shexp)?;
            expect_len(&format!("layers[{layer_idx}].shared_gate_inp"), lw.moe.shared_gate_inp, h)?;
            if !lw.experts.validate(moe_cfg) {
                return Err(CoreError::Config(format!(
                    "qwen4 layer {layer_idx} routed expert weights are invalid"
                )));
            }
            let needs_ple = cfg.ple_layers.contains(&layer_idx);
            match (&lw.ple, needs_ple) {
                (Some(p), true) => {
                    expect_linear_shape(&format!("layers[{layer_idx}].ple_key_proj"), &p.key_proj, hc_dim, cfg.ple_embed_dim)?;
                    expect_linear_shape(&format!("layers[{layer_idx}].ple_value_proj"), &p.value_proj, h, cfg.ple_embed_dim)?;
                    expect_len(&format!("layers[{layer_idx}].ple_norm_key"), p.norm_key, hc_dim)?;
                    expect_len(&format!("layers[{layer_idx}].ple_norm_query"), p.norm_query, hc_dim)?;
                    expect_len(&format!("layers[{layer_idx}].ple_norm_conv"), p.norm_conv, hc_dim)?;
                    if p.conv1d.len() != hc_dim * cfg.ple_conv_kernel {
                        return Err(CoreError::Config(format!(
                            "qwen4 model weight `layers[{layer_idx}].ple_conv1d` length {} != expected {}",
                            p.conv1d.len(),
                            hc_dim * cfg.ple_conv_kernel
                        )));
                    }
                }
                (None, false) => {}
                (Some(_), false) => {
                    return Err(CoreError::Config(format!(
                        "qwen4 layer {layer_idx} has PLE weights but is not listed in ple_layers"
                    )))
                }
                (None, true) => {
                    return Err(CoreError::Config(format!(
                        "qwen4 layer {layer_idx} is listed in ple_layers but has no PLE weights"
                    )))
                }
            }
        }
        let output_ctx =
            ComputeContext::new(KernelBackend::Auto, 1).map_err(CoreError::Kernel)?;
        let output_quant = QuantScratch::try_new(h, 1).map_err(CoreError::Kernel)?;
        Ok(Self {
            cfg,
            ple_cfg,
            weights,
            table,
            output_ctx,
            output_quant: RefCell::new(output_quant),
        })
    }

    pub fn config(&self) -> &'a Qwen4Config {
        self.cfg
    }

    pub fn ple_config(&self) -> &PleConfig {
        &self.ple_cfg
    }

    fn validate_runtime_compatibility(&self, runtime: &Qwen4RuntimeState) -> Result<(), CoreError> {
        let cfg = self.cfg;
        let max_seq = runtime.max_seq();
        if runtime.sequence.layer_count() != cfg.n_layers {
            return Err(CoreError::Format(
                "qwen4 model/runtime layer count mismatch".into(),
            ));
        }
        let qsa_cfg = qwen4_shapes::qsa_config(cfg, max_seq);
        let gdn_shape = qwen4_shapes::gdn_shape(cfg);
        for layer_idx in 0..cfg.n_layers {
            if cfg.recurrent_layers[layer_idx] {
                match runtime.sequence.linear_state(layer_idx) {
                    Some(s) if s.shape() == gdn_shape => {}
                    _ => {
                        return Err(CoreError::Format(format!(
                            "qwen4 model/runtime linear state mismatch at layer {layer_idx}"
                        )))
                    }
                }
            } else {
                match runtime.sequence.full_state(layer_idx) {
                    Some(s) if s.config() == qsa_cfg => {}
                    _ => {
                        return Err(CoreError::Format(format!(
                            "qwen4 model/runtime full-attention state mismatch at layer {layer_idx}"
                        )))
                    }
                }
            }
        }
        if runtime.sequence.ple_layer_count() != cfg.ple_layers.len() {
            return Err(CoreError::Format(
                "qwen4 model/runtime PLE state count mismatch".into(),
            ));
        }
        for (idx, &layer) in cfg.ple_layers.iter().enumerate() {
            if runtime.sequence.ple_layer(idx) != Some(layer) {
                return Err(CoreError::Format(
                    "qwen4 model/runtime PLE layer order mismatch".into(),
                ));
            }
        }
        let scratch = &runtime.scratch;
        if scratch.max_seq != max_seq
            || scratch.gdn.shape() != gdn_shape
            || scratch.qsa.config() != qsa_cfg
            || scratch.ple.shape() != qwen4_shapes::ple_shape(cfg)
            || scratch.hc.config() != qwen4_shapes::hc_config(cfg)
            || scratch.moe.config() != qwen4_shapes::moe_config(cfg)
        {
            return Err(CoreError::Format(
                "qwen4 model/runtime scratch configuration mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Run one chunk of `tokens` through the complete tiny model and write
    /// `[T, n_vocab]` logits into `logits_out`. `layer_observer`, when supplied,
    /// is called after each decoder layer as `(layer_idx, start_position,
    /// hyper_streams_chunk)` with shape `[T, hc_count * hidden_size]`, allowing
    /// per-layer comparison / first-divergent-layer tracking without allocating.
    ///
    /// No heap allocations occur on the success path after construction.
    pub fn forward_chunk(
        &self,
        runtime: &mut Qwen4RuntimeState,
        tokens: &[u32],
        logits_out: &mut [f32],
        mut layer_observer: Option<&mut Qwen4LayerObserver<'_>>,
    ) -> Result<(), CoreError> {
        let cfg = self.cfg;
        let n = tokens.len();
        let h = cfg.n_embd;
        let hc_count = cfg.hc_count;
        let hc_dim = cfg.hc_dim;
        let vocab = cfg.n_vocab;
        if n == 0 {
            if !logits_out.is_empty() {
                return Err(CoreError::Format(
                    "qwen4 empty chunk requires an empty logits buffer".into(),
                ));
            }
            return Ok(());
        }
        if logits_out.len() != n * vocab {
            return Err(CoreError::Format(format!(
                "qwen4 logits buffer length {} != tokens*vocab {}",
                logits_out.len(),
                n * vocab
            )));
        }
        for &tok in tokens {
            if tok as usize >= vocab {
                return Err(CoreError::InvalidToken { token: tok, vocab });
            }
        }
        self.validate_runtime_compatibility(runtime)?;
        let start = runtime.begin_chunk(n)?;
        let Qwen4RuntimeState { sequence, scratch } = runtime;
        let Qwen4Scratch {
            gdn,
            qsa,
            ple,
            hc,
            moe,
            hyper,
            ple_out,
            mixed,
            block_out,
            injection,
            ..
        } = scratch;
        for (t, &tok) in tokens.iter().enumerate() {
            let row = &mut block_out[t * h..(t + 1) * h];
            self.weights
                .token_embd
                .row_into(tok as usize, row)
                .map_err(|e| CoreError::Format(format!("qwen4 token embedding row failed: {e}")))?;
            for stream in 0..hc_count {
                let off = (t * hc_count + stream) * h;
                hyper[off..off + h].copy_from_slice(row);
            }
        }
        let hc_cfg = qwen4_shapes::hc_config(cfg);
        let moe_cfg = qwen4_shapes::moe_config(cfg);
        for layer_idx in 0..cfg.n_layers {
            let lw = &self.weights.layers[layer_idx];
            if let Some(ple_w) = &lw.ple {
                let state = sequence
                    .ple_state_for_layer_mut(layer_idx)
                    .ok_or_else(|| CoreError::Format("qwen4 missing PLE state".into()))?;
                let _ = qwen4_ple_forward(
                    &self.ple_cfg,
                    ple_w,
                    ple,
                    state,
                    self.table,
                    &hyper[..n * hc_dim],
                    tokens,
                    &mut ple_out[..n * hc_dim],
                );
                for i in 0..n * hc_dim {
                    hyper[i] += ple_out[i];
                }
            }
            qwen4_hc_prepare(
                hc_cfg,
                &lw.attn_hc,
                hc,
                &hyper[..n * hc_dim],
                &mut mixed[..n * h],
                Some(&mut injection[..n * hc_count]),
                None,
            );
            match &lw.attention {
                Qwen4AttentionWeights::Linear(w) => {
                    let state = sequence
                        .linear_state_mut(layer_idx)
                        .ok_or_else(|| CoreError::Format("qwen4 missing linear state".into()))?;
                    let _ = gdn_block_forward(
                        state,
                        gdn,
                        w,
                        &mixed[..n * h],
                        &mut block_out[..n * h],
                    );
                }
                Qwen4AttentionWeights::Full(w) => {
                    let state = sequence
                        .full_state_mut(layer_idx)
                        .ok_or_else(|| CoreError::Format("qwen4 missing full-attention state".into()))?;
                    let _ = qsa_block_forward(
                        state,
                        qsa,
                        w,
                        &mixed[..n * h],
                        &mut block_out[..n * h],
                    );
                }
            }
            qwen4_hc_join_in_place(
                hc_cfg,
                &mut hyper[..n * hc_dim],
                &block_out[..n * h],
                &injection[..n * hc_count],
            );
            qwen4_hc_prepare(
                hc_cfg,
                &lw.mlp_hc,
                hc,
                &hyper[..n * hc_dim],
                &mut mixed[..n * h],
                Some(&mut injection[..n * hc_count]),
                None,
            );
            let _ = qwen4_moe_forward(
                moe_cfg,
                &lw.moe,
                lw.experts,
                moe,
                &mixed[..n * h],
                &mut block_out[..n * h],
            );
            qwen4_hc_join_in_place(
                hc_cfg,
                &mut hyper[..n * hc_dim],
                &block_out[..n * h],
                &injection[..n * hc_count],
            );
            if let Some(observer) = layer_observer.as_deref_mut() {
                observer(layer_idx, start, &hyper[..n * hc_dim]);
            }
        }
        qwen4_hc_final_mix(
            hc_cfg,
            &self.weights.final_hc,
            hc,
            &hyper[..n * hc_dim],
            &mut mixed[..n * h],
        );
        {
            let mut output_quant = self.output_quant.borrow_mut();
            for t in 0..n {
                let x = &mixed[t * h..(t + 1) * h];
                let out = &mut logits_out[t * vocab..(t + 1) * vocab];
                self.weights
                    .output
                    .matvec(&self.output_ctx, x, out, &mut output_quant)
                    .map_err(|e| CoreError::Format(format!("qwen4 output projection failed: {e}")))?;
            }
        }
        runtime.finish_chunk(n)?;
        Ok(())
    }
}
