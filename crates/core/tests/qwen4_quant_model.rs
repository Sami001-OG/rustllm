#![cfg(feature = "qwen4")]
//! Mixed-quant Qwen4 split-GGUF binding tests: validate the synthetic
//! Q4_K/Q8_0/BF16/F32/IQ4_NL split fixture, compare the bound quantized model
//! against the equivalent fully dequantized FP32 model within a predeclared
//! tolerance, check split prefill/incremental/reset behavior, selected-expert
//! streaming and error cases.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_quant_model

mod common;

use common::qwen4::MemoryTable;
use common::qwen4_quant::{
    dense_bytes, write_mutated_fixture, write_quant_fixture, FIXTURE_PREFIX, FIXTURE_TOKENS,
};
use rustllm_core::{
    validate_qwen4_layout, AlignmentPolicy, CoreError, GgufError, Qwen4AttentionWeights,
    Qwen4Config, Qwen4LayerWeights, Qwen4Model, Qwen4QuantExperts, Qwen4RuntimeState,
    Qwen4SplitWeights, Qwen4Weights, SplitGguf, TensorType,
};
use rustllm_kernels::dequantize_raw;
use rustllm_kernels::gdn::GdnBlockWeights;
use rustllm_kernels::qwen4_hc::Qwen4HcWeights;
use rustllm_kernels::qwen4_moe::{
    Qwen4MoeConfig, Qwen4MoeExpertSource, Qwen4MoeWeights, StackedExpertWeights,
};
use rustllm_kernels::qwen4_ple::PleBlockWeights;
use rustllm_kernels::qwen4_qsa::QsaBlockWeights;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Predeclared mixed-quant tolerance for the synthetic fixture: quantized
/// matvec kernels (Q8_0/Q4_K activation quantization, BF16 dequant fallback)
/// versus an FP32 model built from the exact dequantized tensor values.
const QUANT_MAX_ABS: f32 = 0.035;
const QUANT_COS_MIN: f64 = 0.9997;
/// Wrapper-only tolerance (both runs use the same quantized weights).
const SPLIT_MAX_ABS: f32 = 1e-4;
const SPLIT_COS_MIN: f64 = 0.99999;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustllm_qwen4_quant_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn check(label: &str, got: &[f32], want: &[f32], atol: f32, cos_min: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let ma = max_abs(got, want);
    let c = cosine(got, want);
    assert!(
        ma <= atol && c >= cos_min,
        "{label}: max_abs={ma:e} (limit {atol:e}), cosine={c:.7} (min {cos_min})"
    );
}

fn greedy(logits: &[f32], vocab: usize) -> Vec<u32> {
    logits
        .chunks_exact(vocab)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.partial_cmp(b).unwrap().then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i as u32)
                .unwrap()
        })
        .collect()
}

fn run_recorded(
    model: &Qwen4Model<'_>,
    runtime: &mut Qwen4RuntimeState,
    tokens: &[u32],
    logits_out: &mut [f32],
    trace: &mut [f32],
    total_tokens: usize,
) {
    let cfg = model.config();
    let hc_dim = cfg.hc_dim;
    let vocab = cfg.n_vocab;
    assert_eq!(logits_out.len(), tokens.len() * vocab);
    let mut observer = |layer: usize, start: usize, hyper: &[f32]| {
        let dst = layer * total_tokens * hc_dim + start * hc_dim;
        trace[dst..dst + hyper.len()].copy_from_slice(hyper);
    };
    model
        .forward_chunk(runtime, tokens, logits_out, Some(&mut observer))
        .unwrap();
}

// ---------------------------------------------------------------------------
// Equivalent FP32 model: every GGUF tensor is dequantized once and split with
// the same documented tensor mapping, then run through the dense FP32 path.
// (Norm tensors are read as stored gain - 1, matching the kernel convention.)
// ---------------------------------------------------------------------------

fn deq_all(split: &SplitGguf, name: &str) -> Vec<f32> {
    let view = split
        .tensor(name)
        .unwrap_or_else(|| panic!("missing `{name}`"));
    let n: usize = view.dims().iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    dequantize_raw(view.ty(), view.data(), &mut out)
        .unwrap_or_else(|e| panic!("dequantize `{name}`: {e}"));
    out
}

fn folded_norm(split: &SplitGguf, name: &str) -> Vec<f32> {
    deq_all(split, name).into_iter().map(|v| v - 1.0).collect()
}

fn split_rows(data: &[f32], cols: usize, first_rows: usize) -> (Vec<f32>, Vec<f32>) {
    let split = first_rows * cols;
    (data[..split].to_vec(), data[split..].to_vec())
}

struct ExpectedHc {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

impl ExpectedHc {
    fn view(&self, with_inject: bool) -> Qwen4HcWeights<'_> {
        Qwen4HcWeights {
            hc_norm: &self.norm,
            down: (&self.down[..]).into(),
            up: (&self.up[..]).into(),
            block_inject: with_inject.then_some((&self.inject[..]).into()),
        }
    }
}

struct ExpectedGdn {
    qkv: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    norm_weight: Vec<f32>,
    out_proj: Vec<f32>,
}

impl ExpectedGdn {
    fn view(&self) -> GdnBlockWeights<'_> {
        GdnBlockWeights {
            in_proj_qkv: (&self.qkv[..]).into(),
            in_proj_z: (&self.z[..]).into(),
            in_proj_b: (&self.b[..]).into(),
            in_proj_a: (&self.a[..]).into(),
            conv1d: &self.conv1d,
            dt_bias: &self.dt_bias,
            a_log: &self.a_log,
            norm_weight: &self.norm_weight,
            out_proj: (&self.out_proj[..]).into(),
        }
    }
}

struct ExpectedQsa {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_q_proj: Vec<f32>,
    indexer_k_proj: Vec<f32>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
}

impl ExpectedQsa {
    fn view(&self) -> QsaBlockWeights<'_> {
        QsaBlockWeights {
            q_proj: (&self.q_proj[..]).into(),
            k_proj: (&self.k_proj[..]).into(),
            v_proj: (&self.v_proj[..]).into(),
            o_proj: (&self.o_proj[..]).into(),
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            indexer_q_proj: (&self.indexer_q_proj[..]).into(),
            indexer_k_proj: (&self.indexer_k_proj[..]).into(),
            indexer_q_norm: &self.indexer_q_norm,
            indexer_k_norm: &self.indexer_k_norm,
        }
    }
}

struct ExpectedMoe {
    router: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    shared_gate_inp: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

impl ExpectedMoe {
    fn view_moe(&self) -> Qwen4MoeWeights<'_> {
        Qwen4MoeWeights {
            router: (&self.router[..]).into(),
            shared_gate: (&self.shared_gate[..]).into(),
            shared_up: (&self.shared_up[..]).into(),
            shared_down: (&self.shared_down[..]).into(),
            shared_gate_inp: &self.shared_gate_inp,
        }
    }
}

impl Qwen4MoeExpertSource for ExpectedMoe {
    fn validate(&self, config: Qwen4MoeConfig) -> bool {
        StackedExpertWeights {
            gate_up: &self.gate_up,
            down: &self.down,
        }
        .validate(config)
    }

    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        StackedExpertWeights {
            gate_up: &self.gate_up,
            down: &self.down,
        }
        .expert_ffn(expert, x, gate_scratch, up_scratch, out)
    }
}

struct ExpectedPle {
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

impl ExpectedPle {
    fn view(&self) -> PleBlockWeights<'_> {
        PleBlockWeights {
            key_proj: (&self.key_proj[..]).into(),
            value_proj: (&self.value_proj[..]).into(),
            norm_key: &self.norm_key,
            norm_query: &self.norm_query,
            norm_conv: &self.norm_conv,
            conv1d: (&self.conv1d[..]).into(),
        }
    }
}

struct ExpectedLayer {
    attn_hc: ExpectedHc,
    mlp_hc: ExpectedHc,
    gdn: Option<ExpectedGdn>,
    qsa: Option<ExpectedQsa>,
    moe: ExpectedMoe,
    ple: Option<ExpectedPle>,
}

impl ExpectedLayer {
    fn view(&self) -> Qwen4LayerWeights<'_> {
        let attention = if let Some(g) = &self.gdn {
            Qwen4AttentionWeights::Linear(g.view())
        } else {
            Qwen4AttentionWeights::Full(self.qsa.as_ref().unwrap().view())
        };
        Qwen4LayerWeights {
            attention,
            attn_hc: self.attn_hc.view(true),
            mlp_hc: self.mlp_hc.view(true),
            moe: self.moe.view_moe(),
            experts: &self.moe,
            ple: self.ple.as_ref().map(ExpectedPle::view),
        }
    }
}

struct ExpectedModel {
    cfg: Qwen4Config,
    table: MemoryTable,
    token_embd: Vec<f32>,
    output: Vec<f32>,
    final_hc: ExpectedHc,
    layers: Vec<ExpectedLayer>,
}

impl ExpectedModel {
    fn load(split: &SplitGguf, cfg: &Qwen4Config) -> Self {
        let h = cfg.n_embd;
        let hc_dim = cfg.hc_dim;
        let low = cfg.hc_lowrank;
        let vh = cfg.linear_value_heads;
        let table_data = deq_all(split, "per_layer_token_embd.weight");
        let table = MemoryTable {
            rows: cfg.ple_padded_rows as usize,
            head_dim: cfg.ple_head_dim,
            data: table_data,
        };
        let final_hc = ExpectedHc {
            norm: folded_norm(split, "output_hc_norm.weight"),
            down: deq_all(split, "output_hc_down.weight"),
            up: deq_all(split, "output_hc_up.weight"),
            inject: Vec::new(),
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let p = format!("blk.{layer}.");
            let hc = |suffix: &str| -> ExpectedHc {
                let di = deq_all(split, &format!("{p}hc_{suffix}_down_inject.weight"));
                let (down, inject) = split_rows(&di, hc_dim, low);
                ExpectedHc {
                    norm: folded_norm(split, &format!("{p}hc_{suffix}_norm.weight")),
                    down,
                    up: deq_all(split, &format!("{p}hc_{suffix}_up.weight")),
                    inject,
                }
            };
            let attn_hc = hc("attn");
            let mlp_hc = hc("ffn");
            let (gdn, qsa) = if cfg.recurrent_layers[layer] {
                let qkv_gate = deq_all(split, &format!("{p}attn_qkv_gate.weight"));
                let (qkv, z) = split_rows(&qkv_gate, h, cfg.conv_dim);
                let beta_alpha = deq_all(split, &format!("{p}ssm_beta_alpha.weight"));
                let (b, a) = split_rows(&beta_alpha, h, vh);
                (
                    Some(ExpectedGdn {
                        qkv,
                        z,
                        b,
                        a,
                        conv1d: deq_all(split, &format!("{p}ssm_conv1d.weight")),
                        dt_bias: deq_all(split, &format!("{p}ssm_dt.bias")),
                        a_log: deq_all(split, &format!("{p}ssm_a")),
                        norm_weight: deq_all(split, &format!("{p}ssm_norm.weight")),
                        out_proj: deq_all(split, &format!("{p}ssm_out.weight")),
                    }),
                    None,
                )
            } else {
                (
                    None,
                    Some(ExpectedQsa {
                        q_proj: deq_all(split, &format!("{p}attn_q.weight")),
                        k_proj: deq_all(split, &format!("{p}attn_k.weight")),
                        v_proj: deq_all(split, &format!("{p}attn_v.weight")),
                        o_proj: deq_all(split, &format!("{p}attn_output.weight")),
                        q_norm: folded_norm(split, &format!("{p}attn_q_norm.weight")),
                        k_norm: folded_norm(split, &format!("{p}attn_k_norm.weight")),
                        indexer_q_proj: deq_all(split, &format!("{p}indexer.q_proj.weight")),
                        indexer_k_proj: deq_all(split, &format!("{p}indexer.k_proj.weight")),
                        indexer_q_norm: folded_norm(split, &format!("{p}indexer.q_norm.weight")),
                        indexer_k_norm: folded_norm(split, &format!("{p}indexer.k_norm.weight")),
                    }),
                )
            };
            let gate = deq_all(split, &format!("{p}ffn_gate_exps.weight"));
            let up = deq_all(split, &format!("{p}ffn_up_exps.weight"));
            let inter = cfg.expert_ff_exp;
            let per = inter * h;
            let mut gate_up = Vec::with_capacity(cfg.expert_count * 2 * per);
            for e in 0..cfg.expert_count {
                gate_up.extend_from_slice(&gate[e * per..(e + 1) * per]);
                gate_up.extend_from_slice(&up[e * per..(e + 1) * per]);
            }
            let moe = ExpectedMoe {
                router: deq_all(split, &format!("{p}ffn_gate_inp.weight")),
                shared_gate: deq_all(split, &format!("{p}ffn_gate_shexp.weight")),
                shared_up: deq_all(split, &format!("{p}ffn_up_shexp.weight")),
                shared_down: deq_all(split, &format!("{p}ffn_down_shexp.weight")),
                shared_gate_inp: deq_all(split, &format!("{p}ffn_gate_inp_shexp.weight")),
                gate_up,
                down: deq_all(split, &format!("{p}ffn_down_exps.weight")),
            };
            let ple = if cfg.ple_layers.contains(&layer) {
                Some(ExpectedPle {
                    key_proj: deq_all(split, &format!("{p}ple_key.weight")),
                    value_proj: deq_all(split, &format!("{p}ple_value.weight")),
                    norm_key: folded_norm(split, &format!("{p}ple_norm_key.weight")),
                    norm_query: folded_norm(split, &format!("{p}ple_norm_query.weight")),
                    norm_conv: folded_norm(split, &format!("{p}ple_norm_conv.weight")),
                    conv1d: deq_all(split, &format!("{p}ple_conv1d.weight")),
                })
            } else {
                None
            };
            layers.push(ExpectedLayer {
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                moe,
                ple,
            });
        }
        Self {
            cfg: cfg.clone(),
            table,
            token_embd: deq_all(split, "token_embd.weight"),
            output: deq_all(split, "output.weight"),
            final_hc,
            layers,
        }
    }

    fn with_model<R>(&self, f: impl FnOnce(&Qwen4Model<'_>) -> R) -> R {
        let layer_views: Vec<Qwen4LayerWeights<'_>> =
            self.layers.iter().map(ExpectedLayer::view).collect();
        let weights = Qwen4Weights {
            token_embd: (&self.token_embd[..]).into(),
            output: (&self.output[..]).into(),
            final_hc: self.final_hc.view(false),
            layers: layer_views,
        };
        let model = Qwen4Model::new(&self.cfg, weights, &self.table).unwrap();
        f(&model)
    }
}

#[test]
fn qwen4_mixed_quant_binding_matches_dequantized_fp32_model() {
    let dir = tmp_dir("parity");
    let (p0, p1) = write_quant_fixture(&dir, "quant");
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert_eq!(cfg.n_layers, 2);
    assert_eq!(cfg.n_embd, 256);
    assert_eq!(cfg.n_vocab, 128);
    assert_eq!(cfg.ple_padded_rows, 512);
    assert_eq!(cfg.ple_layers, vec![1]);
    assert_eq!(cfg.recurrent_layers, vec![true, false]);
    let summary = validate_qwen4_layout(&cfg, &split).unwrap();
    assert_eq!(summary.tensor_count, 57);

    let bound = Qwen4SplitWeights::from_split(&cfg, &split).unwrap();
    assert_eq!(bound.table().shard_index(), 1);
    assert_eq!(bound.table().rows(), 512);
    assert_eq!(bound.table().head_dim(), 64);
    assert_eq!(
        bound.table().rows_read(),
        0,
        "binding must not scan the PLE table"
    );
    for layer in 0..cfg.n_layers {
        assert_eq!(
            bound.total_expert_calls(layer),
            0,
            "binding must not touch routed experts"
        );
    }

    let expected = ExpectedModel::load(&split, &cfg);
    let tokens = FIXTURE_TOKENS;
    let total = tokens.len();
    let vocab = cfg.n_vocab;
    let hc_dim = cfg.hc_dim;

    let mut logits_bound = vec![0.0f32; total * vocab];
    let mut trace_bound = vec![0.0f32; cfg.n_layers * total * hc_dim];
    bound
        .with_model(&cfg, |model| {
            let mut runtime = Qwen4RuntimeState::new(&cfg, 16, total).unwrap();
            run_recorded(
                model,
                &mut runtime,
                tokens,
                &mut logits_bound,
                &mut trace_bound,
                total,
            );
            assert_eq!(runtime.position(), total);

            // Split prefill [2,2] + incremental [1,1] on a fresh runtime.
            runtime.reset();
            let mut logits_split = vec![0.0f32; total * vocab];
            let mut trace_split = vec![0.0f32; cfg.n_layers * total * hc_dim];
            let mut pos = 0usize;
            for &n in &[2usize, 2, 1, 1] {
                let end = pos + n;
                run_recorded(
                    model,
                    &mut runtime,
                    &tokens[pos..end],
                    &mut logits_split[pos * vocab..end * vocab],
                    &mut trace_split,
                    total,
                );
                pos = end;
            }
            assert_eq!(runtime.position(), total);
            check(
                "split vs single-chunk logits",
                &logits_split,
                &logits_bound,
                SPLIT_MAX_ABS,
                SPLIT_COS_MIN,
            );
            check(
                "split vs single-chunk layer traces",
                &trace_split,
                &trace_bound,
                SPLIT_MAX_ABS,
                SPLIT_COS_MIN,
            );

            // Prefix + reset must reproduce the prefix rows of the full run.
            runtime.reset();
            let mut logits_prefix = vec![0.0f32; FIXTURE_PREFIX * vocab];
            let mut trace_prefix = vec![0.0f32; cfg.n_layers * FIXTURE_PREFIX * hc_dim];
            run_recorded(
                model,
                &mut runtime,
                &tokens[..FIXTURE_PREFIX],
                &mut logits_prefix,
                &mut trace_prefix,
                FIXTURE_PREFIX,
            );
            check(
                "prefix logits vs full prefix rows",
                &logits_prefix,
                &logits_bound[..FIXTURE_PREFIX * vocab],
                SPLIT_MAX_ABS,
                SPLIT_COS_MIN,
            );
            for layer in 0..cfg.n_layers {
                let full_start = layer * total * hc_dim;
                let pref_start = layer * FIXTURE_PREFIX * hc_dim;
                check(
                    &format!("prefix layer {layer} vs full"),
                    &trace_prefix[pref_start..pref_start + FIXTURE_PREFIX * hc_dim],
                    &trace_bound[full_start..full_start + FIXTURE_PREFIX * hc_dim],
                    SPLIT_MAX_ABS,
                    SPLIT_COS_MIN,
                );
            }
            runtime.reset();
            let mut full_again = vec![0.0f32; total * vocab];
            let mut trace_again = vec![0.0f32; cfg.n_layers * total * hc_dim];
            run_recorded(
                model,
                &mut runtime,
                &tokens[..FIXTURE_PREFIX],
                &mut full_again[..FIXTURE_PREFIX * vocab],
                &mut trace_again,
                total,
            );
            check(
                "reset prefix reproduces earlier prefix",
                &full_again[..FIXTURE_PREFIX * vocab],
                &logits_prefix,
                SPLIT_MAX_ABS,
                SPLIT_COS_MIN,
            );
        })
        .unwrap();

    // Bound runs total: full (6 tokens), split (6), prefix (4), reset prefix (4).
    let bound_tokens = total + total + 2 * FIXTURE_PREFIX;
    let expected_expert_calls = (bound_tokens * cfg.expert_used_count) as u64;
    for layer in 0..cfg.n_layers {
        assert_eq!(
            bound.total_expert_calls(layer),
            expected_expert_calls,
            "layer {layer}: only top-k experts are evaluated per token"
        );
        let mut sum = 0u64;
        for expert in 0..cfg.expert_count {
            let c = bound.expert_calls(layer, expert);
            assert!(
                c <= bound_tokens as u64,
                "layer {layer} expert {expert}: call count {c} exceeds token count"
            );
            sum += c;
        }
        assert_eq!(sum, expected_expert_calls);
    }
    // PLE ngram heads = (3-1)*2 = 4 rows read per token; never a full scan.
    assert_eq!(bound.table().rows_read(), (bound_tokens * 4) as u64);

    let mut logits_exp = vec![0.0f32; total * vocab];
    let mut trace_exp = vec![0.0f32; cfg.n_layers * total * hc_dim];
    expected.with_model(|model| {
        let mut runtime = Qwen4RuntimeState::new(&cfg, 16, total).unwrap();
        run_recorded(
            model,
            &mut runtime,
            tokens,
            &mut logits_exp,
            &mut trace_exp,
            total,
        );
    });

    for layer in 0..cfg.n_layers {
        let start = layer * total * hc_dim;
        let end = start + total * hc_dim;
        check(
            &format!("mixed-quant layer {layer} vs FP32-equivalent"),
            &trace_bound[start..end],
            &trace_exp[start..end],
            QUANT_MAX_ABS,
            QUANT_COS_MIN,
        );
    }
    check(
        "mixed-quant logits vs FP32-equivalent",
        &logits_bound,
        &logits_exp,
        QUANT_MAX_ABS,
        QUANT_COS_MIN,
    );
    assert_eq!(
        greedy(&logits_bound, vocab),
        greedy(&logits_exp, vocab),
        "greedy tokens must match the equivalent FP32 model"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_mixed_quant_binding_rejects_bad_layout_and_split() {
    let dir = tmp_dir("errors");

    // Wrong tensor type: token embeddings must be Q8_0.
    let (p0, p1) = write_mutated_fixture(&dir, "badtype", |t| {
        let t = t.iter_mut().find(|t| t.0 == "token_embd.weight").unwrap();
        t.2 = TensorType::BF16;
        t.3 = vec![0u8; dense_bytes(TensorType::BF16, 128, 256)];
    });
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(
        Qwen4SplitWeights::from_split(&cfg, &split),
        Err(CoreError::Unsupported(ref m)) if m.contains("type")
    ));

    // Wrong tensor shape: shared expert gate rows changed from 32 to 31.
    let (p0, p1) = write_mutated_fixture(&dir, "badshape", |t| {
        let t = t
            .iter_mut()
            .find(|t| t.0 == "blk.1.ffn_gate_shexp.weight")
            .unwrap();
        t.1 = vec![256, 31];
        t.3 = vec![0u8; dense_bytes(TensorType::Q8_0, 31, 256)];
    });
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(
        Qwen4SplitWeights::from_split(&cfg, &split),
        Err(CoreError::Config(ref m)) if m.contains("dims")
    ));

    // Unsupported type: token embeddings stored as Q4_0 instead of Q8_0.
    let (p0, p1) = write_mutated_fixture(&dir, "unsupported", |t| {
        let t = t.iter_mut().find(|t| t.0 == "token_embd.weight").unwrap();
        t.2 = TensorType::Q4_0;
        t.3 = vec![0u8; dense_bytes(TensorType::Q4_0, 128, 256)];
    });
    let split = SplitGguf::open(&[&p0, &p1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&split).unwrap();
    assert!(matches!(
        Qwen4SplitWeights::from_split(&cfg, &split),
        Err(CoreError::Unsupported(ref m)) if m.contains("type")
    ));

    // Bad split: opening only the metadata shard misses the declared second shard.
    let (p0, p1) = write_quant_fixture(&dir, "badsplit");
    assert!(matches!(
        SplitGguf::open(&[&p0], AlignmentPolicy::Gguf),
        Err(GgufError::MissingShard {
            expected: 2,
            actual: 1
        })
    ));
    // Reversed shard order violates split.no ordering.
    assert!(matches!(
        SplitGguf::open(&[&p1, &p0], AlignmentPolicy::Gguf),
        Err(GgufError::SplitMismatch { .. })
    ));
    // Missing sibling file is also rejected when discovered by split filename.
    fs::remove_file(&p1).unwrap();
    assert!(matches!(
        SplitGguf::open_first(&p0, AlignmentPolicy::Gguf),
        Err(GgufError::MissingShard {
            expected: 2,
            actual: 1
        })
    ));

    // Direct routed-expert bank constructor rejects non-Q4_K tensors.
    let (vp0, vp1) = write_quant_fixture(&dir, "valid");
    let vsplit = SplitGguf::open(&[&vp0, &vp1], AlignmentPolicy::Gguf).unwrap();
    let cfg = Qwen4Config::from_shards(&vsplit).unwrap();
    let moe = Qwen4MoeConfig {
        hidden_size: cfg.n_embd,
        num_experts: cfg.expert_count,
        top_k: cfg.expert_used_count,
        moe_intermediate: cfg.expert_ff_exp,
        shared_intermediate: cfg.expert_ff_shexp,
        norm_topk_prob: true,
    };
    let bytes = dense_bytes(TensorType::Q4_K, cfg.expert_ff_exp, cfg.n_embd) * cfg.expert_count;
    let data = vec![0u8; bytes];
    let result = Qwen4QuantExperts::new(
        moe,
        TensorType::Q8_0,
        &data,
        TensorType::Q4_K,
        &data,
        TensorType::Q4_K,
        &data,
    );
    assert!(matches!(result, Err(CoreError::Unsupported(_))));
    let _ = fs::remove_dir_all(&dir);
}
