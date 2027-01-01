//! Loader for the independent I01 complete tiny Qwen4 fixture into owned FP32
//! buffers and borrowed `Qwen4Model` views. Test-only helper.

use super::qwen4::MemoryTable;
use rustllm_core::{
    Qwen4AttentionWeights, Qwen4Config, Qwen4LayerWeights, Qwen4Model, Qwen4Weights,
};
use rustllm_kernels::gdn::GdnBlockWeights;
use rustllm_kernels::qwen4_hc::Qwen4HcWeights;
use rustllm_kernels::qwen4_moe::{
    Qwen4MoeConfig, Qwen4MoeExpertSource, Qwen4MoeWeights, StackedExpertWeights,
};
use rustllm_kernels::qwen4_ple::PleBlockWeights;
use rustllm_kernels::qwen4_qsa::QsaBlockWeights;
use serde_json::Value;
use std::fs;
use std::path::Path;

pub fn load_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

pub fn flatten_f32(v: &Value) -> Vec<f32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<f32>) {
        match v {
            Value::Number(n) => out.push(n.as_f64().unwrap() as f32),
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
            }
            _ => panic!("non-numeric leaf: {v}"),
        }
    }
    walk(v, &mut out);
    out
}

pub fn flatten_u32(v: &Value) -> Vec<u32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<u32>) {
        match v {
            Value::Number(n) => out.push(n.as_u64().unwrap() as u32),
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
            }
            _ => panic!("non-integer leaf: {v}"),
        }
    }
    walk(v, &mut out);
    out
}

fn u64_of(v: &Value) -> u64 {
    v.as_u64().unwrap()
}
fn usize_of(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}
fn i64_vec(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}
fn u64_vec(v: &Value) -> Vec<u64> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()
}
fn usize_vec(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}
fn bool_vec(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
}

pub fn config_from_json(c: &Value) -> Qwen4Config {
    Qwen4Config {
        n_layers: usize_of(&c["n_layers"]),
        n_embd: usize_of(&c["n_embd"]),
        n_ctx_train: usize_of(&c["n_ctx_train"]),
        n_vocab: usize_of(&c["n_vocab"]),
        head_count: usize_of(&c["head_count"]),
        head_count_kv: usize_of(&c["head_count_kv"]),
        head_dim: usize_of(&c["head_dim"]),
        q_dim: usize_of(&c["q_dim"]),
        kv_dim: usize_of(&c["kv_dim"]),
        rope_dim: usize_of(&c["rope_dim"]),
        rope_sections: u64_vec(&c["rope_sections"]),
        rope_theta: c["rope_theta"].as_f64().unwrap() as f32,
        rms_eps: c["rms_eps"].as_f64().unwrap() as f32,
        full_attention_interval: usize_of(&c["full_attention_interval"]),
        recurrent_layers: bool_vec(&c["recurrent_layers"]),
        compress_ratios: c["compress_ratios"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| u64_of(x) as u32)
            .collect(),
        indexer_compress_ratio: u32_of(&c["indexer_compress_ratio"]),
        expert_count: usize_of(&c["expert_count"]),
        expert_used_count: usize_of(&c["expert_used_count"]),
        expert_ff_exp: usize_of(&c["expert_ff_exp"]),
        expert_ff_shexp: usize_of(&c["expert_ff_shexp"]),
        linear_key_heads: usize_of(&c["linear_key_heads"]),
        linear_value_heads: usize_of(&c["linear_value_heads"]),
        linear_key_head_dim: usize_of(&c["linear_key_head_dim"]),
        linear_value_head_dim: usize_of(&c["linear_value_head_dim"]),
        linear_conv_kernel: usize_of(&c["linear_conv_kernel"]),
        key_dim: usize_of(&c["key_dim"]),
        value_dim: usize_of(&c["value_dim"]),
        conv_dim: usize_of(&c["conv_dim"]),
        ssm_inner_size: usize_of(&c["ssm_inner_size"]),
        ssm_group_count: usize_of(&c["ssm_group_count"]),
        ssm_time_step_rank: usize_of(&c["ssm_time_step_rank"]),
        ssm_state_size: usize_of(&c["ssm_state_size"]),
        hc_count: usize_of(&c["hc_count"]),
        hc_lowrank: usize_of(&c["hc_lowrank"]),
        hc_dim: usize_of(&c["hc_dim"]),
        indexer_heads: usize_of(&c["indexer_heads"]),
        indexer_head_dim: usize_of(&c["indexer_head_dim"]),
        indexer_top_k: usize_of(&c["indexer_top_k"]),
        indexer_kv_heads: usize_of(&c["indexer_kv_heads"]),
        ple_layers: usize_vec(&c["ple_layers"]),
        ngram_size: usize_of(&c["ngram_size"]),
        heads_per_ngram: usize_of(&c["heads_per_ngram"]),
        ple_conv_kernel: usize_of(&c["ple_conv_kernel"]),
        ple_eos_token_id: usize_of(&c["ple_eos_token_id"]),
        ple_image_token_id: usize_of(&c["ple_image_token_id"]),
        ple_head_dim: usize_of(&c["ple_head_dim"]),
        ple_embed_dim: usize_of(&c["ple_embed_dim"]),
        ple_offsets: u64_vec(&c["ple_offsets"]),
        ple_vocab_sizes: u64_vec(&c["ple_vocab_sizes"]),
        ple_multipliers: i64_vec(&c["ple_multipliers"]),
        ple_padded_rows: u64_of(&c["ple_padded_rows"]),
        file_type: u32_of(&c["file_type"]),
    }
}

fn u32_of(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
}

struct OwnedHc {
    hc_norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

impl OwnedHc {
    fn load(v: &Value, with_inject: bool) -> Self {
        Self {
            hc_norm: flatten_f32(&v["hc_norm.weight"]),
            down: flatten_f32(&v["input_mix_weight_down.weight"]),
            up: flatten_f32(&v["input_mix_weight_up.weight"]),
            inject: if with_inject {
                flatten_f32(&v["block_inject_weight.weight"])
            } else {
                Vec::new()
            },
        }
    }
    fn view(&self, with_inject: bool) -> Qwen4HcWeights<'_> {
        Qwen4HcWeights {
            hc_norm: &self.hc_norm,
            down: (&self.down[..]).into(),
            up: (&self.up[..]).into(),
            block_inject: with_inject.then_some((&self.inject[..]).into()),
        }
    }
}

struct OwnedGdn {
    in_proj_qkv: Vec<f32>,
    in_proj_z: Vec<f32>,
    in_proj_b: Vec<f32>,
    in_proj_a: Vec<f32>,
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    norm_weight: Vec<f32>,
    out_proj: Vec<f32>,
}

impl OwnedGdn {
    fn load(v: &Value) -> Self {
        Self {
            in_proj_qkv: flatten_f32(&v["in_proj_qkv.weight"]),
            in_proj_z: flatten_f32(&v["in_proj_z.weight"]),
            in_proj_b: flatten_f32(&v["in_proj_b.weight"]),
            in_proj_a: flatten_f32(&v["in_proj_a.weight"]),
            conv1d: flatten_f32(&v["conv1d.weight"]),
            dt_bias: flatten_f32(&v["dt_bias"]),
            a_log: flatten_f32(&v["A_log"]),
            norm_weight: flatten_f32(&v["norm.weight"]),
            out_proj: flatten_f32(&v["out_proj.weight"]),
        }
    }
    fn view(&self) -> GdnBlockWeights<'_> {
        GdnBlockWeights {
            in_proj_qkv: (&self.in_proj_qkv[..]).into(),
            in_proj_z: (&self.in_proj_z[..]).into(),
            in_proj_b: (&self.in_proj_b[..]).into(),
            in_proj_a: (&self.in_proj_a[..]).into(),
            conv1d: &self.conv1d,
            dt_bias: &self.dt_bias,
            a_log: &self.a_log,
            norm_weight: &self.norm_weight,
            out_proj: (&self.out_proj[..]).into(),
        }
    }
}

struct OwnedQsa {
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

impl OwnedQsa {
    fn load(v: &Value, cfg: &Qwen4Config) -> Self {
        let qk = flatten_f32(&v["indexer.index_qk_proj.weight"]);
        let split = cfg.indexer_heads * cfg.indexer_head_dim * cfg.n_embd;
        Self {
            q_proj: flatten_f32(&v["q_proj.weight"]),
            k_proj: flatten_f32(&v["k_proj.weight"]),
            v_proj: flatten_f32(&v["v_proj.weight"]),
            o_proj: flatten_f32(&v["o_proj.weight"]),
            q_norm: flatten_f32(&v["q_norm.weight"]),
            k_norm: flatten_f32(&v["k_norm.weight"]),
            indexer_q_proj: qk[..split].to_vec(),
            indexer_k_proj: qk[split..].to_vec(),
            indexer_q_norm: flatten_f32(&v["indexer.q_layernorm.weight"]),
            indexer_k_norm: flatten_f32(&v["indexer.k_layernorm.weight"]),
        }
    }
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

struct OwnedMoe {
    router: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    shared_gate_inp: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

impl OwnedMoe {
    fn load(v: &Value) -> Self {
        Self {
            router: flatten_f32(&v["gate.weight"]),
            shared_gate: flatten_f32(&v["shared_expert.gate_proj.weight"]),
            shared_up: flatten_f32(&v["shared_expert.up_proj.weight"]),
            shared_down: flatten_f32(&v["shared_expert.down_proj.weight"]),
            shared_gate_inp: flatten_f32(&v["shared_expert_gate.weight"]),
            gate_up: flatten_f32(&v["experts.gate_up_proj"]),
            down: flatten_f32(&v["experts.down_proj"]),
        }
    }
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

impl Qwen4MoeExpertSource for OwnedMoe {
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

struct OwnedPle {
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

impl OwnedPle {
    fn load(v: &Value) -> Self {
        Self {
            key_proj: flatten_f32(&v["key_proj.weight"]),
            value_proj: flatten_f32(&v["value_proj.weight"]),
            norm_key: flatten_f32(&v["norm_key.weight"]),
            norm_query: flatten_f32(&v["norm_query.weight"]),
            norm_conv: flatten_f32(&v["norm_conv.weight"]),
            conv1d: flatten_f32(&v["conv1d.weight"]),
        }
    }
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

struct OwnedLayer {
    attn_hc: OwnedHc,
    mlp_hc: OwnedHc,
    gdn: Option<OwnedGdn>,
    qsa: Option<OwnedQsa>,
    moe: OwnedMoe,
    ple: Option<OwnedPle>,
}

pub struct FixtureModel {
    pub cfg: Qwen4Config,
    pub table: MemoryTable,
    token_embd: Vec<f32>,
    output: Vec<f32>,
    final_hc: OwnedHc,
    layers: Vec<OwnedLayer>,
}

impl FixtureModel {
    pub fn from_value(fx: &Value) -> Self {
        let cfg = config_from_json(&fx["config"]);
        let w = &fx["weights"];
        let table_arr = fx["table"].as_array().unwrap();
        let rows = table_arr.len();
        let table = MemoryTable {
            rows,
            head_dim: cfg.ple_head_dim,
            data: flatten_f32(&fx["table"]),
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in w["layers"].as_array().unwrap() {
            let is_linear = l.get("linear_attn").is_some();
            let (gdn, qsa) = if is_linear {
                (Some(OwnedGdn::load(&l["linear_attn"])), None)
            } else if l.get("self_attn").is_some() {
                (None, Some(OwnedQsa::load(&l["self_attn"], &cfg)))
            } else {
                // Generator uses "attention" for both variants.
                if cfg.recurrent_layers[layers.len()] {
                    (Some(OwnedGdn::load(&l["attention"])), None)
                } else {
                    (None, Some(OwnedQsa::load(&l["attention"], &cfg)))
                }
            };
            layers.push(OwnedLayer {
                attn_hc: OwnedHc::load(&l["attn_hyper_connection"], true),
                mlp_hc: OwnedHc::load(&l["mlp_hyper_connection"], true),
                gdn,
                qsa,
                moe: OwnedMoe::load(&l["mlp"]),
                ple: l.get("ple").map(OwnedPle::load),
            });
        }
        Self {
            cfg,
            table,
            token_embd: flatten_f32(&w["token_embd.weight"]),
            output: flatten_f32(&w["output.weight"]),
            final_hc: OwnedHc::load(&w["hyper_connection_mixer"], false),
            layers,
        }
    }

    fn layer_view(&self, idx: usize) -> Qwen4LayerWeights<'_> {
        let l = &self.layers[idx];
        let attention = if let Some(g) = &l.gdn {
            Qwen4AttentionWeights::Linear(g.view())
        } else {
            Qwen4AttentionWeights::Full(l.qsa.as_ref().unwrap().view())
        };
        Qwen4LayerWeights {
            attention,
            attn_hc: l.attn_hc.view(true),
            mlp_hc: l.mlp_hc.view(true),
            moe: l.moe.view_moe(),
            experts: &l.moe,
            ple: l.ple.as_ref().map(|p| p.view()),
        }
    }

    /// Construct borrowed weight views/table and run `f` with the validated
    /// `Qwen4Model`. The closure receives `(model, config)`.
    pub fn with_model<R>(&self, f: impl FnOnce(&Qwen4Model<'_>, &Qwen4Config) -> R) -> R {
        let layer_views: Vec<Qwen4LayerWeights<'_>> =
            (0..self.layers.len()).map(|i| self.layer_view(i)).collect();
        let weights = Qwen4Weights {
            token_embd: (&self.token_embd[..]).into(),
            output: (&self.output[..]).into(),
            final_hc: self.final_hc.view(false),
            layers: layer_views,
        };
        let model = Qwen4Model::new(&self.cfg, weights, &self.table).expect("fixture model validates");
        f(&model, &self.cfg)
    }
}
