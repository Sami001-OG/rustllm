#![cfg(feature = "qwen4")]
//! Q10 verification: Qwen4 MoE fixture parity with direct and hot-cached expert
//! sources, plus audit of the existing core router path against the fixture.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_moe_cache

use rustllm_core::moe::route_token;
use rustllm_core::{MoeGating, ModelConfig};
use rustllm_kernels::qwen4_moe::{
    qwen4_moe_forward, DenseExpertWeights, Qwen4MoeConfig, Qwen4MoeExpertSource, Qwen4MoeWeights,
    Qwen4MoeWorkspace,
};
use rustllm_core::CacheAccess;
use rustllm_core::MoeHotCache;
use serde_json::Value;
use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;

fn flatten_f32(v: &Value) -> Vec<f32> {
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

fn flatten_u32(v: &Value) -> Vec<u32> {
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

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn check(label: &str, got: &[f32], want: &[f32], atol: f32) {
    let ma = max_abs(got, want);
    assert!(ma <= atol, "{label}: max_abs={ma:e} > {atol:e}");
}

fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn linear_bytes(x: &[f32], bytes: &[u8], rows_out: usize, cols: usize, out: &mut [f32]) {
    assert_eq!(x.len(), cols);
    assert_eq!(bytes.len(), rows_out * cols * 4);
    assert_eq!(out.len(), rows_out);
    for o in 0..rows_out {
        let mut acc = 0.0f32;
        for i in 0..cols {
            let b = &bytes[(o * cols + i) * 4..(o * cols + i + 1) * 4];
            let w = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            acc += w * x[i];
        }
        out[o] = acc;
    }
}

#[allow(clippy::too_many_arguments)]
fn expert_ffn_bytes(
    x: &[f32],
    gate_bytes: &[u8],
    up_bytes: &[u8],
    down_bytes: &[u8],
    inter: usize,
    gate_scratch: &mut [f32],
    up_scratch: &mut [f32],
    out: &mut [f32],
) {
    let h = x.len();
    linear_bytes(x, gate_bytes, inter, h, &mut gate_scratch[..inter]);
    linear_bytes(x, up_bytes, inter, h, &mut up_scratch[..inter]);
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
    linear_bytes(&gate_scratch[..inter], down_bytes, h, inter, out);
}

struct CachedExperts<'a> {
    cfg: Qwen4MoeConfig,
    gate_bytes: Vec<Vec<u8>>,
    up_bytes: Vec<Vec<u8>>,
    down_bytes: Vec<Vec<u8>>,
    cache: RefCell<MoeHotCache>,
    _marker: std::marker::PhantomData<&'a [f32]>,
}

impl<'a> CachedExperts<'a> {
    fn new(cfg: Qwen4MoeConfig, gate: &[f32], up: &[f32], down: &[f32]) -> Self {
        let e = cfg.num_experts;
        let inter = cfg.moe_intermediate;
        let h = cfg.hidden_size;
        let mut gate_bytes = Vec::with_capacity(e);
        let mut up_bytes = Vec::with_capacity(e);
        let mut down_bytes = Vec::with_capacity(e);
        for x in 0..e {
            gate_bytes.push(to_bytes(&gate[x * inter * h..(x + 1) * inter * h]));
            up_bytes.push(to_bytes(&up[x * inter * h..(x + 1) * inter * h]));
            down_bytes.push(to_bytes(&down[x * h * inter..(x + 1) * h * inter]));
        }
        let per_expert = gate_bytes[0].len() + up_bytes[0].len() + down_bytes[0].len();
        let cache = MoeHotCache::try_new(e, per_expert).expect("cache");
        Self {
            cfg,
            gate_bytes,
            up_bytes,
            down_bytes,
            cache: RefCell::new(cache),
            _marker: std::marker::PhantomData,
        }
    }
}

impl Qwen4MoeExpertSource for CachedExperts<'_> {
    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let inter = self.cfg.moe_intermediate;
        let aff = self.cache.borrow_mut().access(0, expert as u32);
        match aff {
            CacheAccess::Hit(slot) => {
                let cache = self.cache.borrow();
                let g_len = self.gate_bytes[expert].len();
                let u_len = self.up_bytes[expert].len();
                let d_len = self.down_bytes[expert].len();
                let g = cache.slot_slice(slot, 0, g_len);
                let u = cache.slot_slice(slot, g_len, u_len);
                let d = cache.slot_slice(slot, g_len + u_len, d_len);
                expert_ffn_bytes(x, g, u, d, inter, gate_scratch, up_scratch, out);
            }
            CacheAccess::Miss { admit } => {
                expert_ffn_bytes(
                    x,
                    &self.gate_bytes[expert],
                    &self.up_bytes[expert],
                    &self.down_bytes[expert],
                    inter,
                    gate_scratch,
                    up_scratch,
                    out,
                );
                if admit {
                    self.cache.borrow_mut().insert(
                        0,
                        expert as u32,
                        &self.gate_bytes[expert],
                        &self.up_bytes[expert],
                        &self.down_bytes[expert],
                    );
                }
            }
        }
        true
    }
}

fn model_config_for_fixture(cfg: Qwen4MoeConfig) -> ModelConfig {
    ModelConfig {
        arch: rustllm_core::Architecture::Qwen2Moe,
        n_vocab: 32,
        n_ctx_train: 64,
        n_embd: cfg.hidden_size,
        n_layers: 1,
        n_ffn: 32,
        n_ff_exp: cfg.moe_intermediate,
        n_ff_shexp: cfg.shared_intermediate,
        n_head: 2,
        n_head_kv: 2,
        head_dim: cfg.hidden_size / 2,
        q_dim: cfg.hidden_size,
        kv_dim: cfg.hidden_size,
        rope_dim: 8,
        rope_theta: 10_000.0,
        rope_freq_scale: 1.0,
        rope_attn_factor: 1.0,
        rope_yarn: None,
        rope_layout: rustllm_kernels::RopeLayout::NeoX,
        rms_eps: 1e-6,
        has_qkv_bias: false,
        rope_freqs: None,
        n_expert: cfg.num_experts,
        n_expert_used: cfg.top_k,
        n_expert_shared: 1,
        moe_norm_topk: cfg.norm_topk_prob,
        moe_gating: MoeGating::Softmax,
        moe_weights_scale: 1.0,
        n_expert_groups: 0,
        n_group_used: 0,
    }
}

#[test]
fn qwen4_moe_fixture_matches_direct_and_cached_sources_and_existing_router() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/moe.json");
    let fx: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let c = &fx["config"];
    let cfg = Qwen4MoeConfig {
        hidden_size: c["hidden_size"].as_u64().unwrap() as usize,
        num_experts: c["num_experts"].as_u64().unwrap() as usize,
        top_k: c["num_experts_per_tok"].as_u64().unwrap() as usize,
        moe_intermediate: c["moe_intermediate_size"].as_u64().unwrap() as usize,
        shared_intermediate: c["shared_expert_intermediate_size"].as_u64().unwrap() as usize,
        norm_topk_prob: c["norm_topk_prob"].as_bool().unwrap(),
    };
    let atol = fx["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let e = cfg.num_experts;
    let h = cfg.hidden_size;
    let k = cfg.top_k;
    let inter = cfg.moe_intermediate;
    let w = &fx["weights"];
    let router = flatten_f32(&w["gate.weight"]);
    let shared_gate = flatten_f32(&w["shared_expert.gate_proj.weight"]);
    let shared_up = flatten_f32(&w["shared_expert.up_proj.weight"]);
    let shared_down = flatten_f32(&w["shared_expert.down_proj.weight"]);
    let shared_gate_inp = flatten_f32(&w["shared_expert_gate.weight"]);
    let gate_up = flatten_f32(&w["experts.gate_up_proj"]);
    let down_all = flatten_f32(&w["experts.down_proj"]);
    let mut gate = Vec::with_capacity(e * inter * h);
    let mut up = Vec::with_capacity(e * inter * h);
    for x in 0..e {
        let base = x * 2 * inter * h;
        gate.extend_from_slice(&gate_up[base..base + inter * h]);
        up.extend_from_slice(&gate_up[base + inter * h..base + 2 * inter * h]);
    }
    let weights = Qwen4MoeWeights {
        router: (&router[..]).into(),
        shared_gate: (&shared_gate[..]).into(),
        shared_up: (&shared_up[..]).into(),
        shared_down: (&shared_down[..]).into(),
        shared_gate_inp: &shared_gate_inp,
    };
    let hidden = flatten_f32(&fx["inputs"]["hidden_states"]);
    let tokens = hidden.len() / h;
    let exp = &fx["expected"];
    let expected_selected = flatten_u32(&exp["selected_experts"]);
    let expected_weights = flatten_f32(&exp["routing_weights"]);
    let expected_output = flatten_f32(&exp["output"]);

    // Audit existing core router path against the Qwen4 fixture.
    let mc = model_config_for_fixture(cfg);
    let logits = flatten_f32(&exp["router_logits"]);
    for t in 0..tokens {
        let mut row = logits[t * e..(t + 1) * e].to_vec();
        let mut sel = [0u32; 2];
        let mut wts = [0.0f32; 2];
        route_token(&mut row, &mc, &mut sel, &mut wts);
        assert_eq!(&sel[..], &expected_selected[t * k..(t + 1) * k]);
        check("existing router weights", &wts, &expected_weights[t * k..(t + 1) * k], atol);
    }

    // Without cache: direct FP32 expert slices.
    let direct = DenseExpertWeights {
        gate: &gate,
        up: &up,
        down: &down_all,
    };
    let mut out_direct = vec![0.0f32; tokens * h];
    let mut ws_direct = Qwen4MoeWorkspace::new(cfg, tokens);
    let stages_direct = qwen4_moe_forward(cfg, &weights, &direct, &mut ws_direct, &hidden, &mut out_direct);
    assert_eq!(stages_direct.selected_experts, expected_selected.as_slice());
    check("direct output", stages_direct.output, &expected_output, atol);
    check("direct expert_output", stages_direct.expert_output, &flatten_f32(&exp["expert_output"]), atol);
    check("direct shared_output", stages_direct.shared_output, &flatten_f32(&exp["shared_output"]), atol);
    check("direct shared_gate", stages_direct.shared_gate, &flatten_f32(&exp["shared_gate"]), atol);
    check("direct shared_gated", stages_direct.shared_gated_output, &flatten_f32(&exp["shared_gated_output"]), atol);
    check("direct router_logits", stages_direct.router_logits, &flatten_f32(&exp["router_logits"]), atol);
    check("direct router_probs", stages_direct.router_probs, &flatten_f32(&exp["router_probs"]), atol);
    check("direct routing_weights", stages_direct.routing_weights, &expected_weights, atol);
    let _ = stages_direct;

    // With cache: raw expert bytes pinned through MoeHotCache; repeated expert
    // 5 produces hits and all outputs still match the fixture/direct path.
    let cached = CachedExperts::new(cfg, &gate, &up, &down_all);
    let mut out_cached = vec![0.0f32; tokens * h];
    let mut ws_cached = Qwen4MoeWorkspace::new(cfg, tokens);
    let stages_cached = qwen4_moe_forward(cfg, &weights, &cached, &mut ws_cached, &hidden, &mut out_cached);
    assert_eq!(stages_cached.selected_experts, expected_selected.as_slice());
    check("cached output vs fixture", stages_cached.output, &expected_output, atol);
    check("cached output vs direct", stages_cached.output, &out_direct, 1e-6);
    check("cached expert_output vs fixture", stages_cached.expert_output, &flatten_f32(&exp["expert_output"]), atol);
    let stats = cached.cache.borrow().stats();
    assert_eq!(stats.capacity, e);
    assert!(stats.hits > 0, "expected hot-cache hits for repeated expert 5: {stats:?}");
    assert!(stats.misses > 0, "expected initial cache misses: {stats:?}");
    let _ = stages_cached;

    // A zero-capacity cache (cache disabled) must also match exactly.
    let disabled = CachedExperts {
        cfg,
        gate_bytes: cached.gate_bytes.clone(),
        up_bytes: cached.up_bytes.clone(),
        down_bytes: cached.down_bytes.clone(),
        cache: RefCell::new(MoeHotCache::try_new(0, 0).unwrap()),
        _marker: std::marker::PhantomData,
    };
    let mut out_disabled = vec![0.0f32; tokens * h];
    let mut ws_disabled = Qwen4MoeWorkspace::new(cfg, tokens);
    let stages_disabled = qwen4_moe_forward(cfg, &weights, &disabled, &mut ws_disabled, &hidden, &mut out_disabled);
    check("disabled-cache output vs fixture", stages_disabled.output, &expected_output, atol);
    assert_eq!(disabled.cache.borrow().stats().hits, 0);
    let _ = stages_disabled;
}
