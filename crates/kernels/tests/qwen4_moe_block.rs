#![cfg(feature = "qwen4-moe")]
//! Q10 parity tests: Qwen4 routed + shared MoE block against the Q03 `moe`
//! fixture, including exact selected expert IDs and shared/expert outputs.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-moe --test qwen4_moe_block

use rustllm_kernels::qwen4_moe::{
    qwen4_moe_forward, DenseExpertWeights, Qwen4MoeConfig, Qwen4MoeWeights, Qwen4MoeWorkspace,
    StackedExpertWeights,
};
use serde_json::Value;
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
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

#[test]
fn qwen4_moe_matches_q03_fixture_selected_weights_shared_and_final() {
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
    assert_eq!(cfg, Qwen4MoeConfig {
        hidden_size: 8,
        num_experts: 6,
        top_k: 2,
        moe_intermediate: 6,
        shared_intermediate: 5,
        norm_topk_prob: true,
    });
    let h = cfg.hidden_size;
    let e = cfg.num_experts;
    let k = cfg.top_k;
    let inter = cfg.moe_intermediate;

    // Real Qwen4-35B-A3B MoE dimensions.
    let real = Qwen4MoeConfig {
        hidden_size: 2048,
        num_experts: 256,
        top_k: 8,
        moe_intermediate: 512,
        shared_intermediate: 512,
        norm_topk_prob: true,
    };
    real.validate();
    let real_ws = Qwen4MoeWorkspace::new(real, 1);
    assert!(real_ws.scratch_bytes() > 0);

    let w = &fx["weights"];
    let router = flatten_f32(&w["gate.weight"]);
    let shared_gate = flatten_f32(&w["shared_expert.gate_proj.weight"]);
    let shared_up = flatten_f32(&w["shared_expert.up_proj.weight"]);
    let shared_down = flatten_f32(&w["shared_expert.down_proj.weight"]);
    let shared_gate_inp = flatten_f32(&w["shared_expert_gate.weight"]);
    let gate_up = flatten_f32(&w["experts.gate_up_proj"]);
    let down_all = flatten_f32(&w["experts.down_proj"]);
    assert_eq!(gate_up.len(), e * 2 * inter * h);
    assert_eq!(down_all.len(), e * h * inter);
    let mut gate = Vec::with_capacity(e * inter * h);
    let mut up = Vec::with_capacity(e * inter * h);
    for expert in 0..e {
        let base = expert * 2 * inter * h;
        gate.extend_from_slice(&gate_up[base..base + inter * h]);
        up.extend_from_slice(&gate_up[base + inter * h..base + 2 * inter * h]);
    }
    let experts = DenseExpertWeights {
        gate: &gate,
        up: &up,
        down: &down_all,
    };
    assert!(experts.validate(cfg));
    let weights = Qwen4MoeWeights {
        router: (&router[..]).into(),
        shared_gate: (&shared_gate[..]).into(),
        shared_up: (&shared_up[..]).into(),
        shared_down: (&shared_down[..]).into(),
        shared_gate_inp: &shared_gate_inp,
    };
    let hidden = flatten_f32(&fx["inputs"]["hidden_states"]); // [3,8]
    let tokens = hidden.len() / h;
    assert_eq!(tokens, 3);
    let mut out = vec![0.0f32; tokens * h];
    let mut ws = Qwen4MoeWorkspace::new(cfg, tokens);
    let stages = qwen4_moe_forward(cfg, &weights, &experts, &mut ws, &hidden, &mut out);
    let exp = &fx["expected"];
    let atol = fx["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fx["tolerance"]["fp32_cosine_min"].as_f64().unwrap();

    assert_eq!(stages.selected_experts, flatten_u32(&exp["selected_experts"]).as_slice());
    assert_eq!(stages.selected_experts.len(), tokens * k);
    check("router_logits", stages.router_logits, &flatten_f32(&exp["router_logits"]), atol, cos_min);
    check("router_probs", stages.router_probs, &flatten_f32(&exp["router_probs"]), atol, cos_min);
    check("routing_weights", stages.routing_weights, &flatten_f32(&exp["routing_weights"]), atol, cos_min);
    for t in 0..tokens {
        let wsum: f32 = stages.routing_weights[t * k..(t + 1) * k].iter().sum();
        assert!((wsum - 1.0).abs() <= 1e-5, "top-k weights not renormalized: {wsum}");
        let row = &stages.selected_experts[t * k..(t + 1) * k];
        assert_ne!(row[0], row[1], "duplicate selected expert");
    }
    check("expert_output", stages.expert_output, &flatten_f32(&exp["expert_output"]), atol, cos_min);
    check("shared_output", stages.shared_output, &flatten_f32(&exp["shared_output"]), atol, cos_min);
    check("shared_gate", stages.shared_gate, &flatten_f32(&exp["shared_gate"]), atol, cos_min);
    check("shared_gated_output", stages.shared_gated_output, &flatten_f32(&exp["shared_gated_output"]), atol, cos_min);
    check("output", stages.output, &flatten_f32(&exp["output"]), atol, cos_min);
    let _ = stages;

    // Fused stacked layout [E, 2*inter, H] + [E, H, inter] produces identical
    // outputs without splitting/copying gate and up weights.
    let stacked = StackedExpertWeights {
        gate_up: &gate_up,
        down: &down_all,
    };
    assert!(stacked.validate(cfg));
    let mut out_stacked = vec![0.0f32; tokens * h];
    let stages_stacked = qwen4_moe_forward(cfg, &weights, &stacked, &mut ws, &hidden, &mut out_stacked);
    assert_eq!(stages_stacked.selected_experts, flatten_u32(&exp["selected_experts"]).as_slice());
    check("stacked output", stages_stacked.output, &flatten_f32(&exp["output"]), atol, cos_min);
    check("stacked vs dense output", stages_stacked.output, &out, 1e-6, 0.999999);
    let _ = stages_stacked;

    // Empty call is a no-op.
    let stages = qwen4_moe_forward(cfg, &weights, &experts, &mut ws, &[], &mut []);
    assert!(stages.output.is_empty());
    assert!(stages.router_logits.is_empty());
}
