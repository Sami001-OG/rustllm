#![cfg(feature = "qwen4-hc")]
//! Q08 parity tests: Qwen4 hyper-connection equations, both residual joins and
//! final mixer against the Q03 `gated_residual` two-block fixture.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-hc --test qwen4_hc_block

use rustllm_kernels::qwen4_hc::{
    qwen4_hc_final_mix, qwen4_hc_join, qwen4_hc_join_in_place, qwen4_hc_prepare, Qwen4HcConfig,
    Qwen4HcWeights, Qwen4HcWorkspace,
};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn flatten(v: &Value) -> Vec<f32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<f32>) {
        match v {
            Value::Number(n) => out.push(n.as_f64().unwrap() as f32),
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
            }
            _ => panic!("non-numeric fixture leaf: {v}"),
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

fn linear(input: &[f32], weight: &[f32], tokens: usize, rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(input.len(), tokens * cols);
    assert_eq!(weight.len(), rows * cols);
    let mut out = vec![0.0f32; tokens * rows];
    for t in 0..tokens {
        let x = &input[t * cols..(t + 1) * cols];
        for o in 0..rows {
            let w = &weight[o * cols..(o + 1) * cols];
            let mut acc = 0.0f32;
            for i in 0..cols {
                acc += w[i] * x[i];
            }
            out[t * rows + o] = acc;
        }
    }
    out
}

struct OwnedWeights {
    hc_norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

impl OwnedWeights {
    fn from_fixture(v: &Value, with_inject: bool) -> Self {
        Self {
            hc_norm: flatten(&v["hc_norm.weight"]),
            down: flatten(&v["input_mix_weight_down.weight"]),
            up: flatten(&v["input_mix_weight_up.weight"]),
            inject: if with_inject {
                flatten(&v["block_inject_weight.weight"])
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
            block_inject: if with_inject {
                Some((&self.inject[..]).into())
            } else {
                None
            },
        }
    }
}

#[test]
fn qwen4_hyper_connections_match_two_block_fixture_and_final_mixer() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/gated_residual.json");
    let fx: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let cfg = Qwen4HcConfig {
        hidden_size: fx["config"]["hidden_size"].as_u64().unwrap() as usize,
        hc_count: fx["config"]["hc_count"].as_u64().unwrap() as usize,
        hc_lowrank: fx["config"]["hc_lowrank"].as_u64().unwrap() as usize,
        rms_eps: fx["config"]["rms_norm_eps"].as_f64().unwrap() as f32,
    };
    assert_eq!(cfg, Qwen4HcConfig { hidden_size: 6, hc_count: 4, hc_lowrank: 5, rms_eps: 1e-6 });
    assert_eq!(cfg.hc_dim(), 24);
    let mut ws = Qwen4HcWorkspace::new(cfg, 3);
    assert!(ws.scratch_bytes() > 0);

    // Real Qwen4-35B-A3B hyper-connection dimensions.
    let real = Qwen4HcConfig {
        hidden_size: 2048,
        hc_count: 4,
        hc_lowrank: 256,
        rms_eps: 1e-6,
    };
    assert_eq!(real.hc_dim(), 8192);
    let real_ws = Qwen4HcWorkspace::new(real, 1);
    assert_eq!(
        real_ws.scratch_bytes(),
        (8192 + 256 + 8192) * 4
            + rustllm_kernels::QuantScratch::bytes_for(8192, 1)
    );

    let atol = fx["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fx["tolerance"]["fp32_cosine_min"].as_f64().unwrap();
    let w = &fx["weights"];
    let attn = OwnedWeights::from_fixture(&w["attn_hyper_connection"], true);
    let mlp = OwnedWeights::from_fixture(&w["mlp_hyper_connection"], true);
    let mixer = OwnedWeights::from_fixture(&w["hyper_connection_mixer"], false);
    let attn_map = flatten(&w["attn_map"]);
    let mlp_map = flatten(&w["mlp_map"]);
    let exp = &fx["expected"];
    let hyper0 = flatten(&fx["inputs"]["hyper_input"]); // [1,3,24]
    let tokens = 3usize;
    let hidden = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_dim = cfg.hc_dim();

    // Attn hyper-connection prepare.
    let mut mixed = vec![0.0f32; tokens * hidden];
    let mut inj = vec![0.0f32; tokens * hc];
    let mut normed = vec![0.0f32; tokens * hc_dim];
    qwen4_hc_prepare(
        cfg,
        &attn.view(true),
        &mut ws,
        &hyper0,
        &mut mixed,
        Some(&mut inj),
        Some(&mut normed),
    );
    check("attn normed", &normed, &flatten(&exp["attn_hyper_connection"]["normed"]), atol, cos_min);
    check("attn mixed_input", &mixed, &flatten(&exp["attn_hyper_connection"]["mixed_input"]), atol, cos_min);
    check("attn injection_weights", &inj, &flatten(&exp["attn_hyper_connection"]["injection_weights"]), atol, cos_min);

    // First residual join.
    let attn_block = linear(&mixed, &attn_map, tokens, hidden, hidden);
    check("attn_block_output", &attn_block, &flatten(&exp["attn_block_output"]), atol, cos_min);
    let mut hyper1 = vec![0.0f32; tokens * hc_dim];
    qwen4_hc_join(cfg, &hyper0, &attn_block, &inj, &mut hyper1);
    check("hyper_after_attn_join", &hyper1, &flatten(&exp["hyper_after_attn_join"]), atol, cos_min);
    let mut hyper1_inplace = hyper0.clone();
    qwen4_hc_join_in_place(cfg, &mut hyper1_inplace, &attn_block, &inj);
    check("hyper_after_attn_join in place", &hyper1_inplace, &hyper1, 1e-6, 0.999999);

    // MLP hyper-connection prepare on the joined residual streams.
    let mut mixed_mlp = vec![0.0f32; tokens * hidden];
    let mut inj_mlp = vec![0.0f32; tokens * hc];
    let mut normed_mlp = vec![0.0f32; tokens * hc_dim];
    qwen4_hc_prepare(
        cfg,
        &mlp.view(true),
        &mut ws,
        &hyper1,
        &mut mixed_mlp,
        Some(&mut inj_mlp),
        Some(&mut normed_mlp),
    );
    check("mlp normed", &normed_mlp, &flatten(&exp["mlp_hyper_connection"]["normed"]), atol, cos_min);
    check("mlp mixed_input", &mixed_mlp, &flatten(&exp["mlp_hyper_connection"]["mixed_input"]), atol, cos_min);
    check("mlp injection_weights", &inj_mlp, &flatten(&exp["mlp_hyper_connection"]["injection_weights"]), atol, cos_min);

    // Second residual join.
    let mlp_block = linear(&mixed_mlp, &mlp_map, tokens, hidden, hidden);
    check("mlp_block_output", &mlp_block, &flatten(&exp["mlp_block_output"]), atol, cos_min);
    let mut hyper2 = vec![0.0f32; tokens * hc_dim];
    qwen4_hc_join(cfg, &hyper1, &mlp_block, &inj_mlp, &mut hyper2);
    check("hyper_after_mlp_join", &hyper2, &flatten(&exp["hyper_after_mlp_join"]), atol, cos_min);

    // Final mixer (no injection).
    let mut final_out = vec![0.0f32; tokens * hidden];
    let mut final_normed = vec![0.0f32; tokens * hc_dim];
    qwen4_hc_prepare(
        cfg,
        &mixer.view(false),
        &mut ws,
        &hyper2,
        &mut final_out,
        None,
        Some(&mut final_normed),
    );
    check("final mixer normed", &final_normed, &flatten(&exp["final_mixer"]["normed"]), atol, cos_min);
    check("final mixer mixed_input", &final_out, &flatten(&exp["final_mixer"]["mixed_input"]), atol, cos_min);
    check("final_output", &final_out, &flatten(&exp["final_output"]), atol, cos_min);
    assert!(exp["final_mixer"]["injection_weights"].is_null());

    // Convenience final mixer path yields identical result.
    let mut final2 = vec![0.0f32; tokens * hidden];
    qwen4_hc_final_mix(cfg, &mixer.view(false), &mut ws, &hyper2, &mut final2);
    check("final mixer convenience", &final2, &final_out, 1e-6, 0.999999);

    // Empty input is a no-op.
    qwen4_hc_prepare(cfg, &attn.view(true), &mut ws, &[], &mut [], Some(&mut []), Some(&mut []));
    qwen4_hc_join(cfg, &[], &[], &[], &mut []);
    qwen4_hc_join_in_place(cfg, &mut [], &[], &[]);
}
