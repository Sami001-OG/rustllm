#![cfg(feature = "gdn")]
//! Q06 parity tests: complete Gated DeltaNet block against the Q03 FP32 fixture.
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features gdn --test gdn_block

use rustllm_kernels::gdn::{
    gdn_block_forward, GdnBlockShape, GdnBlockState, GdnBlockWeights, GdnWorkspace,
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

#[test]
fn gdn_block_matches_q03_fixture_stages_prefix_continuation_reset() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/gdn.json");
    let fixture: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let atol = fixture["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fixture["tolerance"]["fp32_cosine_min"].as_f64().unwrap();

    let shape = GdnBlockShape {
        hidden_size: fixture["config"]["hidden_size"].as_u64().unwrap() as usize,
        num_k_heads: fixture["config"]["linear_num_key_heads"].as_u64().unwrap() as usize,
        num_v_heads: fixture["config"]["linear_num_value_heads"].as_u64().unwrap() as usize,
        key_dim: fixture["config"]["linear_key_head_dim"].as_u64().unwrap() as usize,
        value_dim: fixture["config"]["linear_value_head_dim"].as_u64().unwrap() as usize,
        conv_kernel: fixture["config"]["linear_conv_kernel_dim"].as_u64().unwrap() as usize,
    };
    assert_eq!(shape, GdnBlockShape { hidden_size: 12, num_k_heads: 2, num_v_heads: 4, key_dim: 4, value_dim: 4, conv_kernel: 4 });
    assert_eq!(shape.conv_dim(), 32);
    assert_eq!(shape.conv_state_len(), 96);
    assert_eq!(shape.recurrent_len(), 64);
    assert_eq!(shape.state_bytes(), 640);

    // Real Qwen4-35B-A3B linear-layer shape: 2 MiB recurrent + 96 KiB conv.
    let real = GdnBlockShape {
        hidden_size: 2048,
        num_k_heads: 16,
        num_v_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv_kernel: 4,
    };
    assert_eq!(real.recurrent_len() * 4, 2 * 1024 * 1024);
    assert_eq!(real.conv_state_len() * 4, 96 * 1024);
    assert_eq!(real.state_bytes(), 2_195_456);

    let w = &fixture["weights"];
    let in_proj_qkv = flatten(&w["in_proj_qkv.weight"]);
    let in_proj_z = flatten(&w["in_proj_z.weight"]);
    let in_proj_b = flatten(&w["in_proj_b.weight"]);
    let in_proj_a = flatten(&w["in_proj_a.weight"]);
    let conv1d = flatten(&w["conv1d.weight"]);
    let dt_bias = flatten(&w["dt_bias"]);
    let a_log = flatten(&w["A_log"]);
    let norm_weight = flatten(&w["norm.weight"]);
    let out_proj = flatten(&w["out_proj.weight"]);
    let weights = GdnBlockWeights {
        in_proj_qkv: (&in_proj_qkv[..]).into(),
        in_proj_z: (&in_proj_z[..]).into(),
        in_proj_b: (&in_proj_b[..]).into(),
        in_proj_a: (&in_proj_a[..]).into(),
        conv1d: &conv1d,
        dt_bias: &dt_bias,
        a_log: &a_log,
        norm_weight: &norm_weight,
        out_proj: (&out_proj[..]).into(),
    };

    let prefix = flatten(&fixture["inputs"]["hidden_prefix"]);
    let cont = flatten(&fixture["inputs"]["hidden_continuation"]);
    let exp = &fixture["expected"];
    let check_stages = |label: &str, stages: &rustllm_kernels::gdn::GdnBlockStages<'_>, branch: &Value| {
        check(&format!("{label} conv_output"), stages.conv_output, &flatten(&branch["conv_output"]), atol, cos_min);
        check(&format!("{label} beta"), stages.beta, &flatten(&branch["beta"]), atol, cos_min);
        check(&format!("{label} g"), stages.g, &flatten(&branch["g"]), atol, cos_min);
        check(&format!("{label} query"), stages.query, &flatten(&branch["query"]), atol, cos_min);
        check(&format!("{label} key"), stages.key, &flatten(&branch["key"]), atol, cos_min);
        check(&format!("{label} value"), stages.value, &flatten(&branch["value"]), atol, cos_min);
        check(&format!("{label} core"), stages.core_attn_output, &flatten(&branch["core_attn_output"]), atol, cos_min);
        check(&format!("{label} normed"), stages.normed_output, &flatten(&branch["normed_output"]), atol, cos_min);
        check(&format!("{label} output"), stages.output, &flatten(&branch["output"]), atol, cos_min);
    };

    // Multi-token prefix.
    let mut state = GdnBlockState::new(shape);
    let mut ws = GdnWorkspace::new(shape, 6);
    let mut out_prefix = vec![0.0f32; 6 * shape.hidden_size];
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &prefix, &mut out_prefix);
    check_stages("prefix", &stages, &exp["prefix"]);
    let _ = stages;
    check("prefix recurrent_state", state.recurrent_state(), &flatten(&exp["prefix"]["recurrent_state"]), atol, cos_min);
    check("prefix conv_state", state.conv_state(), &flatten(&exp["prefix"]["conv_state"]), atol, cos_min);
    assert_eq!(state.state_bytes(), shape.state_bytes());
    assert!(ws.scratch_bytes() > 0);

    // Independent single-token continuation reusing persistent state/workspace.
    let mut out_cont = vec![0.0f32; shape.hidden_size];
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &cont, &mut out_cont);
    check_stages("continuation", &stages, &exp["continuation"]);
    let _ = stages;
    check("continuation recurrent_state", state.recurrent_state(), &flatten(&exp["continuation"]["recurrent_state"]), atol, cos_min);
    check("continuation conv_state", state.conv_state(), &flatten(&exp["continuation"]["conv_state"]), atol, cos_min);

    // Full prefix+continuation in one call must agree with split prefill+decode.
    let mut state_full = GdnBlockState::new(shape);
    let mut ws_full = GdnWorkspace::new(shape, 7);
    let mut full_in = prefix.clone();
    full_in.extend_from_slice(&cont);
    let mut out_full = vec![0.0f32; 7 * shape.hidden_size];
    let stages = gdn_block_forward(&mut state_full, &mut ws_full, &weights, &full_in, &mut out_full);
    check("full output", &stages.output[6 * shape.hidden_size..], &out_cont, atol, cos_min);
    let _ = stages;
    check("full expected output", &out_full, &flatten(&exp["full_prefix_plus_continuation"]["output"]), atol, cos_min);
    check("full recurrent_state", state_full.recurrent_state(), &flatten(&exp["full_prefix_plus_continuation"]["recurrent_state"]), atol, cos_min);
    check("split vs full final state", state.recurrent_state(), state_full.recurrent_state(), atol, cos_min);
    check("split vs full conv_state", state.conv_state(), state_full.conv_state(), atol, cos_min);

    // Reset clears both recurrent and convolution history and reproduces the
    // fresh single-token reference.
    state.reset();
    assert!(state.recurrent_state().iter().all(|&x| x == 0.0));
    assert!(state.conv_state().iter().all(|&x| x == 0.0));
    let mut out_reset = vec![0.0f32; shape.hidden_size];
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &cont, &mut out_reset);
    check_stages("reset", &stages, &exp["reset_single_token"]);
    let _ = stages;
    check("reset recurrent_state", state.recurrent_state(), &flatten(&exp["reset_single_token"]["recurrent_state"]), atol, cos_min);
    check("reset conv_state", state.conv_state(), &flatten(&exp["reset_single_token"]["conv_state"]), atol, cos_min);

    // Empty forward is a no-op and writes no stages.
    let before_state = state.recurrent_state().to_vec();
    let before_conv = state.conv_state().to_vec();
    let stages = gdn_block_forward(&mut state, &mut ws, &weights, &[], &mut []);
    assert!(stages.output.is_empty());
    let _ = stages;
    assert_eq!(state.recurrent_state(), before_state.as_slice());
    assert_eq!(state.conv_state(), before_conv.as_slice());
}
