#![cfg(feature = "qwen4-ple")]
//! Q09 parity tests: PLE n-gram row mapping and PLE layer math against the Q03
//! `ple` fixture using an in-memory row source (table rows are stored once;
//! the block fetches only selected rows through `PleRowSource`).
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-ple --test ple_block

use rustllm_kernels::qwen4_ple::{
    ple_row_ids, ple_shifted_tokens, qwen4_ple_forward, PleBlockStages, PleBlockWeights,
    PleConfig, PleRowSource, PleState, PleWorkspace,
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

fn flatten_u64(v: &Value) -> Vec<u64> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<u64>) {
        match v {
            Value::Number(n) => out.push(n.as_u64().unwrap()),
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

struct MemoryTable {
    rows: usize,
    head_dim: usize,
    data: Vec<f32>,
}

impl PleRowSource for MemoryTable {
    fn row_count(&self) -> usize {
        self.rows
    }
    fn head_dim(&self) -> usize {
        self.head_dim
    }
    fn read_row(&self, row: u64, dst: &mut [f32]) -> bool {
        if dst.len() != self.head_dim || row as usize >= self.rows {
            return false;
        }
        let off = row as usize * self.head_dim;
        dst.copy_from_slice(&self.data[off..off + self.head_dim]);
        true
    }
}

fn check_last_stages(
    label: &str,
    stages: &PleBlockStages<'_>,
    exp: &Value,
    atol: f32,
    cos_min: f64,
) {
    check(&format!("{label} embeddings"), stages.last_embeddings, &flatten_f32(&exp["embeddings"]), atol, cos_min);
    check(&format!("{label} key"), stages.last_key, &flatten_f32(&exp["key"]), atol, cos_min);
    check(&format!("{label} key_normed"), stages.last_key_normed, &flatten_f32(&exp["key_normed"]), atol, cos_min);
    check(&format!("{label} value"), stages.last_value, &flatten_f32(&exp["value"]), atol, cos_min);
    check(&format!("{label} query_normed"), stages.last_query_normed, &flatten_f32(&exp["query_normed"]), atol, cos_min);
    check(&format!("{label} gate"), stages.last_gate, &flatten_f32(&exp["gate"]), atol, cos_min);
    check(&format!("{label} gated_value"), stages.last_gated_value, &flatten_f32(&exp["gated_value"]), atol, cos_min);
    check(&format!("{label} gated_value_normed"), stages.last_gated_value_normed, &flatten_f32(&exp["gated_value_normed"]), atol, cos_min);
    check(&format!("{label} conv_output"), stages.last_conv_output, &flatten_f32(&exp["conv_output"]), atol, cos_min);
    check(&format!("{label} output"), stages.output, &flatten_f32(&exp["output"]), atol, cos_min);
}

#[test]
fn qwen4_ple_matches_q03_fixture_rows_and_stages_prefix_continuation_reset() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/ple.json");
    let fx: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let c = &fx["config"];
    let cfg = PleConfig {
        hidden_size: c["hidden_size"].as_u64().unwrap() as usize,
        hc_count: c["hc_count"].as_u64().unwrap() as usize,
        ple_embed_dim: c["ple_embed_dim"].as_u64().unwrap() as usize,
        conv_kernel: c["ple_conv_kernel_size"].as_u64().unwrap() as usize,
        ngram_size: c["ngram_size"].as_u64().unwrap() as usize,
        heads_per_ngram: c["heads_per_ngram"].as_u64().unwrap() as usize,
        eos_token_id: c["eos_token_id"].as_u64().unwrap() as u32,
        rms_eps: c["rms_norm_eps"].as_f64().unwrap() as f32,
        layer_multipliers: c["layer_multipliers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect(),
        head_offsets: flatten_u64(&c["head_offsets"]),
        head_vocab_sizes: flatten_u64(&c["head_vocab_sizes"]),
    };
    assert_eq!(cfg.ngram_heads(), 4);
    assert_eq!(cfg.head_dim(), 2);
    assert_eq!(cfg.hc_dim(), 12);
    assert_eq!(cfg.context_len(), 2);
    assert_eq!(cfg.short_conv_state_len(), 9);

    // Real Qwen4 dimensions: hidden 2048, HC 4, ple_dim 2048, 3-gram with 8
    // heads/ngram -> 4 heads x 128 dim, short conv history 9 x 8192 FP32.
    let real = PleConfig {
        hidden_size: 2048,
        hc_count: 4,
        ple_embed_dim: 2048,
        conv_kernel: 4,
        ngram_size: 3,
        heads_per_ngram: 8,
        eos_token_id: 248_044,
        rms_eps: 1e-6,
        layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        head_offsets: (0..16u64).map(|i| i * 10_000_000).collect(),
        head_vocab_sizes: vec![10_000_000; 16],
    };
    let real_state = PleState::new(real.clone());
    assert_eq!(real.ngram_heads(), 16);
    assert_eq!(real.head_dim(), 128);
    assert_eq!(real.short_conv_state_len(), 9);
    assert_eq!(real_state.state_bytes(), 9 * 8192 * 4 + 2 * 4);

    let table_data = flatten_f32(&fx["table"]);
    let table = MemoryTable {
        rows: fx["table"].as_array().unwrap().len(),
        head_dim: cfg.head_dim(),
        data: table_data,
    };
    assert_eq!(table.rows, 424);
    let w = &fx["weights"];
    let key_proj = flatten_f32(&w["key_proj.weight"]);
    let value_proj = flatten_f32(&w["value_proj.weight"]);
    let norm_key = flatten_f32(&w["norm_key.weight"]);
    let norm_query = flatten_f32(&w["norm_query.weight"]);
    let norm_conv = flatten_f32(&w["norm_conv.weight"]);
    let conv1d = flatten_f32(&w["conv1d.weight"]);
    let weights = PleBlockWeights {
        key_proj: &key_proj,
        value_proj: &value_proj,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv1d: &conv1d,
    };
    let prefix_tokens: Vec<u32> = flatten_u64(&fx["inputs"]["prefix_tokens"])
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let cont_tokens: Vec<u32> = flatten_u64(&fx["inputs"]["continuation_tokens"])
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let hidden_prefix = flatten_f32(&fx["inputs"]["hidden_prefix"]);
    let hidden_cont = flatten_f32(&fx["inputs"]["hidden_continuation"]);
    let atol = fx["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fx["tolerance"]["fp32_cosine_min"].as_f64().unwrap();
    let exp = &fx["expected"];
    let hc_dim = cfg.hc_dim();
    let heads = cfg.ngram_heads();

    // Pure row-mapping checks incl. EOS reset boundary (prefix token index 3).
    let eos_ctx = [cfg.eos_token_id, cfg.eos_token_id];
    let mut shifted = vec![0u32; cfg.ngram_size];
    let mut ids = vec![0u64; heads];
    ple_shifted_tokens(&cfg, &eos_ctx, prefix_tokens[0], &mut shifted);
    assert_eq!(shifted, vec![prefix_tokens[0], cfg.eos_token_id, cfg.eos_token_id]);
    ple_row_ids(&cfg, &shifted, &mut ids);
    let expected_prefix_ids = flatten_u64(&exp["prefix"]["ngram_ids"]);
    assert_eq!(ids.as_slice(), &expected_prefix_ids[..heads]);
    let after_eos = [5u32, cfg.eos_token_id];
    ple_shifted_tokens(&cfg, &after_eos, 7, &mut shifted);
    assert_eq!(shifted, vec![7, cfg.eos_token_id, cfg.eos_token_id]);
    ple_row_ids(&cfg, &shifted, &mut ids);
    assert_eq!(ids.as_slice(), &[83, 137, 245, 406]);

    // Full prefix forward.
    let mut state = PleState::new(cfg.clone());
    let mut ws = PleWorkspace::new(cfg.clone(), prefix_tokens.len());
    let mut out_prefix = vec![0.0f32; prefix_tokens.len() * hc_dim];
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut ws, &mut state, &table, &hidden_prefix, &prefix_tokens, &mut out_prefix,
    );
    assert_eq!(stages.ngram_ids, expected_prefix_ids.as_slice());
    check("prefix output", stages.output, &flatten_f32(&exp["prefix"]["output"]), atol, cos_min);
    let last_expected = &exp["prefix"];
    check("prefix last output", &stages.output[(prefix_tokens.len() - 1) * hc_dim..], &flatten_f32(&last_expected["output"][0][prefix_tokens.len() - 1]), atol, cos_min);
    let _ = stages;
    check("prefix short_conv_state", state.short_conv_state(), &flatten_f32(&exp["prefix"]["short_conv_state"]), atol, cos_min);
    let ctx_after: Vec<u32> = flatten_u64(&exp["prefix"]["input_ids_context_after"]).into_iter().map(|x| x as u32).collect();
    assert_eq!(state.history(), ctx_after.as_slice());
    assert!(ws.scratch_bytes() > 0);

    // Prefix-limited runs verify every intermediate stage row.
    for plen in 1..=prefix_tokens.len() {
        let t = plen - 1;
        let mut st = PleState::new(cfg.clone());
        let mut w = PleWorkspace::new(cfg.clone(), plen);
        let mut out = vec![0.0f32; plen * hc_dim];
        let stages = qwen4_ple_forward(
            &cfg, &weights, &mut w, &mut st, &table, &hidden_prefix[..plen * hc_dim], &prefix_tokens[..plen], &mut out,
        );
        let row_ids = flatten_u64(&exp["prefix"]["ngram_ids"][0][t]);
        assert_eq!(stages.ngram_ids[(plen - 1) * heads..plen * heads], row_ids[..]);
        let label = format!("prefix[{t}]");
        check(&format!("{label} embeddings"), stages.last_embeddings, &flatten_f32(&exp["prefix"]["embeddings"][0][t]), atol, cos_min);
        check(&format!("{label} key"), stages.last_key, &flatten_f32(&exp["prefix"]["key"][0][t]), atol, cos_min);
        check(&format!("{label} key_normed"), stages.last_key_normed, &flatten_f32(&exp["prefix"]["key_normed"][0][t]), atol, cos_min);
        check(&format!("{label} value"), stages.last_value, &flatten_f32(&exp["prefix"]["value"][0][t]), atol, cos_min);
        check(&format!("{label} query_normed"), stages.last_query_normed, &flatten_f32(&exp["prefix"]["query_normed"][0][t]), atol, cos_min);
        check(&format!("{label} gate"), stages.last_gate, &flatten_f32(&exp["prefix"]["gate"][0][t]), atol, cos_min);
        check(&format!("{label} gated_value"), stages.last_gated_value, &flatten_f32(&exp["prefix"]["gated_value"][0][t]), atol, cos_min);
        check(&format!("{label} gated_value_normed"), stages.last_gated_value_normed, &flatten_f32(&exp["prefix"]["gated_value_normed"][0][t]), atol, cos_min);
        check(&format!("{label} conv_output"), stages.last_conv_output, &flatten_f32(&exp["prefix"]["conv_output"][0][t]), atol, cos_min);
        check(&format!("{label} output"), &stages.output[(plen - 1) * hc_dim..], &flatten_f32(&exp["prefix"]["output"][0][t]), atol, cos_min);
        assert_eq!(st.short_conv_state().len(), cfg.short_conv_state_len() * hc_dim);
    }

    // Independent single-token continuation from the persisted state.
    let mut out_cont = vec![0.0f32; hc_dim];
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut ws, &mut state, &table, &hidden_cont, &cont_tokens, &mut out_cont,
    );
    assert_eq!(stages.ngram_ids, flatten_u64(&exp["continuation"]["ngram_ids"]).as_slice());
    check_last_stages("continuation", &stages, &exp["continuation"], atol, cos_min);
    let _ = stages;
    check("continuation short_conv_state", state.short_conv_state(), &flatten_f32(&exp["continuation"]["short_conv_state"]), atol, cos_min);
    let ctx_after: Vec<u32> = flatten_u64(&exp["continuation"]["input_ids_context_after"]).into_iter().map(|x| x as u32).collect();
    assert_eq!(state.history(), ctx_after.as_slice());

    // Full prefix+continuation run matches the continuation output/IDs/state.
    let mut full_tokens = prefix_tokens.clone();
    full_tokens.extend_from_slice(&cont_tokens);
    let mut full_hidden = hidden_prefix.clone();
    full_hidden.extend_from_slice(&hidden_cont);
    let mut st_full = PleState::new(cfg.clone());
    let mut w_full = PleWorkspace::new(cfg.clone(), full_tokens.len());
    let mut out_full = vec![0.0f32; full_tokens.len() * hc_dim];
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut w_full, &mut st_full, &table, &full_hidden, &full_tokens, &mut out_full,
    );
    assert_eq!(stages.ngram_ids, flatten_u64(&exp["full_prefix_plus_continuation"]["ngram_ids"]).as_slice());
    check("full output", stages.output, &flatten_f32(&exp["full_prefix_plus_continuation"]["output"]), atol, cos_min);
    check("full last output vs continuation", &stages.output[(full_tokens.len() - 1) * hc_dim..], &out_cont, 1e-6, 0.999999);
    let _ = stages;
    check("continuation vs full short_conv_state", state.short_conv_state(), st_full.short_conv_state(), 1e-6, 0.999999);

    // Reset clears EOS context and conv history, reproducing the fresh
    // single-token reference and differing from the continuation.
    state.reset();
    assert_eq!(state.history(), &[cfg.eos_token_id, cfg.eos_token_id]);
    assert!(state.short_conv_state().iter().all(|&x| x == 0.0));
    let mut out_reset = vec![0.0f32; hc_dim];
    let stages = qwen4_ple_forward(
        &cfg, &weights, &mut ws, &mut state, &table, &hidden_cont, &cont_tokens, &mut out_reset,
    );
    check_last_stages("reset", &stages, &exp["reset_single_token"], atol, cos_min);
    let _ = stages;
    check("reset short_conv_state", state.short_conv_state(), &flatten_f32(&exp["reset_single_token"]["short_conv_state"]), atol, cos_min);
    assert!(max_abs(&out_reset, &out_cont) > 1e-4);

    // Empty call is a no-op.
    let hist_before = state.history().to_vec();
    let stages = qwen4_ple_forward(&cfg, &weights, &mut ws, &mut state, &table, &[], &[], &mut []);
    assert!(stages.output.is_empty());
    let _ = stages;
    assert_eq!(state.history(), hist_before.as_slice());
}
