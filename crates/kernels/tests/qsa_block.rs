#![cfg(feature = "qwen4-qsa")]
//! Q07 parity tests: complete Qwen Sparse Attention block against the Q03 FP32
//! `qsa` fixture (full-sequence, prefix-limited stages, group boundaries,
//! continuation and reset).
//! Run with:
//!   cargo test --locked -p rustllm-kernels --release --features qwen4-qsa --test qsa_block

use rustllm_kernels::qwen4_qsa::{
    qsa_block_forward, QsaBlockConfig, QsaBlockState, QsaBlockWeights, QsaBlockWorkspace,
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
            _ => panic!("non-numeric leaf: {v}"),
        }
    }
    walk(v, &mut out);
    out
}

fn flatten_i32(v: &Value) -> Vec<i32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<i32>) {
        match v {
            Value::Number(n) => out.push(n.as_i64().unwrap() as i32),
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

struct Fixture {
    root: Value,
    config: QsaBlockConfig,
    weights_owned: Vec<Vec<f32>>,
}

impl Fixture {
    fn load() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/qwen4/fixtures/qsa.json");
        let root: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let c = &root["config"];
        let config = QsaBlockConfig {
            hidden_size: c["hidden_size"].as_u64().unwrap() as usize,
            num_heads: c["num_attention_heads"].as_u64().unwrap() as usize,
            num_kv_heads: c["num_key_value_heads"].as_u64().unwrap() as usize,
            head_dim: c["head_dim"].as_u64().unwrap() as usize,
            rotary_dim: (c["head_dim"].as_u64().unwrap() as f64
                * c["partial_rotary_factor"].as_f64().unwrap())
            .floor() as usize,
            rope_theta: c["rope_theta"].as_f64().unwrap() as f32,
            rms_eps: c["rms_norm_eps"].as_f64().unwrap() as f32,
            indexer_heads: c["indexer_n_heads"].as_u64().unwrap() as usize,
            indexer_kv_heads: c["indexer_kv_heads"].as_u64().unwrap() as usize,
            indexer_head_dim: c["indexer_head_dim"].as_u64().unwrap() as usize,
            group_size: c["indexer_compress_ratio"].as_u64().unwrap() as usize,
            token_budget: c["indexer_budget"].as_u64().unwrap() as usize,
            max_seq: 13,
        };
        let w = &root["weights"];
        let qk = flatten(&w["indexer.index_qk_proj.weight"]);
        let q_rows = config.indexer_heads * config.indexer_head_dim;
        let split = q_rows * config.hidden_size;
        let weights_owned = vec![
            flatten(&w["q_proj.weight"]),
            flatten(&w["k_proj.weight"]),
            flatten(&w["v_proj.weight"]),
            flatten(&w["o_proj.weight"]),
            flatten(&w["q_norm.weight"]),
            flatten(&w["k_norm.weight"]),
            qk[..split].to_vec(),
            qk[split..].to_vec(),
            flatten(&w["indexer.q_layernorm.weight"]),
            flatten(&w["indexer.k_layernorm.weight"]),
        ];
        Self { root, config, weights_owned }
    }

    fn weights(&self) -> QsaBlockWeights<'_> {
        QsaBlockWeights {
            q_proj: (&self.weights_owned[0][..]).into(),
            k_proj: (&self.weights_owned[1][..]).into(),
            v_proj: (&self.weights_owned[2][..]).into(),
            o_proj: (&self.weights_owned[3][..]).into(),
            q_norm: &self.weights_owned[4],
            k_norm: &self.weights_owned[5],
            indexer_q_proj: (&self.weights_owned[6][..]).into(),
            indexer_k_proj: (&self.weights_owned[7][..]).into(),
            indexer_q_norm: &self.weights_owned[8],
            indexer_k_norm: &self.weights_owned[9],
        }
    }

    fn hidden(&self, prefix_len: usize) -> Vec<f32> {
        let all = flatten(&self.root["inputs"]["hidden_states"]); // [13, hidden]
        all[..prefix_len * self.config.hidden_size].to_vec()
    }
}

fn row_at(v: &Value, t: usize) -> Vec<f32> {
    // [1, T, D] -> row t
    flatten(&v[0][t])
}

fn head_row_at(v: &Value, h: usize, t: usize) -> Vec<f32> {
    // [1, H, T, D] -> [h, t, :]
    flatten(&v[0][h][t])
}

#[test]
fn qsa_block_matches_q03_fixture_full_prefix_boundaries_continuation_reset() {
    let fx = Fixture::load();
    let cfg = fx.config;
    assert_eq!(cfg.head_dim, 8);
    assert_eq!(cfg.rotary_dim, 2);
    assert_eq!(cfg.selection_width(), 7);
    assert_eq!(cfg.group_budget(), 1);
    assert_eq!(cfg.max_groups(), 4);
    // Persistent state budget covers retained KV history + indexer groups/tail.
    let probe_state = QsaBlockState::new(cfg);
    assert_eq!(probe_state.state_bytes(), 1024);
    assert_eq!(cfg.kv_cache_bytes() + cfg.indexer_state_bytes(), 1024);
    drop(probe_state);

    // Real Qwen4-35B-A3B full-attention layer dimensions.
    let real = QsaBlockConfig {
        hidden_size: 2048,
        num_heads: 16,
        num_kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
        indexer_heads: 4,
        indexer_kv_heads: 1,
        indexer_head_dim: 128,
        group_size: 4,
        token_budget: 2048,
        max_seq: 2048,
    };
    assert_eq!(real.selection_width(), 2051);
    assert_eq!(real.kv_cache_bytes(), 8 * 1024 * 1024);
    assert_eq!(real.max_groups(), 512);
    assert_eq!(real.indexer_state_bytes(), (512 * 128 + 4 * (128 + 128)) * 4);

    let atol = fx.root["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fx.root["tolerance"]["fp32_cosine_min"].as_f64().unwrap();
    let weights = fx.weights();
    let full = &fx.root["expected"]["full"];
    let expected_selected = flatten_i32(&full["selected_indices"]);
    let expected_block_output = flatten(&full["block_output"]);
    let width = cfg.selection_width();
    let seq_len = 13usize;
    let h = cfg.hidden_size;

    // Full 13-token prefill: selected indices exact, outputs/stages match.
    let hidden_all = fx.hidden(seq_len);
    let mut state = QsaBlockState::new(cfg);
    let mut ws = QsaBlockWorkspace::new(cfg, seq_len);
    let mut out_all = vec![0.0f32; seq_len * h];
    let stages = qsa_block_forward(&mut state, &mut ws, &weights, &hidden_all, &mut out_all);
    assert_eq!(stages.selected_indices, expected_selected.as_slice());
    check("full block_output", stages.output, &expected_block_output, atol, cos_min);
    let _ = stages;
    assert_eq!(state.len(), seq_len);
    assert_eq!(state.num_complete_groups(), 3);
    assert_eq!(state.tail_len(), 1);
    assert!(ws.scratch_bytes() > 0);
    // No selected index may point into the future; every row keeps the budget
    // width and a query always selects itself.
    for t in 0..seq_len {
        let row = &expected_selected[t * width..(t + 1) * width];
        let valid: Vec<i32> = row.iter().copied().filter(|&x| x >= 0).collect();
        assert!(valid.iter().all(|&x| x <= t as i32), "future leak at {t}: {valid:?}");
        assert!(valid.contains(&(t as i32)), "query {t} did not select itself");
        assert!(row.iter().filter(|&&x| x >= 0).count() <= width);
    }

    // Prefix-limited runs: every stage row and dense attention-weight row must
    // match the fixture; outputs/selected indices must equal the full run row.
    for plen in 1..=seq_len {
        let t = plen - 1;
        let hidden = fx.hidden(plen);
        let mut st = QsaBlockState::new(cfg);
        let mut w = QsaBlockWorkspace::new(cfg, plen);
        let mut out = vec![0.0f32; plen * h];
        let stages = qsa_block_forward(&mut st, &mut w, &weights, &hidden, &mut out);
        let row_sel = &stages.selected_indices[t * width..(t + 1) * width];
        assert_eq!(row_sel, &expected_selected[t * width..(t + 1) * width], "prefix {plen} selected");
        assert_eq!(row_sel, &expected_selected[t * width..(t + 1) * width]);
        check(&format!("prefix {plen} block row"), &stages.output[t * h..(t + 1) * h], &flatten(&full["block_output"][0][t]), atol, cos_min);
        check("prefix/full block row", &stages.output[t * h..(t + 1) * h], &out_all[t * h..(t + 1) * h], atol, cos_min);
        // Compare both query heads explicitly through concatenated expected rows.
        let mut want_q = Vec::new();
        for head in 0..cfg.num_heads {
            want_q.extend_from_slice(&head_row_at(&full["query_rope"], head, t));
        }
        check(&format!("prefix {plen} query_rope all heads"), stages.last_query_rope, &want_q, atol, cos_min);
        check(&format!("prefix {plen} key_rope"), stages.last_key_rope, &head_row_at(&full["key_rope"], 0, t), atol, cos_min);
        check(&format!("prefix {plen} value"), stages.last_value, &head_row_at(&full["value"], 0, t), atol, cos_min);
        check(&format!("prefix {plen} gate"), stages.last_gate, &row_at(&full["gate"], t), atol, cos_min);
        let idx_q_want = flatten(&full["indexer_q"][0][t]);
        check(&format!("prefix {plen} indexer_q"), stages.last_indexer_q, &idx_q_want, atol, cos_min);
        check(&format!("prefix {plen} attention_output"), stages.last_attention_output, &row_at(&full["attention_output"], t), atol, cos_min);

        // Reconstruct the dense [heads, plen] attention-weight row from the
        // selected-slot weights and require unselected positions to be zero.
        let mut dense = vec![0.0f32; cfg.num_heads * plen];
        for head in 0..cfg.num_heads {
            for slot in 0..width {
                let idx = row_sel[slot];
                if idx >= 0 {
                    assert!((idx as usize) < plen);
                    dense[head * plen + idx as usize] = stages.last_attention_weights[head * width + slot];
                }
            }
            let want_row = flatten(&full["attention_weights"][0][head][t]);
            check(
                &format!("prefix {plen} attention weights head {head}"),
                &dense[head * plen..(head + 1) * plen],
                &want_row[..plen],
                atol,
                cos_min,
            );
        }
        assert_eq!(st.len(), plen);
        assert_eq!(st.num_complete_groups(), plen / cfg.group_size);
        assert_eq!(st.tail_len(), plen % cfg.group_size);
    }

    // Independent single-token continuations after prefix lengths 10, 11, 12,
    // including the token that completes the third compression group.
    for (plen, key) in [
        (10usize, "prefix_len_10_plus_token_10"),
        (11, "prefix_len_11_plus_token_11"),
        (12, "prefix_len_12_plus_token_12"),
    ] {
        let mut st = QsaBlockState::new(cfg);
        let mut w = QsaBlockWorkspace::new(cfg, 13);
        let mut out_pref = vec![0.0f32; plen * h];
        let stages = qsa_block_forward(&mut st, &mut w, &weights, &fx.hidden(plen), &mut out_pref);
        let _ = stages;
        let mut out_tok = vec![0.0f32; h];
        let stages = qsa_block_forward(&mut st, &mut w, &weights, &fx.hidden(plen + 1)[plen * h..(plen + 1) * h], &mut out_tok);
        let cont = &fx.root["expected"]["continuation"][key];
        assert_eq!(stages.selected_indices, flatten_i32(&cont["selected_indices"]).as_slice());
        check(&format!("continuation {key} output"), stages.output, &flatten(&cont["block_output_row"]), atol, cos_min);
        check(&format!("continuation {key} vs full"), stages.output, &out_all[plen * h..(plen + 1) * h], 1e-6, 0.999999);
        let _ = stages;
        assert_eq!(st.len(), plen + 1);
        assert_eq!(st.num_complete_groups(), (plen + 1) / cfg.group_size);
        assert_eq!(st.tail_len(), (plen + 1) % cfg.group_size);
    }

    // Pass-through zero-token call and reset determinism.
    let before_len = state.len();
    let stages = qsa_block_forward(&mut state, &mut ws, &weights, &[], &mut []);
    assert!(stages.selected_indices.is_empty());
    let _ = stages;
    assert_eq!(state.len(), before_len);
    state.reset();
    assert_eq!(state.len(), 0);
    assert_eq!(state.num_complete_groups(), 0);
    assert_eq!(state.tail_len(), 0);
    let mut ws_reset = QsaBlockWorkspace::new(cfg, seq_len);
    let mut out_reset = vec![0.0f32; seq_len * h];
    let stages = qsa_block_forward(&mut state, &mut ws_reset, &weights, &hidden_all, &mut out_reset);
    assert_eq!(stages.selected_indices, expected_selected.as_slice());
    check("reset full output", stages.output, &expected_block_output, atol, cos_min);
}
