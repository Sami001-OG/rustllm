#![cfg(feature = "qwen4")]
//! I01 tiny complete Qwen4 model test: full forward through both attention
//! types, PLE, hyper-connections, routed/shared MoE, final mixer and lm_head
//! compared to the independent `docs/qwen4/fixtures/model.json` fixture.
//! Run with:
//!   cargo test --locked -p rustllm-core --release --features qwen4 --test qwen4_model

mod common;

use common::qwen4_model::{flatten_f32, flatten_u32, load_json, FixtureModel};
use rustllm_core::{
    sample_token, CoreError, Qwen4Model, Qwen4RuntimeState, Rng, SampleParams, SamplingScratch,
};
use serde_json::Value;
use std::path::PathBuf;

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

fn check_layers(
    label: &str,
    got: &[f32],
    expected: &Value,
    tokens: usize,
    cfg: &rustllm_core::Qwen4Config,
    atol: f32,
    cos_min: f64,
) {
    let hc_dim = cfg.hc_dim;
    let want = flatten_f32(expected);
    assert_eq!(got.len(), cfg.n_layers * tokens * hc_dim, "{label}: trace len");
    for layer in 0..cfg.n_layers {
        let start = layer * tokens * hc_dim;
        let end = start + tokens * hc_dim;
        check(
            &format!("{label} layer {layer}"),
            &got[start..end],
            &want[start..end],
            atol,
            cos_min,
        );
    }
}

fn run_recorded(
    model: &Qwen4Model<'_>,
    runtime: &mut Qwen4RuntimeState,
    tokens: &[u32],
    logits_out: &mut [f32],
    trace: &mut [f32],
    total_tokens: usize,
) {
    let hc_dim = model.config().hc_dim;
    let vocab = model.config().n_vocab;
    assert_eq!(logits_out.len(), tokens.len() * vocab);
    let mut observer = |layer: usize, start: usize, hyper: &[f32]| {
        let dst = layer * total_tokens * hc_dim + start * hc_dim;
        trace[dst..dst + hyper.len()].copy_from_slice(hyper);
    };
    model
        .forward_chunk(runtime, tokens, logits_out, Some(&mut observer))
        .unwrap();
}

fn sample_greedy(logits: &[f32], vocab: usize, tokens: usize) -> Vec<u32> {
    let mut sampling = SamplingScratch::new(vocab);
    let mut rng = Rng::new(42);
    let params = SampleParams::default();
    let mut out = Vec::with_capacity(tokens);
    for t in 0..tokens {
        out.push(sample_token(
            &logits[t * vocab..(t + 1) * vocab],
            &params,
            &mut sampling,
            &mut rng,
        ));
    }
    out
}

#[test]
fn qwen4_tiny_complete_model_matches_independent_fixture() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/qwen4/fixtures/model.json");
    let fx = load_json(&path);
    let owned = FixtureModel::from_value(&fx);
    let atol = fx["tolerance"]["fp32_max_abs"].as_f64().unwrap() as f32;
    let cos_min = fx["tolerance"]["fp32_cosine_min"].as_f64().unwrap();

    let tokens_full = flatten_u32(&fx["inputs"]["tokens_full"]);
    let tokens_prefix = flatten_u32(&fx["inputs"]["tokens_prefix"]);
    let prefix_len = fx["inputs"]["prefix_length"].as_u64().unwrap() as usize;
    let mut cont_tokens = Vec::new();
    for row in fx["inputs"]["continuation_tokens"].as_array().unwrap() {
        cont_tokens.push(row[0].as_u64().unwrap() as u32);
    }
    assert_eq!(tokens_full.len(), 7);
    assert_eq!(prefix_len, 5);
    assert_eq!(&tokens_full[..prefix_len], tokens_prefix.as_slice());
    assert_eq!(&tokens_full[prefix_len..], cont_tokens.as_slice());

    owned.with_model(|model, cfg| {
        let vocab = cfg.n_vocab;
        let total = tokens_full.len();
        let hc_dim = cfg.hc_dim;

        // Full-sequence reference comparison with per-layer tracking.
        let mut rt_full = Qwen4RuntimeState::new(cfg, cfg.n_ctx_train, total).unwrap();
        let mut logits_full = vec![0.0f32; total * vocab];
        let mut trace_full = vec![0.0f32; cfg.n_layers * total * hc_dim];
        run_recorded(
            model,
            &mut rt_full,
            &tokens_full,
            &mut logits_full,
            &mut trace_full,
            total,
        );
        assert_eq!(rt_full.position(), total);
        let exp_full = &fx["expected"]["full"];
        check_layers(
            "full",
            &trace_full,
            &exp_full["layer_outputs"],
            total,
            cfg,
            atol,
            cos_min,
        );
        check(
            "full logits",
            &logits_full,
            &flatten_f32(&exp_full["logits"]),
            atol,
            cos_min,
        );
        let exp_greedy = flatten_u32(&exp_full["greedy_tokens"]);
        assert_eq!(sample_greedy(&logits_full, vocab, total), exp_greedy);

        // Split prefill (2 + 3) then two single-token incremental decodes
        // through the same runtime state/workspaces, with a 3-token scratch
        // batch cap to exercise chunk boundaries.
        let mut rt_split = Qwen4RuntimeState::new(cfg, cfg.n_ctx_train, 3).unwrap();
        let mut logits_split = vec![0.0f32; total * vocab];
        let mut trace_split = vec![0.0f32; cfg.n_layers * total * hc_dim];
        let mut pos = 0usize;
        for &n in &[2usize, 3usize, 1, 1] {
            let end = pos + n;
            let tok = &tokens_full[pos..end];
            run_recorded(
                model,
                &mut rt_split,
                tok,
                &mut logits_split[pos * vocab..end * vocab],
                &mut trace_split,
                total,
            );
            pos = end;
            assert_eq!(rt_split.position(), pos);
        }
        assert_eq!(pos, total);
        check_layers(
            "split vs fixture full",
            &trace_split,
            &exp_full["layer_outputs"],
            total,
            cfg,
            atol,
            cos_min,
        );
        check(
            "split vs fixture full logits",
            &logits_split,
            &flatten_f32(&exp_full["logits"]),
            atol,
            cos_min,
        );
        check(
            "split vs single-chunk logits",
            &logits_split,
            &logits_full,
            1e-5,
            0.999999,
        );
        assert_eq!(sample_greedy(&logits_split, vocab, total), exp_greedy);

        // Dedicated prefix chunk run compared to the independent prefix
        // fixture, then incremental continuation rows.
        let mut rt_prefix = Qwen4RuntimeState::new(cfg, cfg.n_ctx_train, prefix_len).unwrap();
        let mut logits_pref = vec![0.0f32; prefix_len * vocab];
        let mut trace_pref = vec![0.0f32; cfg.n_layers * prefix_len * hc_dim];
        run_recorded(
            model,
            &mut rt_prefix,
            &tokens_prefix,
            &mut logits_pref,
            &mut trace_pref,
            prefix_len,
        );
        let exp_prefix = &fx["expected"]["prefix"];
        check_layers(
            "prefix",
            &trace_pref,
            &exp_prefix["layer_outputs"],
            prefix_len,
            cfg,
            atol,
            cos_min,
        );
        check(
            "prefix logits",
            &logits_pref,
            &flatten_f32(&exp_prefix["logits"]),
            atol,
            cos_min,
        );
        assert_eq!(
            sample_greedy(&logits_pref, vocab, prefix_len),
            flatten_u32(&exp_prefix["greedy_tokens"])
        );

        // Continue the prefix runtime one token at a time and compare each new
        // row to both the full fixture and the split runtime.
        let mut logits_step = vec![0.0f32; total * vocab];
        let mut trace_step = vec![0.0f32; cfg.n_layers * total * hc_dim];
        logits_step[..prefix_len * vocab].copy_from_slice(&logits_pref);
        for layer in 0..cfg.n_layers {
            let src = layer * prefix_len * hc_dim;
            let dst = layer * total * hc_dim;
            trace_step[dst..dst + prefix_len * hc_dim]
                .copy_from_slice(&trace_pref[src..src + prefix_len * hc_dim]);
        }
        for (idx, &tok) in cont_tokens.iter().enumerate() {
            let position = prefix_len + idx;
            run_recorded(
                model,
                &mut rt_prefix,
                &[tok],
                &mut logits_step[position * vocab..(position + 1) * vocab],
                &mut trace_step,
                total,
            );
            assert_eq!(rt_prefix.position(), position + 1);
        }
        check_layers(
            "prefix+incremental",
            &trace_step,
            &exp_full["layer_outputs"],
            total,
            cfg,
            atol,
            cos_min,
        );
        check(
            "prefix+incremental logits",
            &logits_step,
            &flatten_f32(&exp_full["logits"]),
            atol,
            cos_min,
        );
        check(
            "prefix+incremental vs full runtime logits",
            &logits_step[prefix_len * vocab..],
            &logits_full[prefix_len * vocab..],
            1e-5,
            0.999999,
        );
        assert_eq!(sample_greedy(&logits_step, vocab, total), exp_greedy);

        // Reset restores a fresh run matching the prefix fixture.
        rt_prefix.reset();
        let mut logits_reset = vec![0.0f32; prefix_len * vocab];
        let mut trace_reset = vec![0.0f32; cfg.n_layers * prefix_len * hc_dim];
        run_recorded(
            model,
            &mut rt_prefix,
            &tokens_prefix,
            &mut logits_reset,
            &mut trace_reset,
            prefix_len,
        );
        check(
            "reset prefix logits",
            &logits_reset,
            &logits_pref,
            1e-5,
            0.999999,
        );

        // Pre-mutation validation: bad token/logits length leaves state intact.
        let mut rt_bad = Qwen4RuntimeState::new(cfg, cfg.n_ctx_train, 1).unwrap();
        let mut one_logits = vec![0.0f32; vocab];
        assert!(matches!(
            model.forward_chunk(&mut rt_bad, &[vocab as u32], &mut one_logits, None),
            Err(CoreError::InvalidToken { .. })
        ));
        assert_eq!(rt_bad.position(), 0);
        let mut short_logits = vec![0.0f32; vocab - 1];
        assert!(matches!(
            model.forward_chunk(&mut rt_bad, &[tokens_full[0]], &mut short_logits, None),
            Err(CoreError::Format(_))
        ));
        assert_eq!(rt_bad.position(), 0);
    });
}
