#![allow(
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::vec_init_then_push,
    clippy::manual_clamp,
    clippy::len_without_is_empty,
    clippy::manual_checked_ops,
    clippy::manual_memcpy,
    clippy::large_enum_variant,
    clippy::chunks_exact_to_as_chunks,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::if_same_then_else,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]
//! Phase 4 speculative-decoding and KV-rollback verification tests

mod common;

use common::{dense_model_bytes, qwen2moe_bytes};
use rustllm_core::{
    argmax_logits, fill_sampling_distribution, sample_from_distribution,
    sample_token_with_history, verify_draft_stochastic_step, verify_greedy_logits,
    verify_greedy_penalized_step, verify_ngram_stochastic_step, AlignmentPolicy, Engine,
    EngineConfig, KvCacheDtype, Model, NgramIndex, RepackMode, Rng, SampleParams,
    SamplingScratch,
};
use rustllm_kernels::KernelBackend;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rustllm_spec_{}_{}_{}.gguf",
        std::process::id(),
        tag,
        n
    ))
}

fn load_bytes(bytes: &[u8], tag: &str) -> Model {
    let path = tmp_path(tag);
    fs::write(&path, bytes).unwrap();
    let model = Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let _ = fs::remove_file(&path);
    model
}

fn cfg(max_seq: usize, kv: KvCacheDtype) -> EngineConfig {
    EngineConfig {
        max_seq,
        kv_dtype: kv,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    }
}

fn baseline_greedy(model: &Model, prompt: &[u32], n: usize, kv: KvCacheDtype) -> Vec<u32> {
    let mut eng = Engine::new(model, cfg(prompt.len() + n + 8, kv)).unwrap();
    let vocab = model.config().n_vocab;
    let mut logits = vec![0.0f32; vocab];
    eng.prefill(prompt, &mut logits).unwrap();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let tok = argmax_logits(&logits);
        out.push(tok);
        if out.len() < n {
            eng.decode(tok, &mut logits).unwrap();
        }
    }
    out
}

fn spec_greedy_draft(
    target_model: &Model,
    draft_model: &Model,
    prompt: &[u32],
    n: usize,
    k_fixed: usize,
    kv: KvCacheDtype,
) -> Vec<u32> {
    let vocab = target_model.config().n_vocab;
    let max_seq = prompt.len() + n + 8;
    let mut target = Engine::new(target_model, cfg(max_seq, kv)).unwrap();
    let mut draft = Engine::new(draft_model, cfg(max_seq, kv)).unwrap();
    let mut target_logits = vec![0.0f32; vocab];
    let mut draft_logits = vec![0.0f32; vocab];
    let mut draft_tmp = vec![0.0f32; vocab];
    target.prefill(prompt, &mut target_logits).unwrap();
    draft.prefill(prompt, &mut draft_logits).unwrap();
    let mut draft_buf = [0u32; 8];
    let mut emitted = [0u32; 9];
    let mut verify_logits = vec![0.0f32; 8 * vocab];
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let remaining = n - out.len();
        let ctx_left = target.max_seq().saturating_sub(target.pos());
        let mut k = k_fixed.clamp(1, 8).min(remaining);
        if ctx_left >= 2 {
            k = k.min(ctx_left - 1);
        } else {
            k = 0;
        }
        if k == 0 {
            let tok = argmax_logits(&target_logits);
            out.push(tok);
            break;
        }
        let start = target.pos();
        for i in 0..k {
            let tok = argmax_logits(&draft_logits);
            draft_buf[i] = tok;
            if i + 1 < k {
                draft.decode(tok, &mut draft_logits).unwrap();
            }
        }
        target
            .verify_tokens(&draft_buf[..k], &mut verify_logits[..k * vocab])
            .unwrap();
        let r = verify_greedy_logits(
            &target_logits,
            &draft_buf[..k],
            &verify_logits[..k * vocab],
            &mut emitted,
        );
        let mut done = false;
        for i in 0..r.emitted {
            out.push(emitted[i]);
            if out.len() == n {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
        let y = emitted[r.accepted];
        target.truncate(start + r.accepted).unwrap();
        target.decode(y, &mut target_logits).unwrap();
        let already = if r.accepted == k {
            k.saturating_sub(1)
        } else {
            r.accepted
        };
        draft.truncate(start + already).unwrap();
        if r.accepted < k {
            draft.decode(y, &mut draft_logits).unwrap();
        } else {
            draft.decode(draft_buf[k - 1], &mut draft_tmp).unwrap();
            draft.decode(y, &mut draft_logits).unwrap();
        }
    }
    out
}

fn spec_greedy_ngram(
    model: &Model,
    prompt: &[u32],
    n: usize,
    ngram: usize,
    max_draft: usize,
    kv: KvCacheDtype,
) -> Vec<u32> {
    let vocab = model.config().n_vocab;
    let max_seq = prompt.len() + n + 8;
    let mut eng = Engine::new(model, cfg(max_seq, kv)).unwrap();
    let mut logits = vec![0.0f32; vocab];
    eng.prefill(prompt, &mut logits).unwrap();
    let mut index = NgramIndex::try_new(max_seq + 1, ngram).unwrap();
    for &t in prompt {
        index.push(t);
    }
    let mut draft = [0u32; 8];
    let mut emitted = [0u32; 9];
    let mut verify_logits = vec![0.0f32; max_draft.max(1).min(8) * vocab];
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let remaining = n - out.len();
        let ctx_left = eng.max_seq().saturating_sub(eng.pos());
        let mut k = index.propose(&mut draft);
        k = k.min(max_draft).min(remaining);
        if ctx_left >= 2 {
            k = k.min(ctx_left - 1);
        } else {
            k = 0;
        }
        if k == 0 {
            let tok = argmax_logits(&logits);
            out.push(tok);
            if out.len() == n {
                break;
            }
            index.push(tok);
            if ctx_left == 0 {
                break;
            }
            eng.decode(tok, &mut logits).unwrap();
            continue;
        }
        let start = eng.pos();
        eng.verify_tokens(&draft[..k], &mut verify_logits[..k * vocab])
            .unwrap();
        let r = verify_greedy_logits(&logits, &draft[..k], &verify_logits[..k * vocab], &mut emitted);
        let mut done = false;
        for i in 0..r.emitted {
            out.push(emitted[i]);
            if out.len() == n {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
        for i in 0..r.emitted {
            index.push(emitted[i]);
        }
        let y = emitted[r.accepted];
        eng.truncate(start + r.accepted).unwrap();
        eng.decode(y, &mut logits).unwrap();
    }
    out
}

#[test]
fn dense_speculative_greedy_parity_f16_and_q8() {
    let target_bytes = dense_model_bytes(0x1111, 64, 128, 2, 2, 32, false);
    let draft_bytes = dense_model_bytes(0x7777, 64, 128, 2, 2, 32, false);
    let target = load_bytes(&target_bytes, "dense_target");
    let draft = load_bytes(&draft_bytes, "dense_draft");
    let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let n = 20usize;
    for kv in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
        let base = baseline_greedy(&target, &prompt, n, kv);
        let spec = spec_greedy_draft(&target, &draft, &prompt, n, 4, kv);
        assert_eq!(spec, base, "draft-model greedy mismatch ({kv:?})");
        let ngram = spec_greedy_ngram(&target, &prompt, n, 2, 4, kv);
        assert_eq!(ngram, base, "ngram greedy mismatch ({kv:?})");
    }
}

#[test]
fn moe_target_dense_draft_greedy_parity() {
    let target = load_bytes(&qwen2moe_bytes(false), "moe_target");
    let draft_bytes = dense_model_bytes(0x4242, 64, 128, 2, 2, 32, false);
    let draft = load_bytes(&draft_bytes, "dense_draft_for_moe");
    let prompt = [1u32, 2, 3, 4];
    let n = 10usize;
    for kv in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
        let base = baseline_greedy(&target, &prompt, n, kv);
        let spec = spec_greedy_draft(&target, &draft, &prompt, n, 3, kv);
        assert_eq!(spec, base, "MoE target draft-model greedy mismatch ({kv:?})");
    }
}

#[test]
fn engine_kv_rollback_logits_exact_f16_and_q8() {
    let bytes = dense_model_bytes(0x9090, 64, 128, 2, 2, 32, false);
    let model = load_bytes(&bytes, "kv_rollback");
    let vocab = model.config().n_vocab;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let continuation = [5u32, 9, 17, 3, 22, 11, 1, 29];
    let dummy = [7u32, 8, 9, 10, 11];
    let mut logits = vec![0.0f32; vocab];
    let mut verify_logits = vec![0.0f32; dummy.len() * vocab];
    for kv in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
        let mut base = Engine::new(&model, cfg(64, kv)).unwrap();
        let mut rolled = Engine::new(&model, cfg(64, kv)).unwrap();
        let mut base_logits = vec![0.0f32; vocab];
        let mut rolled_logits = vec![0.0f32; vocab];
        base.prefill(&prompt, &mut base_logits).unwrap();
        rolled.prefill(&prompt, &mut rolled_logits).unwrap();
        base_logits.copy_from_slice(&rolled_logits);
        // Append beyond the 32-token Q8_0 group boundary, then roll back.
        rolled
            .verify_tokens(&dummy, &mut verify_logits[..dummy.len() * vocab])
            .unwrap();
        rolled.truncate(prompt.len()).unwrap();
        for &tok in &continuation {
            base.decode(tok, &mut logits).unwrap();
            base_logits.copy_from_slice(&logits);
            rolled.decode(tok, &mut rolled_logits).unwrap();
            assert_eq!(
                base_logits, rolled_logits,
                "logit divergence after KV rollback ({kv:?}, token {tok})"
            );
        }
        assert_eq!(base.pos(), rolled.pos());
    }
}

#[test]
fn stochastic_verification_distribution_matches_target() {
    let vocab = 8usize;
    let target_logits = [1.4f32, 0.7, 0.2, -0.4, -1.0, 0.05, -0.2, 0.5];
    let draft_logits = [0.1f32, 1.1, 0.3, 0.4, -0.5, -0.3, 0.2, -0.2];
    let params = SampleParams {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 42,
    };
    let mut scratch = SamplingScratch::new(vocab);
    let mut p_true = vec![0.0f32; vocab];
    let mut q_dist = vec![0.0f32; vocab];
    let mut tmp = vec![0.0f32; vocab];
    let _ = fill_sampling_distribution(&target_logits, None, &params, &mut scratch, &mut p_true);
    let _ = fill_sampling_distribution(&draft_logits, None, &params, &mut scratch, &mut q_dist);
    let psum: f32 = p_true.iter().sum();
    assert!((psum - 1.0).abs() < 1e-5);
    let qsum: f32 = q_dist.iter().sum();
    assert!((qsum - 1.0).abs() < 1e-5);
    let target_after = target_logits;
    let trials = 30_000usize;
    let mut history: Vec<u32> = Vec::with_capacity(8);
    let mut p_buf = vec![0.0f32; vocab];
    let mut res_buf = vec![0.0f32; vocab];
    let mut emitted = [0u32; 9];

    // Draft-model stochastic verification (draft distribution q).
    let mut target_rng = Rng::new(123456);
    let mut draft_rng = Rng::new(987654);
    let mut counts = vec![0usize; vocab];
    for _ in 0..trials {
        history.clear();
        let x = sample_from_distribution(&q_dist, &mut draft_rng);
        let r = verify_draft_stochastic_step(
            &target_logits,
            &[x],
            &q_dist,
            &target_after,
            &params,
            &mut scratch,
            &mut history,
            &mut target_rng,
            &mut p_buf,
            &mut res_buf,
            &mut emitted,
        )
        .unwrap();
        assert!(r.emitted >= 1);
        counts[emitted[0] as usize] += 1;
    }
    let mut tvd = 0.0f32;
    let mut chi2 = 0.0f64;
    for i in 0..vocab {
        let emp = counts[i] as f32 / trials as f32;
        tvd += (emp - p_true[i]).abs() * 0.5;
        let exp = p_true[i] as f64 * trials as f64;
        chi2 += (counts[i] as f64 - exp).powi(2) / exp;
    }
    assert!(tvd < 0.015, "draft stochastic TVD too high: {tvd}");
    assert!(chi2 < 35.0, "draft stochastic chi2 too high: {chi2}");

    // N-gram deterministic delta proposal verification.
    let mut target_rng2 = Rng::new(555);
    let mut counts2 = vec![0usize; vocab];
    for _ in 0..trials {
        history.clear();
        let r = verify_ngram_stochastic_step(
            &target_logits,
            &[1u32],
            &target_after,
            &params,
            &mut scratch,
            &mut history,
            &mut target_rng2,
            &mut tmp,
            &mut emitted,
        )
        .unwrap();
        assert!(r.emitted >= 1);
        counts2[emitted[0] as usize] += 1;
    }
    let mut tvd2 = 0.0f32;
    let mut chi22 = 0.0f64;
    for i in 0..vocab {
        let emp = counts2[i] as f32 / trials as f32;
        tvd2 += (emp - p_true[i]).abs() * 0.5;
        let exp = p_true[i] as f64 * trials as f64;
        chi22 += (counts2[i] as f64 - exp).powi(2) / exp;
    }
    assert!(tvd2 < 0.015, "delta stochastic TVD too high: {tvd2}");
    assert!(chi22 < 35.0, "delta stochastic chi2 too high: {chi22}");
}

#[test]
fn real_model_speculative_greedy_parity() {
    let path = std::env::var("RUSTLLM_TEST_MODEL").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        )
        .to_string()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping real-model speculative parity test: model not found at {path}");
        return;
    }
    let model =
        Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Off).expect("load model");
    let prompt: &[u32] = match model.config().arch {
        rustllm_core::Architecture::Llama | rustllm_core::Architecture::Mixtral => {
            &[504, 3575, 282, 4649, 314]
        }
        _ => &[785, 6722, 315, 9625, 374],
    };
    let n = 10usize;
    for kv in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
        let base = baseline_greedy(&model, prompt, n, kv);
        let draft = spec_greedy_draft(&model, &model, prompt, n, 4, kv);
        assert_eq!(draft, base, "real-model draft speculative mismatch ({kv:?})");
        let ngram = spec_greedy_ngram(&model, prompt, n, 2, 4, kv);
        assert_eq!(ngram, base, "real-model ngram speculative mismatch ({kv:?})");
    }
}

#[test]
fn greedy_penalized_verification_matches_sequential_target() {
    let vocab = 8usize;
    let rows: [[f32; 8]; 4] = [
        [1.2, 0.9, 0.4, -0.3, -1.0, 0.1, 0.6, 0.2],
        [0.3, 1.1, 0.8, -0.2, 0.5, -0.7, 0.9, 0.0],
        [0.7, 0.2, 1.3, 0.6, -0.5, 0.4, 0.1, -0.9],
        [0.1, 0.4, 0.2, 1.5, 0.8, -0.2, 0.3, 0.7],
    ];
    let params = SampleParams {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        repeat_penalty: 1.35,
        repeat_last_n: 4,
        presence_penalty: 0.25,
        frequency_penalty: 0.15,
        seed: 7,
    };
    let initial: Vec<u32> = vec![0, 2, 2, 5];
    let mut scratch = SamplingScratch::new(vocab);
    let mut seq = Vec::new();
    let mut hist = initial.clone();
    for row in rows.iter() {
        let mut rng = Rng::new(1);
        let tok = sample_token_with_history(row, &hist, &params, &mut scratch, &mut rng);
        seq.push(tok);
        hist.push(tok);
    }
    let draft = [seq[0], seq[1], seq[2]];
    let target_after: Vec<f32> = rows[1..4].iter().flatten().copied().collect();
    let mut p_buf = vec![0.0f32; vocab];
    let mut emitted = [0u32; 4];
    let mut verify_hist = initial.clone();
    let r = verify_greedy_penalized_step(
        &rows[0],
        &draft,
        &target_after,
        &params,
        &mut scratch,
        &mut verify_hist,
        &mut p_buf,
        &mut emitted,
    )
    .unwrap();
    assert_eq!((r.accepted, r.emitted), (3, 4));
    assert_eq!(&emitted[..4], &seq[..]);
    assert_eq!(verify_hist, hist);

    // Forced mismatch at the second draft token: first token accepted, then
    // the correction must be the sequential penalized target token.
    let wrong = (seq[1] + 1) % vocab as u32;
    let draft_bad = [seq[0], wrong, seq[2]];
    let mut verify_hist2 = initial.clone();
    let mut emitted2 = [0u32; 4];
    let r2 = verify_greedy_penalized_step(
        &rows[0],
        &draft_bad,
        &target_after,
        &params,
        &mut scratch,
        &mut verify_hist2,
        &mut p_buf,
        &mut emitted2,
    )
    .unwrap();
    assert_eq!((r2.accepted, r2.emitted), (1, 2));
    assert_eq!(&emitted2[..2], &[seq[0], seq[1]]);
    let mut expected_hist2 = initial.clone();
    expected_hist2.extend_from_slice(&[seq[0], seq[1]]);
    assert_eq!(verify_hist2, expected_hist2);
}
