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
//! Zero heap allocations during steady-state speculative decoding: drafting,
//! batched target verification, rejection sampling, KV rollback, n-gram
//! proposal and sampling helpers.

mod common;

use common::dense_model_bytes;
use rustllm_core::{
    argmax_logits, fill_sampling_distribution, sample_from_distribution, verify_draft_stochastic_step,
    verify_greedy_logits, AlignmentPolicy, Engine, EngineConfig, KvCacheDtype, Model, NgramIndex,
    RepackMode, Rng, SampleParams, SamplingScratch,
};
use rustllm_kernels::KernelBackend;
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static DIAG: AtomicBool = AtomicBool::new(false);
static IN_HOOK: AtomicBool = AtomicBool::new(false);

#[inline(never)]
unsafe fn note_alloc(layout: Layout) {
    if !DIAG.load(Ordering::Relaxed) || IN_HOOK.swap(true, Ordering::AcqRel) {
        return;
    }
    let bt = std::backtrace::Backtrace::force_capture();
    eprintln!("DIAG_ALLOC size={} align={}\n{:?}", layout.size(), layout.align(), bt);
    IN_HOOK.store(false, Ordering::Release);
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !IN_HOOK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            note_alloc(layout);
        }
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !IN_HOOK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            note_alloc(layout);
        }
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !IN_HOOK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            note_alloc(layout);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn speculative_draft_verify_reject_rollback_is_zero_allocation() {
    let tag = std::process::id();
    let target_path = std::env::temp_dir().join(format!("rustllm_specza_target_{tag}.gguf"));
    let draft_path = std::env::temp_dir().join(format!("rustllm_specza_draft_{tag}.gguf"));
    fs::write(
        &target_path,
        dense_model_bytes(0x1234, 64, 128, 2, 2, 32, false),
    )
    .unwrap();
    fs::write(
        &draft_path,
        dense_model_bytes(0x5678, 64, 128, 2, 2, 32, false),
    )
    .unwrap();
    let target_model =
        Model::load_with_repack(&target_path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let draft_model =
        Model::load_with_repack(&draft_path, AlignmentPolicy::Gguf, RepackMode::Off).unwrap();
    let vocab = target_model.config().n_vocab;
    let max_seq = 96usize;
    let cfg = EngineConfig {
        max_seq,
        kv_dtype: KvCacheDtype::Q8_0,
        backend: KernelBackend::Auto,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let mut target = Engine::new(&target_model, cfg.clone()).unwrap();
    let mut draft = Engine::new(&draft_model, cfg).unwrap();
    let prompt = [1u32, 2, 3, 4, 5, 6];
    let mut target_logits = vec![0.0f32; vocab];
    let mut draft_logits = vec![0.0f32; vocab];
    let mut draft_tmp = vec![0.0f32; vocab];
    let mut verify_logits = vec![0.0f32; 8 * vocab];
    let mut draft_buf = [0u32; 8];
    let mut emitted = [0u32; 9];
    let mut history: Vec<u32> = Vec::with_capacity(128);
    for &t in &prompt {
        history.push(t);
    }
    let mut sample_scratch = SamplingScratch::new(vocab);
    let mut rng = Rng::new(42);
    let mut draft_rng = Rng::new(99);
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
    let mut p_buf = vec![0.0f32; vocab];
    let mut res_buf = vec![0.0f32; vocab];
    let mut q_dist = vec![0.0f32; vocab];
    let mut index = NgramIndex::try_new(max_seq + 1, 2).unwrap();
    for &t in &prompt {
        index.push(t);
    }

    // Warmup: fault all pages / code paths before measuring.
    target.prefill(&prompt, &mut target_logits).unwrap();
    draft.prefill(&prompt, &mut draft_logits).unwrap();
    target.reset();
    draft.reset();

    DIAG.store(true, Ordering::SeqCst);
    let before = ALLOCS.load(Ordering::SeqCst);
    let mut marks = [0usize; 40];
    let mut labels = [""; 40];
    let mut mi = 0usize;
    macro_rules! mark {
        ($label:expr) => {{
            marks[mi] = ALLOCS.load(Ordering::SeqCst);
            labels[mi] = $label;
            mi += 1;
        }};
    }
    mark!("before");
    history.clear();
    for &t in &prompt {
        history.push(t);
    }
    target.prefill(&prompt, &mut target_logits).unwrap();
    mark!("target_prefill");
    draft.prefill(&prompt, &mut draft_logits).unwrap();
    mark!("draft_prefill");
    // n-gram proposal on repeated history (zero RAM helper path).
    index.propose(&mut draft_buf);
    mark!("propose");
    // Draft + batched verify + rejection/correction + synchronous rollback.
    for _step in 0..4 {
        let k = 3usize;
        let start = target.pos();
        let committed_len = history.len();
        for i in 0..k {
            let tok = argmax_logits(&draft_logits);
            draft_buf[i] = tok;
            history.push(tok);
            if i + 1 < k {
                draft.decode(tok, &mut draft_logits).unwrap();
            }
        }
        mark!("draft_drafts_decode");
        history.truncate(committed_len);
        target
            .verify_tokens(&draft_buf[..k], &mut verify_logits[..k * vocab])
            .unwrap();
        mark!("target_verify_tokens");
        let r = verify_greedy_logits(
            &target_logits,
            &draft_buf[..k],
            &verify_logits[..k * vocab],
            &mut emitted,
        );
        mark!("verify_greedy");
        for i in 0..r.emitted {
            history.push(emitted[i]);
        }
        let y = emitted[r.accepted];
        target.truncate(start + r.accepted).unwrap();
        mark!("target_truncate");
        target.decode(y, &mut target_logits).unwrap();
        mark!("target_decode");
        let already = if r.accepted == k { k - 1 } else { r.accepted };
        draft.truncate(start + already).unwrap();
        mark!("draft_truncate");
        if r.accepted < k {
            draft.decode(y, &mut draft_logits).unwrap();
            mark!("draft_decode_reject");
        } else {
            draft.decode(draft_buf[k - 1], &mut draft_tmp).unwrap();
            mark!("draft_decode_accept1");
            draft.decode(y, &mut draft_logits).unwrap();
            mark!("draft_decode_accept2");
        }
    }
    // Explicit forced rejection: wrong token against target argmax, then
    // rollback and consume the target correction token.
    let start = target.pos();
    let right = argmax_logits(&target_logits);
    let wrong = (right + 1) % vocab as u32;
    draft_buf[0] = wrong;
    target
        .verify_tokens(&draft_buf[..1], &mut verify_logits[..vocab])
        .unwrap();
    mark!("forced_verify_tokens");
    let r = verify_greedy_logits(&target_logits, &draft_buf[..1], &verify_logits[..vocab], &mut emitted);
    assert_eq!(r.accepted, 0);
    mark!("forced_verify_greedy");
    target.truncate(start).unwrap();
    target.decode(emitted[0], &mut target_logits).unwrap();
    mark!("forced_truncate_decode");
    // Stochastic helpers (distribution fill, sampling, rejection residual).
    let _ = fill_sampling_distribution(
        &target_logits,
        Some(&history),
        &params,
        &mut sample_scratch,
        &mut p_buf,
    );
    let _ = fill_sampling_distribution(
        &draft_logits,
        Some(&history),
        &params,
        &mut sample_scratch,
        &mut q_dist,
    );
    mark!("sampling_distributions");
    let x = sample_from_distribution(&q_dist, &mut draft_rng);
    mark!("sample_from_distribution");
    history.clear();
    for &t in &prompt {
        history.push(t);
    }
    let _ = verify_draft_stochastic_step(
        &target_logits,
        &[x],
        &q_dist,
        &verify_logits[..vocab],
        &params,
        &mut sample_scratch,
        &mut history,
        &mut rng,
        &mut p_buf,
        &mut res_buf,
        &mut emitted,
    )
    .unwrap();
    mark!("verify_draft_stochastic");
    let _ = draft_rng.next_u64();
    let after = ALLOCS.load(Ordering::SeqCst);
    DIAG.store(false, Ordering::SeqCst);
    mark!("after");
    if after - before != 0 {
        for i in 1..mi {
            let d = marks[i] - marks[i - 1];
            if d != 0 {
                eprintln!("ALLOC_SEG: {} -> {} delta={}", labels[i - 1], labels[i], d);
            }
        }
    }
    assert_eq!(
        after - before,
        0,
        "speculative draft/verify/reject/rollback allocated {} time(s)",
        after - before
    );
    drop(target);
    drop(draft);
    drop(target_model);
    drop(draft_model);
    let _ = fs::remove_file(&target_path);
    let _ = fs::remove_file(&draft_path);
}
