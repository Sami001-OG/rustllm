//! Synthetic GGUF fixtures for low-bit formats (TQ1_0, TQ2_0, Q2_K, Q3_K,
//! IQ4_NL, IQ4_XS): views, scalar-vs-SIMD dequantization parity, and tiny
//! ternary forward-pass accuracy tests (no external model downloads required).

use rustllm_core::{
    default_pack_path, write_pack_file, AlignmentPolicy, Engine, EngineConfig, GgufFile,
    KvCacheDtype, Model, RepackMode, TensorType,
};
use rustllm_kernels::{
    dequantize_raw, matmul_multi, matvec, scalar, ComputeContext, KernelBackend, MatWeight,
    QuantScratch,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rustllm_lowbit_{}_{}_{}.gguf", std::process::id(), tag, n))
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn kv_begin(buf: &mut Vec<u8>, key: &str, ty: u32) {
    put_str(buf, key);
    buf.extend_from_slice(&ty.to_le_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

fn lcg(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

/// Build a valid GGUF v3 file with arbitrary tensors.
fn build_gguf(meta: &[(String, u32, Vec<u8>)], tensors: &[(String, Vec<u64>, TensorType, Vec<u8>)]) -> Vec<u8> {
    let mut meta_bytes = Vec::new();
    for (k, ty, v) in meta {
        kv_begin(&mut meta_bytes, k, *ty);
        meta_bytes.extend_from_slice(v);
    }
    // Compute aligned data offsets.
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0usize;
    for (_, _, _, data) in tensors {
        cursor = align_up(cursor, 32);
        offsets.push(cursor);
        cursor += data.len();
    }
    let mut infos = Vec::new();
    for (i, (name, dims, ty, _)) in tensors.iter().enumerate() {
        put_str(&mut infos, name);
        infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            infos.extend_from_slice(&d.to_le_bytes());
        }
        infos.extend_from_slice(&ty.ggml_id().to_le_bytes());
        infos.extend_from_slice(&(offsets[i] as u64).to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    out.extend_from_slice(&meta_bytes);
    out.extend_from_slice(&infos);
    let data_start = align_up(out.len(), 32);
    let data_len = offsets.last().map(|&o| o + tensors.last().unwrap().3.len()).unwrap_or(0);
    out.resize(data_start + data_len, 0);
    for (i, (_, _, _, data)) in tensors.iter().enumerate() {
        let off = data_start + offsets[i];
        out[off..off + data.len()].copy_from_slice(data);
    }
    out
}

fn llm_meta() -> Vec<(String, u32, Vec<u8>)> {
    vec![
        ("general.architecture".into(), 8, {
            let mut b = Vec::new();
            put_str(&mut b, "llama");
            b
        }),
        ("llama.block_count".into(), 4, 1u32.to_le_bytes().to_vec()),
        ("llama.embedding_length".into(), 4, 256u32.to_le_bytes().to_vec()),
        ("llama.feed_forward_length".into(), 4, 256u32.to_le_bytes().to_vec()),
        ("llama.attention.head_count".into(), 4, 4u32.to_le_bytes().to_vec()),
        ("llama.attention.head_count_kv".into(), 4, 2u32.to_le_bytes().to_vec()),
        ("llama.rope.dimension_count".into(), 4, 64u32.to_le_bytes().to_vec()),
        ("llama.rope.freq_base".into(), 6, 10_000.0f32.to_le_bytes().to_vec()),
        ("llama.attention.layer_norm_rms_epsilon".into(), 6, 1e-5f32.to_le_bytes().to_vec()),
        ("llama.context_length".into(), 4, 64u32.to_le_bytes().to_vec()),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
    ]
}

/// Build deterministic packed weight bytes for a low-bit test tensor.
fn make_weight_bytes(ty: TensorType, rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
    let nb = cols / ty.block_elems().unwrap();
    let bb = ty.block_bytes().unwrap();
    let mut out = vec![0u8; rows * nb * bb];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bb;
            let blk = &mut out[off..off + bb];
            match ty {
                TensorType::TQ1_0 => {
                    for v in &mut blk[0..52] {
                        *v = (lcg(state) & 0xff) as u8;
                    }
                    blk[52..54].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.02).to_le_bytes());
                }
                TensorType::TQ2_0 => {
                    for v in &mut blk[0..64] {
                        let mut byte = 0u8;
                        for l in 0..4 {
                            byte |= ((lcg(state) % 3) as u8) << (2 * l);
                        }
                        *v = byte;
                    }
                    blk[64..66].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.02).to_le_bytes());
                }
                TensorType::Q2_K => {
                    for v in &mut blk[0..80] {
                        *v = (lcg(state) & 0xff) as u8;
                    }
                    blk[80..82].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.01).to_le_bytes());
                    blk[82..84].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.02).to_le_bytes());
                }
                TensorType::Q3_K => {
                    for v in &mut blk[0..108] {
                        *v = (lcg(state) & 0xff) as u8;
                    }
                    blk[108..110].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.01).to_le_bytes());
                }
                TensorType::IQ4_NL => {
                    blk[0..2].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.01).to_le_bytes());
                    for v in &mut blk[2..18] {
                        *v = (lcg(state) & 0xff) as u8;
                    }
                }
                TensorType::IQ4_XS => {
                    blk[0..2].copy_from_slice(&rustllm_kernels::quant::f32_to_f16(0.01).to_le_bytes());
                    for v in &mut blk[2..136] {
                        *v = (lcg(state) & 0xff) as u8;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    out
}

fn f32_norm(n: usize, value: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn ternary_model_bytes(ty: TensorType, state: &mut u64) -> Vec<u8> {
    let n = 256usize;
    let vocab = 32usize;
    let mk = |rows: usize, cols: usize, state: &mut u64| make_weight_bytes(ty, rows, cols, state);
    let tensors = vec![
        ("token_embd.weight".into(), vec![n as u64, vocab as u64], ty, mk(vocab, n, state)),
        ("blk.0.attn_norm.weight".into(), vec![n as u64], TensorType::F32, f32_norm(n, 1.0)),
        ("blk.0.attn_q.weight".into(), vec![n as u64, n as u64], ty, mk(n, n, state)),
        ("blk.0.attn_k.weight".into(), vec![n as u64, 128], ty, mk(128, n, state)),
        ("blk.0.attn_v.weight".into(), vec![n as u64, 128], ty, mk(128, n, state)),
        ("blk.0.attn_output.weight".into(), vec![n as u64, n as u64], ty, mk(n, n, state)),
        ("blk.0.ffn_norm.weight".into(), vec![n as u64], TensorType::F32, f32_norm(n, 1.0)),
        ("blk.0.ffn_gate.weight".into(), vec![n as u64, n as u64], ty, mk(n, n, state)),
        ("blk.0.ffn_up.weight".into(), vec![n as u64, n as u64], ty, mk(n, n, state)),
        ("blk.0.ffn_down.weight".into(), vec![n as u64, n as u64], ty, mk(n, n, state)),
        ("output_norm.weight".into(), vec![n as u64], TensorType::F32, f32_norm(n, 1.0)),
    ];
    build_gguf(&llm_meta(), &tensors)
}

fn run_logits(bytes: &[u8], backend: rustllm_kernels::KernelBackend) -> Vec<f32> {
    let path = tmp_path("model");
    fs::write(&path, bytes).unwrap();
    let model = Model::load(&path, AlignmentPolicy::Gguf).unwrap();
    let _ = fs::remove_file(&path);
    let cfg = EngineConfig {
        max_seq: 32,
        kv_dtype: KvCacheDtype::F16,
        backend,
        threads: 1,
        prefill_batch: 8,
        rope_layout_override: None,
        moe_cache_bytes: 0,
    };
    let mut engine = Engine::new(&model, cfg).unwrap();
    let mut logits = vec![0.0f32; model.config().n_vocab];
    engine.prefill(&[1, 2, 3, 4], &mut logits).unwrap();
    engine.decode(5, &mut logits).unwrap();
    logits
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    (dot / ((na * nb).sqrt()).max(1e-30)) as f32
}

#[test]
fn lowbit_gguf_views_and_dequant_parity() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let types = [
        TensorType::TQ1_0,
        TensorType::TQ2_0,
        TensorType::Q2_K,
        TensorType::Q3_K,
        TensorType::IQ4_NL,
        TensorType::IQ4_XS,
    ];
    let mut tensors = Vec::new();
    for (i, ty) in types.iter().enumerate() {
        let bb = ty.block_bytes().unwrap();
        let data = make_weight_bytes(*ty, 2, 256, &mut state);
        assert_eq!(data.len(), 2 * (256 / ty.block_elems().unwrap()) * bb);
        tensors.push((format!("t.{i}"), vec![256u64, 2u64], *ty, data));
    }
    let bytes = build_gguf(&llm_meta(), &tensors);
    let path = tmp_path("views");
    fs::write(&path, &bytes).unwrap();
    let gguf = GgufFile::open(&path, AlignmentPolicy::Gguf).unwrap();
    let _ = fs::remove_file(&path);
    for (i, ty) in types.iter().enumerate() {
        let view = gguf.tensor(&format!("t.{i}")).unwrap();
        assert_eq!(view.ty(), *ty);
        let data = view.data();
        let mut simd = vec![0.0f32; 512];
        dequantize_raw(*ty, data, &mut simd).unwrap();
        let mut reference = vec![0.0f32; 512];
        match ty {
            TensorType::TQ1_0 => {
                assert_eq!(view.as_tq1_0().unwrap().len(), 2);
                scalar::dequantize_tq1_0(view.as_tq1_0().unwrap(), &mut reference);
            }
            TensorType::TQ2_0 => {
                assert_eq!(view.as_tq2_0().unwrap().len(), 2);
                scalar::dequantize_tq2_0(view.as_tq2_0().unwrap(), &mut reference);
            }
            TensorType::Q2_K => {
                assert_eq!(view.as_q2_k().unwrap().len(), 2);
                scalar::dequantize_q2_k(view.as_q2_k().unwrap(), &mut reference);
            }
            TensorType::Q3_K => {
                assert_eq!(view.as_q3_k().unwrap().len(), 2);
                scalar::dequantize_q3_k(view.as_q3_k().unwrap(), &mut reference);
            }
            TensorType::IQ4_NL => {
                assert_eq!(view.as_iq4_nl().unwrap().len(), 16);
                scalar::dequantize_iq4_nl(view.as_iq4_nl().unwrap(), &mut reference);
            }
            TensorType::IQ4_XS => {
                assert_eq!(view.as_iq4_xs().unwrap().len(), 2);
                scalar::dequantize_iq4_xs(view.as_iq4_xs().unwrap(), &mut reference);
            }
            _ => unreachable!(),
        }
        let mut max_err = 0.0f32;
        for (&a, &b) in simd.iter().zip(reference.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 1e-4, "{} dequant parity max_abs_err={max_err}", ty.name());
    }
}

#[test]
fn ternary_forward_pass_matches_scalar_and_f32_reference() {
    for ty in [TensorType::TQ1_0, TensorType::TQ2_0] {
        let mut state = 0xfeed_beef_1234_5678u64;
        let bytes = ternary_model_bytes(ty, &mut state);
        let auto = run_logits(&bytes, rustllm_kernels::KernelBackend::Auto);
        let scalar = run_logits(&bytes, rustllm_kernels::KernelBackend::Scalar);
        let f32_ref = run_logits(&bytes, rustllm_kernels::KernelBackend::F32Dequant);
        assert!(auto.iter().all(|v| v.is_finite()));
        // Identical-format scalar vs SIMD parity.
        let mut max_abs = 0.0f32;
        for (&a, &b) in auto.iter().zip(scalar.iter()) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(max_abs < 1e-4, "{} scalar vs SIMD forward max_abs={max_abs}", ty.name());
        let cs = cosine(&auto, &scalar);
        assert!(cs >= 0.9999, "{} scalar vs SIMD cosine={cs}", ty.name());
        // Ternary SIMD kernel vs exact dequantized FP32 reference (differs by
        // Q8_0 activation quantization only).
        let cf = cosine(&auto, &f32_ref);
        assert!(cf >= 0.999, "{} vs F32 reference cosine={cf}", ty.name());
        assert!(cf.is_finite());
    }
}


#[test]
fn pack_sidecar_covers_all_packable_types_and_maps() {
    // All five low-bit/legacy K-quant types must be packable on both AArch64
    // and x86_64 (eligible_jobs no longer target-gates Q6_K/Q5_0/TQ types).
    let jobs = [
        TensorType::TQ1_0,
        TensorType::TQ2_0,
        TensorType::Q4_K,
        TensorType::Q6_K,
        TensorType::Q5_0,
    ];
    let mut tensors = Vec::new();
    let mut expected_packed = 0usize;
    for (i, ty) in jobs.iter().enumerate() {
        let cols = 256usize;
        let blocks_per_row = cols / ty.block_elems().unwrap();
        let bb = ty.block_bytes().unwrap();
        let data = vec![0x5au8; 4 * blocks_per_row * bb];
        expected_packed += rustllm_kernels::packed_bytes_for(*ty, 4, cols).unwrap();
        tensors.push((format!("p.{i}"), vec![cols as u64, 4u64], *ty, data));
    }
    let bytes = build_gguf(&llm_meta(), &tensors);
    let path = tmp_path("pack_all_types");
    fs::write(&path, &bytes).unwrap();
    let pack = default_pack_path(&path);
    let stats = write_pack_file(&path, &pack).unwrap();
    assert_eq!(stats.tensors, 5);
    assert_eq!(stats.packed_bytes, expected_packed);
    assert!(pack.exists());
    let _ = fs::remove_file(&pack);
    let _ = fs::remove_file(&path);
}

#[test]
fn ternary_sidecar_loads_and_runs() {
    for ty in [TensorType::TQ1_0, TensorType::TQ2_0] {
        let mut state = 0xabcd_ef01_2345_6789u64;
        let bytes = ternary_model_bytes(ty, &mut state);
        let path = tmp_path("tq_sidecar");
        fs::write(&path, &bytes).unwrap();
        let pack = default_pack_path(&path);
        let stats = write_pack_file(&path, &pack).unwrap();
        assert!(stats.tensors > 0);
        let model =
            Model::load_with_repack(&path, AlignmentPolicy::Gguf, RepackMode::Auto).unwrap();
        assert!(model.using_pack_sidecar(), "{} sidecar was not mapped", ty.name());
        assert_eq!(model.repacked_bytes(), stats.packed_bytes);
        let cfg = EngineConfig {
            max_seq: 32,
            kv_dtype: KvCacheDtype::F16,
            backend: rustllm_kernels::KernelBackend::Auto,
            threads: 1,
            prefill_batch: 8,
            rope_layout_override: None,
            moe_cache_bytes: 0,
        };
        let mut engine = Engine::new(&model, cfg).unwrap();
        let mut logits = vec![0.0f32; model.config().n_vocab];
        engine.prefill(&[1, 2, 3], &mut logits).unwrap();
        let tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        engine.decode(tok, &mut logits).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        drop(engine);
        drop(model);
        let _ = fs::remove_file(&pack);
        let _ = fs::remove_file(&path);
    }
}

#[test]
fn lowbit_matvec_matches_scalar_integer_dot_reference() {
    let mut state = 0xfeed_beef_1234_5678u64;
    let cols = 256usize;
    let rows = 3usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| (i as f32 * 0.017).sin() * 0.5 + 0.1)
        .collect();
    // Q2_K/Q3_K/IQ4_XS quantize the activation to Q8_K, IQ4_NL to Q8_0.
    let mut q8_k = vec![rustllm_kernels::BlockQ8_K::default(); cols / 256];
    scalar::quantize_row_q8_k(&x, &mut q8_k);
    let mut q8_0 = vec![rustllm_kernels::BlockQ8_0::default(); cols / 32];
    scalar::quantize_row_q8_0(&x, &mut q8_0);
    for ty in [TensorType::Q2_K, TensorType::Q3_K, TensorType::IQ4_NL, TensorType::IQ4_XS] {
        let data = make_weight_bytes(ty, rows, cols, &mut state);
        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
        let row_bytes = ty.row_bytes(cols).unwrap();
        let mut expected = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            let v = match ty {
                TensorType::Q2_K => {
                    scalar::dot_q2_k_q8_k(bytemuck::cast_slice(row), &q8_k)
                }
                TensorType::Q3_K => {
                    scalar::dot_q3_k_q8_k(bytemuck::cast_slice(row), &q8_k)
                }
                TensorType::IQ4_NL => {
                    scalar::dot_iq4_nl_q8_0(bytemuck::cast_slice(row), &q8_0)
                }
                TensorType::IQ4_XS => {
                    scalar::dot_iq4_xs_q8_k(bytemuck::cast_slice(row), &q8_k)
                }
                _ => unreachable!(),
            };
            expected.push(v);
        }
        for backend in [
            KernelBackend::Auto,
            KernelBackend::Scalar,
            KernelBackend::NeonBase,
        ] {
            let ctx = ComputeContext::new(backend, 1).unwrap();
            let mut scratch = QuantScratch::try_new(cols, 2).unwrap();
            let mut y = vec![0.0f32; rows];
            matmul_multi(&ctx, &[mw], &x, 1, &mut [&mut y], &mut scratch).unwrap();
            for r in 0..rows {
                assert!(
                    (y[r] - expected[r]).abs() < 1e-6,
                    "{} {:?} row {r}: {} vs scalar integer dot {}",
                    ty.name(),
                    backend,
                    y[r],
                    expected[r]
                );
            }
            // Batched path must agree with the single-token path.
            let x2 = [x.clone(), x.clone()].concat();
            let mut y2 = vec![0.0f32; 2 * rows];
            matmul_multi(&ctx, &[mw], &x2, 2, &mut [&mut y2], &mut scratch).unwrap();
            for t in 0..2 {
                for r in 0..rows {
                    assert!((y2[t * rows + r] - y[r]).abs() < 1e-4);
                }
            }
        }
    }
}

#[test]
fn iq4_nl_model_forward_matches_scalar_and_f32_reference() {
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let bytes = ternary_model_bytes(TensorType::IQ4_NL, &mut state);
    let auto = run_logits(&bytes, rustllm_kernels::KernelBackend::Auto);
    let scalar = run_logits(&bytes, rustllm_kernels::KernelBackend::Scalar);
    let f32_ref = run_logits(&bytes, rustllm_kernels::KernelBackend::F32Dequant);
    assert!(auto.iter().all(|v| v.is_finite()));
    for (&a, &b) in auto.iter().zip(scalar.iter()) {
        assert!((a - b).abs() < 1e-4, "IQ4_NL Auto vs Scalar: {a} vs {b}");
    }
    let cs = cosine(&auto, &scalar);
    assert!(cs >= 0.9999, "IQ4_NL scalar vs Auto cosine={cs}");
    let cf = cosine(&auto, &f32_ref);
    assert!(cf >= 0.9999, "IQ4_NL Auto vs F32Dequant cosine={cf}");
}

#[test]
fn iq4_nl_fixture_dequant_and_row_matvec_match_ggml() {
    // Independent ggml fixture: three block_iq4_nl records (f16 d + 16 bytes)
    // decoded with ggml's dequantize_row_iq4_nl and kvalues_iq4nl table.
    const RAW: [u8; 54] = [
        0x00, 0x38, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b,
        0x3c, 0x2d, 0x1e, 0x0f, 0x00, 0x3e, 0x53, 0x0a, 0xb1, 0x68, 0x1f, 0xc6, 0x7d, 0x24,
        0xdb, 0x82, 0x39, 0xe0, 0x97, 0x4e, 0xf5, 0xac, 0x00, 0xb4, 0x21, 0x56, 0x8b, 0xb0,
        0xe5, 0x1a, 0x4f, 0x74, 0xa9, 0xde, 0x03, 0x38, 0x6d, 0x92, 0xc7, 0xfc,
    ];
    const EXPECTED: [f32; 96] = [
        -63.5, -52.0, -41.5, -32.5, -24.5, -17.5, -11.0, -5.0,
        0.5, 6.5, 12.5, 19.0, 26.5, 34.5, 44.5, 56.5,
        56.5, 44.5, 34.5, 26.5, 19.0, 12.5, 6.5, 0.5,
        -5.0, -11.0, -17.5, -24.5, -32.5, -41.5, -52.0, -63.5,
        -97.5, 37.5, -156.0, 1.5, 169.5, -33.0, 103.5, -73.5,
        57.0, -124.5, 19.5, -190.5, -15.0, 133.5, -52.5, 79.5,
        -52.5, -190.5, 57.0, -33.0, -156.0, 79.5, -15.0, -124.5,
        103.5, 1.5, -97.5, 133.5, 19.5, -73.5, 169.5, 37.5,
        26.0, 5.5, -9.5, 31.75, 8.75, -6.25, -28.25, 12.25,
        -3.25, -22.25, 16.25, -0.25, -17.25, 20.75, 2.5, -13.25,
        20.75, 8.75, -0.25, -9.5, -22.25, 26.0, 12.25, 2.5,
        -6.25, -17.25, 31.75, 16.25, 5.5, -3.25, -13.25, -28.25,
    ];
    assert_eq!(TensorType::IQ4_NL.block_elems(), Some(32));
    assert_eq!(TensorType::IQ4_NL.block_bytes(), Some(18));
    assert!(TensorType::IQ4_NL.supports_dequant());
    assert!(TensorType::IQ4_NL.supports_matvec());
    assert_eq!(core::mem::size_of::<rustllm_core::BlockIQ4NL>(), 18);

    let blocks = [
        rustllm_core::BlockIQ4NL {
            d: 0x3800,
            qs: [0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f],
        },
        rustllm_core::BlockIQ4NL {
            d: 0x3e00,
            qs: [0x53, 0x0a, 0xb1, 0x68, 0x1f, 0xc6, 0x7d, 0x24, 0xdb, 0x82, 0x39, 0xe0, 0x97, 0x4e, 0xf5, 0xac],
        },
        rustllm_core::BlockIQ4NL {
            d: 0xb400,
            qs: [0x21, 0x56, 0x8b, 0xb0, 0xe5, 0x1a, 0x4f, 0x74, 0xa9, 0xde, 0x03, 0x38, 0x6d, 0x92, 0xc7, 0xfc],
        },
    ];
    let aligned_bytes: &[u8] = bytemuck::cast_slice(&blocks);
    assert_eq!(aligned_bytes, RAW);
    let mut decoded = vec![0.0f32; 96];
    dequantize_raw(TensorType::IQ4_NL, aligned_bytes, &mut decoded).unwrap();
    assert_eq!(decoded, EXPECTED);

    let mut scalar_decoded = vec![0.0f32; 96];
    scalar::dequantize_iq4_nl(&blocks, &mut scalar_decoded);
    assert_eq!(scalar_decoded, EXPECTED);

    // Two rows of 64 columns: [block0, block1] and [block2, block0].
    let matrix_blocks = [blocks[0], blocks[1], blocks[2], blocks[0]];
    let matrix: &[u8] = bytemuck::cast_slice(&matrix_blocks);
    let x: Vec<f32> = [0.25f32, -0.5, 1.0, 1.5, -0.75, 2.0, -1.0, 0.125]
        .into_iter()
        .cycle()
        .take(64)
        .collect();
    let mw = MatWeight::new(TensorType::IQ4_NL, matrix, 2, 64).unwrap();
    // Exact FP32 dequant dot (no activation quantization): the F32Dequant
    // reference backend's expected values.
    let expected_y = [-216.1875f32, 203.46875f32];
    // Integer Q8_0-activation dot reference used by Auto/Scalar backends.
    let ctx_auto = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
    let mut q8_0 = vec![rustllm_kernels::BlockQ8_0::default(); 2];
    rustllm_kernels::quantize_row_q8_0(&ctx_auto, &x, &mut q8_0);
    let int_expected: Vec<f32> = (0..2)
        .map(|r| {
            scalar::dot_iq4_nl_q8_0(&matrix_blocks[r * 2..r * 2 + 2], &q8_0)
        })
        .collect();
    for backend in [
        KernelBackend::Auto,
        KernelBackend::Scalar,
        KernelBackend::F32Dequant,
    ] {
        let ctx = ComputeContext::new(backend, 1).unwrap();
        let mut scratch = QuantScratch::try_new(64, 1).unwrap();
        let mut y = vec![0.0f32; 2];
        matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
        let want = if backend == KernelBackend::F32Dequant {
            &expected_y
        } else {
            &int_expected[..]
        };
        for r in 0..2 {
            assert!(
                (y[r] - want[r]).abs() < 1e-4,
                "IQ4_NL row matvec {backend:?} row {r}: {} vs {}",
                y[r],
                want[r]
            );
        }
    }
}
