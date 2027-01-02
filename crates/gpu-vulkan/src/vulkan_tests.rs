use super::*;
use rustllm_core::{Architecture, GpuDevice};
use rustllm_core::config::{ModelConfig, MoeGating};
use rustllm_kernels::{KernelBackend, MatWeight, QuantScratch, RopeLayout};
use rustllm_kernels::quant::*;
use rustllm_kernels::dequantize_raw;

fn cfg() -> ModelConfig {
    ModelConfig {
        arch: Architecture::Llama,
        n_vocab: 32,
        n_ctx_train: 128,
        n_embd: 64,
        n_layers: 2,
        n_ffn: 128,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 32,
        q_dim: 128,
        kv_dim: 64,
        rope_dim: 32,
        rope_theta: 10_000.0,
        rope_freq_scale: 1.0,
        rope_attn_factor: 1.0,
        rope_yarn: None,
        rope_layout: RopeLayout::NeoX,
        rms_eps: 1e-5,
        has_qkv_bias: false,
        rope_freqs: None,
        n_expert: 0,
        n_expert_used: 0,
        n_expert_shared: 0,
        n_ff_exp: 0,
        n_ff_shexp: 0,
        moe_norm_topk: false,
        moe_gating: MoeGating::Softmax,
        moe_weights_scale: 1.0,
        n_expert_groups: 0,
        n_group_used: 0,
    }
}

fn lcg(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn rand_f32(state: &mut u64, amp: f32) -> f32 {
    let u = lcg(state) as f32 / u32::MAX as f32;
    (u * 2.0 - 1.0) * amp
}

fn bytes_of<T>(v: &[T]) -> Vec<u8> {
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, core::mem::size_of_val(v)) }.to_vec()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30)) as f32
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    let c = cosine(got, want);
    let m = max_abs(got, want);
    assert!(c >= 0.9999, "{label}: cosine {c} max_abs {m}");
    assert!(m <= tol, "{label}: max_abs {m} > {tol} (cosine {c})");
}

#[test]
fn wgsl_shaders_compile_to_valid_spirv() {
    for entry in ["matmul_f32", "matmul_q4_k", "matmul_q6_k", "matmul_q8_0", "matmul_tq1_0", "matmul_tq2_0"] {
        let words = compile_wgsl(shaders::MATMUL, entry).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert!(words.len() > 20, "{entry}: tiny SPIR-V");
        assert_eq!(words[0], 0x0723_0203);
    }
    for entry in ["rmsnorm", "rope", "swiglu", "softmax", "add_residual", "axpy", "dot"] {
        let words = compile_wgsl(shaders::OPS, entry).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(words[0], 0x0723_0203);
    }
    let words = compile_wgsl(shaders::ATTENTION, "flash_attn").unwrap();
    assert_eq!(words[0], 0x0723_0203);
}

#[test]
fn vulkan_device_parity_against_cpu_scalar_reference() {
    let dev = match VulkanDevice::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping Vulkan runtime parity: {e}");
            return;
        }
    };
    eprintln!("Vulkan device: {} ({} MiB)", dev.device_name(), dev.memory_info().total_bytes / (1024 * 1024));
    let c = cfg();
    dev.prepare(&c, 64, 2, 1).unwrap();

    // ---- Quantized GEMM parity: Q4_K, Q6_K, Q8_0, TQ1_0, TQ2_0, F32 ----
    let nrows = 3usize;
    let ncols = 256usize;
    let batch = 2usize;
    let mut state = 0x1234_5678_9abc_def0u64;
    let xs: Vec<f32> = (0..batch * ncols).map(|_| rand_f32(&mut state, 0.8)).collect();
    let cases: Vec<(TensorType, Vec<u8>)> = vec![
        (TensorType::F32, {
            let v: Vec<f32> = (0..nrows * ncols).map(|_| rand_f32(&mut state, 0.4)).collect();
            bytes_of(&v)
        }),
        (TensorType::F16, {
            let v: Vec<u16> = (0..nrows * ncols)
                .map(|_| f32_to_f16(rand_f32(&mut state, 0.35)))
                .collect();
            bytes_of(&v)
        }),
        (TensorType::Q8_0, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 32) {
                let mut qs = [0i8; 32];
                for q in qs.iter_mut() {
                    *q = ((lcg(&mut state) % 255) as i32 - 127) as i8;
                }
                blocks.push(BlockQ8_0 { d: f32_to_f16(0.01 + (lcg(&mut state) % 100) as f32 * 1e-4), qs });
            }
            bytes_of(&blocks)
        }),
        (TensorType::Q5_0, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 32) {
                let mut qh = [0u8; 4];
                let mut qs = [0u8; 16];
                for b in qh.iter_mut() { *b = lcg(&mut state) as u8; }
                for b in qs.iter_mut() { *b = lcg(&mut state) as u8; }
                blocks.push(BlockQ5_0 { d: f32_to_f16(0.02), qh, qs });
            }
            bytes_of(&blocks)
        }),
        (TensorType::Q4_K, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 256) {
                let mut qs = [0u8; 128];
                for b in qs.iter_mut() { *b = lcg(&mut state) as u8; }
                let mut scales = [0u8; 12];
                for b in scales.iter_mut() { *b = lcg(&mut state) as u8; }
                blocks.push(BlockQ4_K {
                    d: f32_to_f16(0.02),
                    dmin: f32_to_f16(0.005),
                    scales,
                    qs,
                });
            }
            bytes_of(&blocks)
        }),
        (TensorType::Q6_K, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 256) {
                let mut ql = [0u8; 128];
                let mut qh = [0u8; 64];
                for b in ql.iter_mut() { *b = lcg(&mut state) as u8; }
                for b in qh.iter_mut() { *b = lcg(&mut state) as u8; }
                let mut scales = [0i8; 16];
                for (i, s) in scales.iter_mut().enumerate() {
                    *s = ((lcg(&mut state) % 31) as i32 - 15) as i8 + ((i as i32 % 3) - 1) as i8;
                }
                blocks.push(BlockQ6_K { ql, qh, scales, d: f32_to_f16(0.01) });
            }
            bytes_of(&blocks)
        }),
        (TensorType::TQ1_0, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 256) {
                let mut qs = [0u8; 48];
                let mut qh = [0u8; 4];
                for b in qs.iter_mut() { *b = lcg(&mut state) as u8; }
                for b in qh.iter_mut() { *b = lcg(&mut state) as u8; }
                blocks.push(BlockTQ1_0 { qs, qh, d: f32_to_f16(0.02) });
            }
            bytes_of(&blocks)
        }),
        (TensorType::TQ2_0, {
            let mut blocks = Vec::new();
            for _ in 0..nrows * (ncols / 256) {
                let mut qs = [0u8; 64];
                for b in qs.iter_mut() { *b = lcg(&mut state) as u8; }
                blocks.push(BlockTQ2_0 { qs, d: f32_to_f16(0.02) });
            }
            bytes_of(&blocks)
        }),
    ];
    for (ty, wbytes) in cases {
        let wbuf = dev.upload_weights(&wbytes).unwrap();
        let mut got = vec![0.0f32; batch * nrows];
        dev.gemm(ty, &wbuf, &xs, batch, ncols, nrows, &mut got).unwrap();
        let mut wf = vec![0.0f32; nrows * ncols];
        dequantize_raw(ty, &wbytes, &mut wf).unwrap();
        let mut want = vec![0.0f32; batch * nrows];
        for t in 0..batch {
            for r in 0..nrows {
                let mut s = 0.0f32;
                for col in 0..ncols {
                    s += wf[r * ncols + col] * xs[t * ncols + col];
                }
                want[t * nrows + r] = s;
            }
        }
        // Backend parity gate against the actual CPU scalar Backend path
        // (quantized activation dot kernels used by the engine).
        let ctx = rustllm_kernels::ComputeContext::new(KernelBackend::Scalar, 1).unwrap();
        let mw = MatWeight::new(ty, &wbytes, nrows, ncols).unwrap();
        let mut qs = QuantScratch::new(ncols, batch);
        let mut ref_out = vec![0.0f32; batch * nrows];
        {
            let mut ref_slices: [&mut [f32]; 1] = [&mut ref_out];
            rustllm_kernels::matmul_multi(&ctx, &[mw], &xs, batch, &mut ref_slices, &mut qs).unwrap();
        }
        let c_cpu = cosine(&got, &ref_out);
        let m_cpu = max_abs(&got, &ref_out);
        let c_deq = cosine(&got, &want);
        let m_deq = max_abs(&got, &want);
        eprintln!(
            "gemm {} vs CPU scalar: cosine {c_cpu:.7} max_abs {m_cpu:.6} (vs f32-dequant cosine {c_deq:.7} max_abs {m_deq:.5})",
            ty.name()
        );
        if matches!(ty, TensorType::F32 | TensorType::F16) {
            assert_close(&format!("gemm {}", ty.name()), &got, &want, 2e-3);
        } else {
            assert!(c_deq >= 0.999, "gemm {} dequant-ref cosine {c_deq}", ty.name());
        }
        assert!(c_cpu >= 0.9999, "gemm {} CPU-scalar cosine {c_cpu} max_abs {m_cpu}", ty.name());
        assert!(m_cpu < 1e-3, "gemm {} CPU-scalar max_abs {m_cpu}", ty.name());
    }

    // ---- Vector ops parity ----
    let x: Vec<f32> = (0..64).map(|_| rand_f32(&mut state, 0.7)).collect();
    let w: Vec<f32> = (0..64).map(|_| 0.5 + lcg(&mut state) as f32 / u32::MAX as f32).collect();
    let mut out = vec![0.0f32; 64];
    dev.rmsnorm(&x, &w, &mut out, 1e-5).unwrap();
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / 64.0 + 1e-5).sqrt();
    let want: Vec<f32> = (0..64).map(|i| x[i] / rms * w[i]).collect();
    assert_close("rmsnorm", &out, &want, 1e-4);

    let mut gate: Vec<f32> = (0..48).map(|_| rand_f32(&mut state, 1.5)).collect();
    let up: Vec<f32> = (0..48).map(|_| rand_f32(&mut state, 0.8)).collect();
    let gate_in = gate.clone();
    dev.swiglu(&mut gate, &up).unwrap();
    let want: Vec<f32> = (0..48)
        .map(|i| (gate_in[i] / (1.0 + (-gate_in[i]).exp())) * up[i])
        .collect();
    assert_close("swiglu", &gate, &want, 1e-4);

    let mut sm: Vec<f32> = (0..24).map(|_| rand_f32(&mut state, 2.0)).collect();
    let sm_in = sm.clone();
    dev.softmax(&mut sm).unwrap();
    let m = sm_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f32> = sm_in.iter().map(|v| (v - m).exp()).collect();
    let sum: f32 = ex.iter().sum();
    let want: Vec<f32> = ex.iter().map(|v| v / sum).collect();
    assert_close("softmax", &sm, &want, 1e-5);

    let a: Vec<f32> = (0..40).map(|_| rand_f32(&mut state, 1.0)).collect();
    let b: Vec<f32> = (0..40).map(|_| rand_f32(&mut state, 1.0)).collect();
    let mut dst = a.clone();
    dev.add_residual(&mut dst, &b).unwrap();
    let want: Vec<f32> = (0..40).map(|i| a[i] + b[i]).collect();
    assert_close("add_residual", &dst, &want, 1e-5);
    let mut dst = a.clone();
    dev.axpy(&mut dst, &b, 0.375).unwrap();
    let want: Vec<f32> = (0..40).map(|i| a[i] + 0.375 * b[i]).collect();
    assert_close("axpy", &dst, &want, 1e-5);
    let got_dot = dev.dot(&a, &b).unwrap();
    let want_dot: f32 = (0..40).map(|i| a[i] * b[i]).sum();
    assert!((got_dot - want_dot).abs() < 1e-4, "dot {got_dot} vs {want_dot}");

    // RoPE adjacent + NeoX
    for layout in [RopeLayout::Adjacent, RopeLayout::NeoX] {
        let n_heads = 4;
        let hd = 32;
        let rope_dim = 16;
        let half = rope_dim / 2;
        let mut rx: Vec<f32> = (0..n_heads * hd).map(|_| rand_f32(&mut state, 1.0)).collect();
        let cos: Vec<f32> = (0..half).map(|i| (i as f32 * 0.3).cos()).collect();
        let sin: Vec<f32> = (0..half).map(|i| (i as f32 * 0.3).sin()).collect();
        let want = {
            let mut y = rx.clone();
            for h in 0..n_heads {
                let base = h * hd;
                for j in 0..half {
                    let (ia, ib) = match layout {
                        RopeLayout::Adjacent => (base + 2 * j, base + 2 * j + 1),
                        RopeLayout::NeoX => (base + j, base + half + j),
                    };
                    let va = y[ia];
                    let vb = y[ib];
                    y[ia] = va * cos[j] - vb * sin[j];
                    y[ib] = va * sin[j] + vb * cos[j];
                }
            }
            y
        };
        dev.rope(layout, &mut rx, n_heads, hd, rope_dim, &cos, &sin).unwrap();
        assert_close("rope", &rx, &want, 1e-5);
    }

    // ---- Online FlashAttention parity (GQA causal, 2 decode chunks) ----
    let mut q = vec![0.0f32; 2 * c.q_dim];
    for v in q.iter_mut() { *v = rand_f32(&mut state, 0.7); }
    let k0: Vec<f32> = (0..2 * c.kv_dim).map(|_| rand_f32(&mut state, 0.7)).collect();
    let v0: Vec<f32> = (0..2 * c.kv_dim).map(|_| rand_f32(&mut state, 0.7)).collect();
    let k1: Vec<f32> = (0..2 * c.kv_dim).map(|_| rand_f32(&mut state, 0.7)).collect();
    let v1: Vec<f32> = (0..2 * c.kv_dim).map(|_| rand_f32(&mut state, 0.7)).collect();
    dev.copy_kv(&c, 0, 0, &k0, &v0, 2).unwrap();
    dev.copy_kv(&c, 0, 2, &k1, &v1, 2).unwrap();
    let mut attn_out = vec![0.0f32; 2 * c.q_dim];
    dev.attention_gqa(&c, 0, &q, 2, 2, &mut attn_out).unwrap();
    // CPU scalar reference over the engine's F16 KV storage precision at
    // positions 0..4 (the GPU mirror rounds K/V to F16 identically).
    let round_f16 = |x: &[f32]| -> Vec<f32> {
        x.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect()
    };
    let mut kk = round_f16(&k0);
    kk.extend(round_f16(&k1));
    let mut vv = round_f16(&v0);
    vv.extend(round_f16(&v1));
    let mut want_out = vec![0.0f32; 2 * c.q_dim];
    let group = c.n_head / c.n_head_kv;
    let scale = 1.0f32 / (c.head_dim as f32).sqrt();
    for t in 0..2 {
        let valid = 2 + t + 1;
        for qh in 0..c.n_head {
            let kvh = qh / group;
            let qoff = t * c.q_dim + qh * c.head_dim;
            let mut scores = vec![0.0f32; valid];
            for p in 0..valid {
                let koff = p * c.kv_dim + kvh * c.head_dim;
                let mut s = 0.0f32;
                for d in 0..c.head_dim {
                    s += q[qoff + d] * kk[koff + d];
                }
                scores[p] = s * scale;
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = scores.iter().map(|v| (v - m).exp()).collect();
            let sum: f32 = ex.iter().sum();
            for d in 0..c.head_dim {
                let mut acc = 0.0f32;
                for p in 0..valid {
                    let voff = p * c.kv_dim + kvh * c.head_dim;
                    acc += ex[p] / sum * vv[voff + d];
                }
                want_out[qoff + d] = acc;
            }
        }
    }
    assert_close("flash_attn", &attn_out, &want_out, 1e-4);
}

#[test]
fn wgsl_entry_points_and_bindings_match_host_layout() {
    use crate::vulkan::{
        ATTENTION_ENTRY_POINTS, DESCRIPTOR_BINDINGS, KV_ENTRY_POINTS, MATMUL_ENTRY_POINTS,
        OPS_ENTRY_POINTS, QUANTIZE_ENTRY_POINTS, QUANT_ENTRY_POINTS,
    };
    let cases: [(&str, &str, &[&str], &[u32]); 6] = [
        (
            "matmul.wgsl",
            shaders::MATMUL,
            &MATMUL_ENTRY_POINTS,
            &[0, 1, 2, 7],
        ),
        (
            "ops.wgsl",
            shaders::OPS,
            &OPS_ENTRY_POINTS,
            &[0, 1, 2, 7],
        ),
        (
            "attention.wgsl",
            shaders::ATTENTION,
            &ATTENTION_ENTRY_POINTS,
            &[0, 1, 2, 3, 7],
        ),
        (
            "quant.wgsl",
            shaders::QUANT,
            &QUANT_ENTRY_POINTS,
            &[0, 1, 2, 7],
        ),
        (
            "quantize.wgsl",
            shaders::QUANTIZE,
            &QUANTIZE_ENTRY_POINTS,
            &[0, 1, 7],
        ),
        (
            "kv.wgsl",
            shaders::KV,
            &KV_ENTRY_POINTS,
            &[0, 1, 2, 3, 7],
        ),
    ];
    for (name, source, expected_entries, expected_bindings) in cases {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{name}: {e}"));
        let _info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut entries: Vec<&str> = module
            .entry_points
            .iter()
            .filter(|e| e.stage == naga::ShaderStage::Compute)
            .map(|e| e.name.as_str())
            .collect();
        let mut want_entries = expected_entries.to_vec();
        entries.sort_unstable();
        want_entries.sort_unstable();
        assert_eq!(entries, want_entries, "{name}: entry points mismatch host pipelines");
        let mut bindings: Vec<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, g)| g.binding.as_ref().map(|b| b.binding))
            .collect();
        bindings.sort_unstable();
        bindings.dedup();
        assert_eq!(bindings, expected_bindings, "{name}: bindings mismatch host layout");
        for &b in &bindings {
            assert!((b as usize) < DESCRIPTOR_BINDINGS, "{name}: binding {b} outside host layout");
        }
        for entry in expected_entries {
            let words = compile_wgsl(source, entry)
                .unwrap_or_else(|e| panic!("{name}::{entry}: {e}"));
            assert_eq!(words[0], 0x0723_0203);
            assert!(words.len() > 20);
        }
    }
    assert_eq!(
        MATMUL_ENTRY_POINTS.len()
            + OPS_ENTRY_POINTS.len()
            + ATTENTION_ENTRY_POINTS.len()
            + QUANT_ENTRY_POINTS.len()
            + QUANTIZE_ENTRY_POINTS.len()
            + KV_ENTRY_POINTS.len(),
        26
    );
    // Unknown entry points must fail compilation cleanly rather than silently.
    assert!(compile_wgsl(shaders::MATMUL, "not_a_kernel").is_err());
}
