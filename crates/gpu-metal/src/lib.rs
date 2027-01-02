//! Apple Metal backend for `rustllm` using `objc2-metal` and custom Metal
//! Shading Language (MSL) compute shaders on unified memory.
//!
//! Strictly feature-gated behind `metal` and target-gated to macOS/iOS. The
//! default CPU build never compiles or links Metal/objc2 dependencies.
//!
//! MSL shader sources implement the same quantized dequant-GEMV/GEMM,
//! vector ops and online-softmax FlashAttention as the Vulkan/CUDA backends;
//! buffers use `MTLStorageModeShared` so CPU staging and GPU reads/writes see
//! one unified allocation (zero-copy), with `MTLBuffer` no-copy wrapping of
//! page-aligned GGUF mmap slices when possible.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

/// Metal Shading Language kernel sources (always available for structural
/// validation, including in default CPU builds).
pub mod shaders {
    pub const MATMUL: &str = include_str!("../shaders/matmul.metal");
    pub const OPS: &str = include_str!("../shaders/ops.metal");
    pub const ATTENTION: &str = include_str!("../shaders/attention.metal");
    pub const QUANT: &str = include_str!("../shaders/quant.metal");
    pub const QUANTIZE: &str = include_str!("../shaders/quantize.metal");
    pub const KV: &str = include_str!("../shaders/kv.metal");
    /// Optional simdgroup_matrix 8x8 F32 tile micro-kernel (Apple7+ Metal 2.3+).
    pub const SIMDGROUP: &str = include_str!("../shaders/simdgroup.metal");
    pub const ALL: [(&str, &str); 7] = [
        ("matmul.metal", MATMUL),
        ("ops.metal", OPS),
        ("attention.metal", ATTENTION),
        ("quant.metal", QUANT),
        ("quantize.metal", QUANTIZE),
        ("kv.metal", KV),
        ("simdgroup.metal", SIMDGROUP),
    ];
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
mod metal;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub use metal::{new_backend, probe_device_memory, query_device_memory, MetalBackend, MetalDevice};

#[cfg(all(feature = "metal", not(any(target_os = "macos", target_os = "ios"))))]
compile_error!("rustllm-gpu-metal/metal is only supported on macOS and iOS");

#[cfg(test)]
mod structure_tests {
    use super::shaders;

    #[test]
    fn msl_sources_have_balanced_delimiters_and_kernels() {
        for (name, src) in shaders::ALL {
            assert!(src.contains("#include <metal_stdlib>"), "{name}: missing metal_stdlib");
            assert!(src.contains("kernel void"), "{name}: missing kernel");
            let mut depth = 0i32;
            let mut paren = 0i32;
            for ch in src.chars() {
                match ch {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    '(' => paren += 1,
                    ')' => paren -= 1,
                    _ => {}
                }
                assert!(depth >= 0, "{name}: unbalanced braces");
                assert!(paren >= 0, "{name}: unbalanced parens");
            }
            assert_eq!(depth, 0, "{name}: unbalanced braces");
            assert_eq!(paren, 0, "{name}: unbalanced parens");
        }
        for entry in [
            "matmul_f32_",
            "matmul_f16_",
            "matmul_q4_k",
            "matmul_q6_k",
            "matmul_q8_0_",
            "matmul_tq1_0_",
            "matmul_tq2_0_",
        ] {
            assert!(
                shaders::MATMUL.contains(&format!("kernel void {entry}(")),
                "matmul.metal missing {entry}"
            );
        }
        for entry in [
            "rmsnorm",
            "rmsnorm_rows",
            "rope",
            "swiglu",
            "softmax",
            "add_residual",
            "axpy",
            "dot",
            "bias_add",
        ] {
            assert!(
                shaders::OPS.contains(&format!("kernel void {entry}(")),
                "ops.metal missing {entry}"
            );
        }
        for entry in [
            "matmul_q4_k_q8_",
            "matmul_q6_k_q8_",
            "matmul_q5_0_q8_",
            "matmul_q8_0_q8_",
            "matmul_tq1_0_q8_",
            "matmul_tq2_0_q8_",
        ] {
            assert!(
                shaders::QUANT.contains(&format!("kernel void {entry}(")),
                "quant.metal missing {entry}"
            );
        }
        for entry in ["quantize_q8_0_", "quantize_q8_k"] {
            assert!(
                shaders::QUANTIZE.contains(&format!("kernel void {entry}(")),
                "quantize.metal missing {entry}"
            );
        }
        assert!(shaders::KV.contains("kernel void copy_kv("));
        assert!(shaders::ATTENTION.contains("kernel void flash_attn("));
        assert!(shaders::ATTENTION.contains("threadgroup_barrier"));
        assert!(shaders::MATMUL.contains("[[buffer(0)]]"));
        assert!(shaders::SIMDGROUP.contains("simdgroup_matrix"));
        assert!(shaders::SIMDGROUP.contains("simdgroup_multiply_accumulate"));
    }

    #[test]
    fn msl_entry_points_and_bindings_match_host_setup() {
        let expected_host = [
            "matmul_f32_",
            "matmul_f16_",
            "matmul_q4_k",
            "matmul_q6_k",
            "matmul_q8_0_",
            "matmul_tq1_0_",
            "matmul_tq2_0_",
            "rmsnorm",
            "rmsnorm_rows",
            "rope",
            "swiglu",
            "softmax",
            "add_residual",
            "axpy",
            "dot",
            "bias_add",
            "flash_attn",
            "matmul_q4_k_q8_",
            "matmul_q6_k_q8_",
            "matmul_q5_0_q8_",
            "matmul_q8_0_q8_",
            "matmul_tq1_0_q8_",
            "matmul_tq2_0_q8_",
            "quantize_q8_0_",
            "quantize_q8_k",
            "copy_kv",
        ];
        let mut found = Vec::new();
        for (name, src) in shaders::ALL {
            for chunk in src.split("kernel void ").skip(1) {
                let fn_name = chunk
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .next()
                    .unwrap_or("");
                assert!(!fn_name.is_empty(), "{name}: unnamed kernel");
                found.push(fn_name.to_string());
            }
        }
        for entry in expected_host {
            assert!(
                found.iter().any(|f| f == entry),
                "MSL missing host entry point {entry}"
            );
        }
        assert!(found.iter().any(|f| f == "simdgroup_matmul_8x8_f32"));
        assert_eq!(found.len(), expected_host.len() + 1);
        let cases: [(&str, &str, &[u32]); 6] = [
            ("matmul.metal", shaders::MATMUL, &[0, 1, 2, 7]),
            ("ops.metal", shaders::OPS, &[0, 1, 2, 7]),
            ("attention.metal", shaders::ATTENTION, &[0, 1, 2, 3, 7]),
            ("quant.metal", shaders::QUANT, &[0, 1, 2, 7]),
            ("quantize.metal", shaders::QUANTIZE, &[0, 1, 7]),
            ("kv.metal", shaders::KV, &[0, 1, 2, 3, 7]),
        ];
        for (name, src, want) in cases {
            let mut bindings: Vec<u32> = Vec::new();
            for part in src.split("[[buffer(").skip(1) {
                let num: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(v) = num.parse::<u32>() {
                    bindings.push(v);
                }
            }
            bindings.sort_unstable();
            bindings.dedup();
            let mut want_buf = want.to_vec();
            want_buf.push(20); // naga _mslBufferSizes binding
            want_buf.sort_unstable();
            assert_eq!(bindings, want_buf, "{name}: buffer bindings mismatch host setup");
        }
        assert!(shaders::SIMDGROUP.contains("[[buffer(0)]]"));
        assert!(shaders::SIMDGROUP.contains("[[buffer(1)]]"));
        assert!(shaders::SIMDGROUP.contains("[[buffer(2)]]"));
        assert!(shaders::SIMDGROUP.contains("[[buffer(3)]]"));
    }
}

#[cfg(all(test, feature = "metal", any(target_os = "macos", target_os = "ios")))]
mod metal_tests;
