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
    /// Optional simdgroup_matrix 8x8 F32 tile micro-kernel (Apple7+ Metal 2.3+).
    pub const SIMDGROUP: &str = include_str!("../shaders/simdgroup.metal");
    pub const ALL: [(&str, &str); 4] = [
        ("matmul.metal", MATMUL),
        ("ops.metal", OPS),
        ("attention.metal", ATTENTION),
        ("simdgroup.metal", SIMDGROUP),
    ];
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
mod metal;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub use metal::{new_backend, query_device_memory, MetalBackend, MetalDevice};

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
        for entry in ["rmsnorm", "rope", "swiglu", "softmax", "add_residual", "axpy", "dot"] {
            assert!(
                shaders::OPS.contains(&format!("kernel void {entry}(")),
                "ops.metal missing {entry}"
            );
        }
        assert!(shaders::ATTENTION.contains("kernel void flash_attn("));
        assert!(shaders::ATTENTION.contains("threadgroup_barrier"));
        assert!(shaders::MATMUL.contains("[[buffer(0)]]"));
        assert!(shaders::SIMDGROUP.contains("simdgroup_matrix"));
        assert!(shaders::SIMDGROUP.contains("simdgroup_multiply_accumulate"));
    }
}

#[cfg(all(test, feature = "metal", any(target_os = "macos", target_os = "ios")))]
mod metal_tests;
