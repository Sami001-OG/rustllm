//! Vulkan 1.2+ compute backend for `rustllm`.
//!
//! The crate is inert and dependency-free in the default CPU build. Enable
//! the `vulkan` feature (forwarded by `rustllm-cli --features vulkan`) to
//! build the real backend. WGSL compute shaders in `shaders/` are validated
//! and translated to SPIR-V with pure-Rust `naga` (zero C/C++ toolchain);
//! `ash` loads the Vulkan loader dynamically at runtime.
//!
//! Supported weight formats on the GPU path: F32, Q4_K, Q6_K, Q8_0, TQ1_0,
//! TQ2_0. Other formats fall back losslessly to the CPU SIMD backend per
//! operation, while layers `0..gpu_layers` are pinned on the Vulkan device
//! with a GPU-resident F32 KV mirror and online-softmax FlashAttention.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

/// WGSL shader sources (always available for structural validation).
pub mod shaders {
    pub const MATMUL: &str = include_str!("../shaders/matmul.wgsl");
    pub const OPS: &str = include_str!("../shaders/ops.wgsl");
    pub const ATTENTION: &str = include_str!("../shaders/attention.wgsl");
    pub const QUANT: &str = include_str!("../shaders/quant.wgsl");
    pub const QUANTIZE: &str = include_str!("../shaders/quantize.wgsl");
    pub const KV: &str = include_str!("../shaders/kv.wgsl");
    pub const ALL: [(&str, &str); 6] = [
        ("matmul.wgsl", MATMUL),
        ("ops.wgsl", OPS),
        ("attention.wgsl", ATTENTION),
        ("quant.wgsl", QUANT),
        ("quantize.wgsl", QUANTIZE),
        ("kv.wgsl", KV),
    ];
}

#[cfg(all(
    feature = "vulkan",
    any(target_os = "linux", target_os = "android", target_os = "windows")
))]
mod vulkan;

#[cfg(all(
    feature = "vulkan",
    any(target_os = "linux", target_os = "android", target_os = "windows")
))]
pub use vulkan::{
    compile_wgsl, new_backend, probe_device_memory, query_device_memory, VulkanBackend, VulkanDevice,
};

#[cfg(all(
    feature = "vulkan",
    not(any(target_os = "linux", target_os = "android", target_os = "windows"))
))]
compile_error!("rustllm-gpu-vulkan/vulkan is only supported on Linux, Android and Windows");

#[cfg(test)]
mod structure_tests {
    use super::shaders;

    /// Structural shader validation runs even without the `vulkan` feature so
    /// default workspace tests catch accidental corruption of the WGSL files.
    #[test]
    fn wgsl_sources_have_balanced_delimiters_and_entry_points() {
        for (name, src) in shaders::ALL {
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
                assert!(paren >= 0, "{name}: unbalanced parentheses");
            }
            assert_eq!(depth, 0, "{name}: unbalanced braces");
            assert_eq!(paren, 0, "{name}: unbalanced parentheses");
            assert!(src.contains("@compute"), "{name}: missing compute entry point");
            assert!(src.contains("@workgroup_size(64)"), "{name}: missing workgroup size");
        }
        for entry in ["matmul_f32", "matmul_f16", "matmul_q4_k", "matmul_q6_k", "matmul_q8_0", "matmul_tq1_0", "matmul_tq2_0"] {
            assert!(shaders::MATMUL.contains(entry));
        }
        for entry in ["matmul_q4_k_q8", "matmul_q6_k_q8", "matmul_q5_0_q8", "matmul_q8_0_q8", "matmul_tq1_0_q8", "matmul_tq2_0_q8"] {
            assert!(shaders::QUANT.contains(entry));
        }
        for entry in ["quantize_q8_0", "quantize_q8_k"] {
            assert!(shaders::QUANTIZE.contains(entry));
        }
        assert!(shaders::KV.contains("copy_kv"));
        for entry in ["rmsnorm", "rmsnorm_rows", "rope", "swiglu", "softmax", "add_residual", "axpy", "dot", "bias_add"] {
            assert!(shaders::OPS.contains(entry));
        }
        assert!(shaders::ATTENTION.contains("flash_attn"));
    }
}

#[cfg(all(test, feature = "vulkan", any(target_os = "linux", target_os = "android", target_os = "windows")))]
mod vulkan_tests;
