//! CUDA backend for `rustllm` using `cudarc` with dynamic driver loading and
//! custom embedded PTX kernels (no CUDA Toolkit required at runtime).
//!
//! Feature-gated behind `cuda` and target-gated to Linux/Windows x86_64 and
//! ARM64. The default CPU build compiles only the inert shader/PTX validation
//! helpers and never links CUDA or cudarc.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

/// CUDA kernel source + precompiled PTX (generated with clang's LLVM NVPTX
/// backend from `cuda/kernels.cu`; embedded for dynamic driver loading).
pub mod kernels {
    pub const CUDA_SOURCE: &str = include_str!("../cuda/kernels.cu");
    pub const PTX: &str = include_str!("../cuda/kernels.ptx");
    pub const REQUIRED_ENTRIES: [&str; 22] = [
        "quantize_q8_0",
        "quantize_q8_k",
        "matmul_f32",
        "matmul_f16",
        "matmul_q4_k",
        "matmul_q6_k",
        "matmul_q5_0",
        "matmul_q8_0",
        "matmul_tq1_0",
        "matmul_tq2_0",
        "matmul_q8_0_dp4a",
        "rmsnorm_kernel",
        "rmsnorm_rows_kernel",
        "bias_add_kernel",
        "rope_kernel",
        "swiglu_kernel",
        "softmax_kernel",
        "add_residual_kernel",
        "axpy_kernel",
        "dot_kernel",
        "copy_kv_kernel",
        "flash_attn_kernel",
    ];
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub use cuda::{new_backend, probe_device_memory, query_device_memory, CudaBackend, CudaDevice};

#[cfg(all(feature = "cuda", not(any(target_os = "linux", target_os = "windows"))))]
compile_error!("rustllm-gpu-cuda/cuda is only supported on Linux and Windows");

/// Validate CUDA source by compiling it to PTX with clang's NVPTX backend.
/// Returns `Ok(None)` when clang is unavailable (pure structural validation
/// still runs via unit tests).
pub fn compile_ptx_source() -> Result<Option<String>, String> {
    let clang = std::env::var_os("CLANG").unwrap_or_else(|| "clang".into());
    // Skip cleanly when clang is absent or lacks the NVPTX backend (e.g.
    // Apple clang on macOS CI runners), so the structural PTX validation test
    // still runs everywhere without false failures.
    match std::process::Command::new(&clang).arg("-print-targets").output() {
        Ok(o) if o.status.success() => {
            let targets = String::from_utf8_lossy(&o.stdout);
            if !targets.to_ascii_lowercase().contains("nvptx") {
                return Ok(None);
            }
        }
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let tmp = std::env::temp_dir().join(format!("rustllm_cuda_{}.cu", std::process::id()));
    let out = std::env::temp_dir().join(format!("rustllm_cuda_{}.ptx", std::process::id()));
    let res = (|| {
        std::fs::write(&tmp, kernels::CUDA_SOURCE).map_err(|e| e.to_string())?;
        let status = std::process::Command::new(&clang)
            .args([
                "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_70",
                "-nocudainc", "-nocudalib", "-O3", "-ffp-contract=off", "-S", "-o",
            ])
            .arg(&out)
            .arg(&tmp)
            .status();
        match status {
            Ok(s) if s.success() => std::fs::read_to_string(&out).map(Some).map_err(|e| e.to_string()),
            Ok(s) => Err(format!("clang NVPTX compile failed: {s}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    })();
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&out);
    res
}

#[cfg(test)]
mod structure_tests {
    use super::{compile_ptx_source, kernels};

    #[test]
    fn ptx_and_cuda_source_are_structurally_valid() {
        let ptx = kernels::PTX;
        assert!(ptx.contains(".version "));
        assert!(ptx.contains(".target sm_70"));
        assert!(ptx.contains(".address_size 64"));
        for entry in kernels::REQUIRED_ENTRIES {
            assert!(
                ptx.contains(&format!(".visible .entry {entry}(")),
                "PTX missing entry {entry}"
            );
            assert!(
                kernels::CUDA_SOURCE.contains(&format!("__global__ void {entry}(")),
                "CUDA source missing entry {entry}"
            );
        }
        assert!(ptx.contains("dp4a.s32.s32"), "PTX must contain DP4A path");
        assert!(ptx.contains("shfl.sync.down.b32"), "PTX must contain warp shuffles");
        assert!(ptx.contains(".reg "), "PTX must declare registers");
        // Every host-loaded PTX entry must exist exactly once and have a
        // non-empty kernel body (balanced braces + ret instruction).
        let mut ptx_entries: Vec<String> = Vec::new();
        for line in ptx.lines() {
            let l = line.trim();
            if let Some(rest) = l.strip_prefix(".visible .entry ") {
                let name = rest.split('(').next().unwrap_or("").trim();
                if !name.is_empty() {
                    ptx_entries.push(name.to_string());
                }
            }
        }
        ptx_entries.sort();
        let mut want_entries: Vec<String> = kernels::REQUIRED_ENTRIES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        want_entries.sort();
        assert_eq!(ptx_entries, want_entries, "PTX entries must match host cudarc names");
        for entry in kernels::REQUIRED_ENTRIES {
            let marker = format!(".visible .entry {entry}(");
            let start = ptx.find(&marker).unwrap_or_else(|| panic!("PTX missing entry {entry}"));
            let open = ptx[start..].find('{').map(|i| start + i).unwrap();
            let mut depth = 0i32;
            let mut close = None;
            for (off, ch) in ptx[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + off);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = close.unwrap_or_else(|| panic!("PTX entry {entry} has unbalanced braces"));
            let body = &ptx[open + 1..close];
            assert!(body.contains("ret;"), "PTX entry {entry} has no ret");
            assert!(body.trim().len() > 16, "PTX entry {entry} body is empty");
        }
        for (label, src) in [("CUDA source", kernels::CUDA_SOURCE), ("PTX", ptx)] {
            let mut depth = 0i32;
            for ch in src.chars() {
                match ch {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    _ => {}
                }
                assert!(depth >= 0, "unbalanced braces in {label}");
            }
            assert_eq!(depth, 0, "unbalanced braces in {label}");
        }
    }

    #[test]
    fn cuda_source_compiles_to_valid_ptx_with_clang() {
        match compile_ptx_source() {
            Ok(Some(ptx)) => {
                assert!(ptx.contains(".version "));
                assert!(ptx.contains(".visible .entry matmul_q4_k("));
                assert!(ptx.contains("dp4a.s32.s32"));
            }
            Ok(None) => eprintln!("clang not found; skipped CUDA->PTX recompile validation"),
            Err(e) => panic!("CUDA source failed clang NVPTX validation: {e}"),
        }
    }
}

#[cfg(all(test, feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod cuda_tests;
