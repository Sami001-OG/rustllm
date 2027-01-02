//! Metal device implementation using `objc2-metal` and embedded MSL kernels.
//! All buffers use MTLStorageModeShared (Apple Silicon unified memory); host
//! staging reads/writes map the same allocation the GPU executes against.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLFunction, MTLLibrary, MTLResourceOptions, MTLSize,
};
use rustllm_core::budget::GpuMemoryInfo;
use rustllm_core::{CoreError, GpuBackend, GpuDevice, GpuResident, ModelConfig};
use rustllm_kernels::quant::{f16_to_f32, f32_to_f16, TensorType};
use rustllm_kernels::{KernelBackend, RopeLayout};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::shaders;

pub type MetalBackend = GpuBackend<MetalDevice>;

fn err(msg: impl Into<String>) -> CoreError {
    CoreError::Kernel(format!("metal: {}", msg.into()))
}

const ENTRY_NAMES: [(&str, &str); 26] = [
    ("matmul_f32", "matmul_f32_"),
    ("matmul_f16", "matmul_f16_"),
    ("matmul_q4_k", "matmul_q4_k"),
    ("matmul_q6_k", "matmul_q6_k"),
    ("matmul_q8_0", "matmul_q8_0_"),
    ("matmul_tq1_0", "matmul_tq1_0_"),
    ("matmul_tq2_0", "matmul_tq2_0_"),
    ("rmsnorm", "rmsnorm"),
    ("rmsnorm_rows", "rmsnorm_rows"),
    ("rope", "rope"),
    ("swiglu", "swiglu"),
    ("softmax", "softmax"),
    ("add_residual", "add_residual"),
    ("axpy", "axpy"),
    ("dot", "dot"),
    ("bias_add", "bias_add"),
    ("flash_attn", "flash_attn"),
    ("matmul_q4_k_q8", "matmul_q4_k_q8_"),
    ("matmul_q6_k_q8", "matmul_q6_k_q8_"),
    ("matmul_q5_0_q8", "matmul_q5_0_q8_"),
    ("matmul_q8_0_q8", "matmul_q8_0_q8_"),
    ("matmul_tq1_0_q8", "matmul_tq1_0_q8_"),
    ("matmul_tq2_0_q8", "matmul_tq2_0_q8_"),
    ("quantize_q8_0", "quantize_q8_0_"),
    ("quantize_q8_k", "quantize_q8_k"),
    ("copy_kv", "copy_kv"),
];

struct MetalCore {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    _libraries: Vec<Retained<ProtocolObject<dyn MTLLibrary>>>,
    name: String,
    working_set: u64,
    unified_memory: bool,
    sizes: MetalBuf,
}

unsafe impl Send for MetalCore {}
unsafe impl Sync for MetalCore {}

pub struct MetalBuf {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

unsafe impl Send for MetalBuf {}
unsafe impl Sync for MetalBuf {}

impl Clone for MetalBuf {
    fn clone(&self) -> Self {
        Self {
            buf: self.buf.clone(),
            len: self.len,
        }
    }
}

impl MetalBuf {
    fn new_shared(device: &ProtocolObject<dyn MTLDevice>, len: usize) -> Result<Self, CoreError> {
        let size = len.max(16);
        let buf = device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| err("newBufferWithLength_options failed"))?;
        Ok(Self { buf, len: size })
    }

    fn new_with_bytes(device: &ProtocolObject<dyn MTLDevice>, data: &[u8]) -> Result<Self, CoreError> {
        let b = Self::new_shared(device, data.len().max(1))?;
        b.write_bytes(data);
        Ok(b)
    }

    /// Wrap caller-provided page-aligned memory zero-copy in a shared MTLBuffer.
    /// # Safety
    /// `ptr` must remain valid for the lifetime of the returned buffer.
    unsafe fn wrap_no_copy(
        device: &ProtocolObject<dyn MTLDevice>,
        ptr: *mut u8,
        len: usize,
    ) -> Result<Self, CoreError> {
        let nonnull = NonNull::new(ptr as *mut c_void).ok_or_else(|| err("null no-copy pointer"))?;
        let buf = device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                nonnull,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .ok_or_else(|| err("newBufferWithBytesNoCopy failed"))?;
        Ok(Self { buf, len })
    }

    #[inline]
    fn contents_ptr(&self) -> *mut u8 {
        self.buf.contents().as_ptr() as *mut u8
    }

    #[inline]
    fn write_bytes(&self, data: &[u8]) {
        assert!(data.len() <= self.len, "MetalBuf write overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.contents_ptr(), data.len());
        }
    }

    #[inline]
    fn write_f32(&self, data: &[f32]) {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.write_bytes(bytes);
    }

    #[inline]
    fn write_u32(&self, data: &[u32]) {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.write_bytes(bytes);
    }

    #[inline]
    fn read_f32(&self, out: &mut [f32]) {
        assert!(out.len() * 4 <= self.len, "MetalBuf read overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.contents_ptr() as *const f32,
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

struct MetalState {
    pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    dummy: MetalBuf,
    xs: MetalBuf,
    out: MetalBuf,
    aux0: MetalBuf,
    aux1: MetalBuf,
    aux2: MetalBuf,
    params: MetalBuf,
    q8_0: MetalBuf,
    q8_k: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    kv_layers: usize,
    kv_n_kv: usize,
    kv_max_seq: usize,
    kv_hd: usize,
}

fn ensure<'a>(
    slot: &'a mut MetalBuf,
    core: &MetalCore,
    bytes: usize,
) -> Result<&'a MetalBuf, CoreError> {
    let want = bytes.max(16);
    if slot.len < want {
        *slot = MetalBuf::new_shared(&core.device, want)?;
    }
    Ok(slot)
}

impl MetalState {
    fn new(core: &MetalCore) -> Result<Self, CoreError> {
        let dummy = MetalBuf::new_shared(&core.device, 64)?;
        let xs = MetalBuf::new_shared(&core.device, 64)?;
        let out = MetalBuf::new_shared(&core.device, 64)?;
        let aux0 = MetalBuf::new_shared(&core.device, 64)?;
        let aux1 = MetalBuf::new_shared(&core.device, 64)?;
        let aux2 = MetalBuf::new_shared(&core.device, 64)?;
        let params = MetalBuf::new_shared(&core.device, 256)?;
        let q8_0 = MetalBuf::new_shared(&core.device, 64)?;
        let q8_k = MetalBuf::new_shared(&core.device, 64)?;
        let k_buf = MetalBuf::new_shared(&core.device, 16)?;
        let v_buf = MetalBuf::new_shared(&core.device, 16)?;
        Ok(Self {
            pipelines: HashMap::new(),
            dummy,
            xs,
            out,
            aux0,
            aux1,
            aux2,
            params,
            q8_0,
            q8_k,
            k_buf,
            v_buf,
            kv_layers: 0,
            kv_n_kv: 0,
            kv_max_seq: 0,
            kv_hd: 0,
        })
    }

    fn dispatch(
        &mut self,
        core: &MetalCore,
        entry: &str,
        buffers: [Option<&MetalBuf>; 8],
        params: &[u32],
        groups: u32,
    ) -> Result<(), CoreError> {
        if groups == 0 {
            return Ok(());
        }
        let pipeline = self
            .pipelines
            .get(entry)
            .ok_or_else(|| err(format!("missing Metal pipeline {entry}")))?;
        ensure(&mut self.params, core, params.len() * 4)?;
        self.params.write_u32(params);
        let cmd = core.queue.commandBuffer()
            .ok_or_else(|| err("commandBuffer allocation failed"))?;
        let enc = cmd.computeCommandEncoder()
            .ok_or_else(|| err("computeCommandEncoder allocation failed"))?;
        // Naga lowers WGSL `var<workgroup>` globals to MSL `threadgroup`
        // entry-point parameters (without attributes), which Metal requires
        // the host to allocate via setThreadgroupMemoryLength:atIndex:.
        let tg_sizes: &[usize] = match entry {
            "rmsnorm" | "rmsnorm_rows" | "softmax" => &[256, 16],
            "dot" => &[256],
            "flash_attn" => &[1024, 256, 16],
            _ => &[],
        };
        unsafe {
            enc.setComputePipelineState(pipeline);
            for (idx, &len) in tg_sizes.iter().enumerate() {
                enc.setThreadgroupMemoryLength_atIndex(len, idx);
            }
            for i in 0..8 {
                let b = buffers[i].unwrap_or(&self.dummy);
                enc.setBuffer_offset_atIndex(Some(&b.buf), 0, i);
            }
            enc.setBuffer_offset_atIndex(Some(&core.sizes.buf), 0, 20);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: groups as usize, height: 1, depth: 1 },
                MTLSize { width: 64, height: 1, depth: 1 },
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        }
        if cmd.status() == MTLCommandBufferStatus::Error {
            return Err(err(format!("Metal command buffer error in {entry}")));
        }
        Ok(())
    }
}

pub struct MetalDevice {
    core: Arc<MetalCore>,
    state: Mutex<MetalState>,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn new() -> Result<Self, CoreError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| err("no Metal device (MTLCreateSystemDefaultDevice returned nil)"))?;
        let queue = device.newCommandQueue()
            .ok_or_else(|| err("newCommandQueue failed"))?;
        let name = device.name().to_string();
        let working_set = device.recommendedMaxWorkingSetSize();
        let unified_memory = device.hasUnifiedMemory();
        let mut pipelines = HashMap::new();
        let mut libraries = Vec::new();
        let sources: [(&str, &[&str]); 6] = [
            (
                shaders::MATMUL,
                &[
                    "matmul_f32_",
                    "matmul_f16_",
                    "matmul_q4_k",
                    "matmul_q6_k",
                    "matmul_q8_0_",
                    "matmul_tq1_0_",
                    "matmul_tq2_0_",
                ],
            ),
            (
                shaders::OPS,
                &[
                    "rmsnorm",
                    "rmsnorm_rows",
                    "rope",
                    "swiglu",
                    "softmax",
                    "add_residual",
                    "axpy",
                    "dot",
                    "bias_add",
                ],
            ),
            (shaders::ATTENTION, &["flash_attn"]),
            (
                shaders::QUANT,
                &[
                    "matmul_q4_k_q8_",
                    "matmul_q6_k_q8_",
                    "matmul_q5_0_q8_",
                    "matmul_q8_0_q8_",
                    "matmul_tq1_0_q8_",
                    "matmul_tq2_0_q8_",
                ],
            ),
            (shaders::QUANTIZE, &["quantize_q8_0_", "quantize_q8_k"]),
            (shaders::KV, &["copy_kv"]),
        ];
        for (src, _) in sources.iter() {
            let ns_src = NSString::from_str(src);
            let lib = device.newLibraryWithSource_options_error(&ns_src, None)
                .map_err(|e| err(format!("MSL compile failed: {e:?}")))?;
            libraries.push(lib);
        }
        // Pair each canonical entry name with the MSL symbol generated by naga.
        for (idx, (_, names)) in sources.iter().enumerate() {
            let lib = &libraries[idx];
            for (canonical, actual) in ENTRY_NAMES {
                if !names.contains(&actual) {
                    continue;
                }
                let ns_name = NSString::from_str(actual);
                let func: Retained<ProtocolObject<dyn MTLFunction>> =
                    lib.newFunctionWithName(&ns_name)
                .ok_or_else(|| err(format!("missing MSL function {actual}")))?;
                let pipeline = device.newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| err(format!("pipeline {actual} failed: {e:?}")))?;
                pipelines.insert(canonical.to_string(), pipeline);
            }
        }
        let sizes = MetalBuf::new_shared(&device, 32)?;
        sizes.write_u32(&[u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX]);
        let core = Arc::new(MetalCore {
            device,
            queue,
            _libraries: libraries,
            name,
            working_set,
            unified_memory,
            sizes,
        });
        let mut state = MetalState::new(&core)?;
        state.pipelines = pipelines;
        Ok(Self {
            core,
            state: Mutex::new(state),
        })
    }

    pub fn uses_unified_memory(&self) -> bool {
        self.core.unified_memory
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, MetalState>, CoreError> {
        self.state.lock().map_err(|_| err("device mutex poisoned"))
    }

    fn gemm_path(ty: TensorType) -> Option<(Option<&'static str>, &'static str, bool)> {
        match ty {
            TensorType::F32 => Some((None, "matmul_f32", false)),
            TensorType::F16 => Some((None, "matmul_f16", false)),
            TensorType::Q4_K => Some((Some("quantize_q8_k"), "matmul_q4_k_q8", true)),
            TensorType::Q6_K => Some((Some("quantize_q8_k"), "matmul_q6_k_q8", true)),
            TensorType::Q5_0 => Some((Some("quantize_q8_0"), "matmul_q5_0_q8", true)),
            TensorType::Q8_0 => Some((Some("quantize_q8_0"), "matmul_q8_0_q8", true)),
            TensorType::TQ1_0 => Some((Some("quantize_q8_0"), "matmul_tq1_0_q8", true)),
            TensorType::TQ2_0 => Some((Some("quantize_q8_0"), "matmul_tq2_0_q8", true)),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm_handles(
        &self,
        st: &mut MetalState,
        ty: TensorType,
        weight: &MetalBuf,
        xs: &MetalBuf,
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: &MetalBuf,
    ) -> Result<(), CoreError> {
        let (quant_entry, matmul_entry, is_k) = Self::gemm_path(ty)
            .ok_or_else(|| err(format!("unsupported Metal GEMM type {}", ty.name())))?;
        if let Some(qentry) = quant_entry {
            let block = if is_k { 256usize } else { 32usize };
            let bytes = if is_k {
                batch * (ncols / 256) * 292
            } else {
                batch * (ncols / 32) * 34
            };
            let qbuf = if is_k {
                ensure(&mut st.q8_k, &self.core, bytes.max(16))?.clone()
            } else {
                ensure(&mut st.q8_0, &self.core, bytes.max(16))?.clone()
            };
            let qparams = [u32_of(batch, "batch")?, u32_of(ncols, "ncols")?];
            let qgroups = u32_of(
                (batch * (ncols / block)).div_ceil(64),
                "quantize groups",
            )?;
            let h_params = st.params.clone();
            let bufs = [
                Some(xs),
                Some(&qbuf),
                None,
                None,
                None,
                None,
                None,
                Some(&h_params),
            ];
            st.dispatch(&self.core, qentry, bufs, &qparams, qgroups)?;
            let params = [
                u32_of(batch, "batch")?,
                u32_of(nrows, "nrows")?,
                u32_of(ncols, "ncols")?,
            ];
            let groups = u32_of((batch * nrows).div_ceil(64), "gemm groups")?;
            let h_params = st.params.clone();
            let bufs = [
                Some(weight),
                Some(&qbuf),
                Some(out),
                None,
                None,
                None,
                None,
                Some(&h_params),
            ];
            st.dispatch(&self.core, matmul_entry, bufs, &params, groups)
        } else {
            let params = [
                u32_of(batch, "batch")?,
                u32_of(nrows, "nrows")?,
                u32_of(ncols, "ncols")?,
            ];
            let groups = u32_of((batch * nrows).div_ceil(64), "gemm groups")?;
            let h_params = st.params.clone();
            let bufs = [
                Some(weight),
                Some(xs),
                Some(out),
                None,
                None,
                None,
                None,
                Some(&h_params),
            ];
            st.dispatch(&self.core, matmul_entry, bufs, &params, groups)
        }
    }
}

fn u32_of(v: usize, what: &str) -> Result<u32, CoreError> {
    u32::try_from(v).map_err(|_| err(format!("{what} exceeds u32")))
}

impl GpuDevice for MetalDevice {
    type Buffer = MetalBuf;

    fn device_name(&self) -> String {
        self.core.name.clone()
    }

    fn memory_info(&self) -> GpuMemoryInfo {
        GpuMemoryInfo {
            total_bytes: self.core.working_set,
            free_bytes: self.core.working_set,
        }
    }

    fn prepare(
        &self,
        cfg: &ModelConfig,
        max_seq: usize,
        max_batch: usize,
        gpu_layers: usize,
    ) -> Result<(), CoreError> {
        let mut st = self.lock()?;
        st.kv_layers = gpu_layers.min(cfg.n_layers);
        st.kv_n_kv = cfg.n_head_kv;
        st.kv_max_seq = max_seq.max(1);
        st.kv_hd = cfg.head_dim;
        let kv_elems = st
            .kv_layers
            .saturating_mul(st.kv_max_seq)
            .saturating_mul(cfg.kv_dim)
            .max(4);
        st.k_buf = MetalBuf::new_shared(&self.core.device, kv_elems * 4)?;
        st.v_buf = MetalBuf::new_shared(&self.core.device, kv_elems * 4)?;
        let mb = max_batch.max(1);
        let max_cols = [
            cfg.n_embd,
            cfg.q_dim,
            cfg.kv_dim,
            cfg.n_ffn.max(1),
            cfg.n_ff_exp.max(1),
            cfg.n_ff_shexp.max(1),
            cfg.head_dim,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let xs_bytes = max_cols.saturating_mul(mb).max(cfg.n_head * cfg.head_dim).max(4) * 4;
        let aux_bytes = xs_bytes.max(max_seq).saturating_mul(4);
        ensure(&mut st.xs, &self.core, xs_bytes)?;
        ensure(&mut st.out, &self.core, xs_bytes)?;
        ensure(&mut st.aux0, &self.core, aux_bytes)?;
        ensure(&mut st.aux1, &self.core, aux_bytes)?;
        ensure(&mut st.aux2, &self.core, aux_bytes)?;
        ensure(&mut st.params, &self.core, 256)?;
        let q0_bytes = mb
            .saturating_mul(max_cols.div_ceil(32))
            .saturating_mul(34)
            .max(16);
        let qk_bytes = mb
            .saturating_mul(max_cols.div_ceil(256))
            .saturating_mul(292)
            .max(16);
        st.q8_0 = MetalBuf::new_shared(&self.core.device, q0_bytes)?;
        st.q8_k = MetalBuf::new_shared(&self.core.device, qk_bytes)?;
        Ok(())
    }

    fn upload_weights(&self, data: &[u8]) -> Result<Self::Buffer, CoreError> {
        MetalBuf::new_with_bytes(&self.core.device, data)
    }

    unsafe fn upload_weights_static(&self, data: &[u8]) -> Result<Self::Buffer, CoreError> {
        // Apple unified memory: zero-copy wrap when page aligned, otherwise
        // allocate a shared unified buffer and copy once (no separate VRAM copy).
        let ptr = data.as_ptr() as usize;
        let page = 16384usize;
        if data.len() >= page && ptr.is_multiple_of(page) && data.len().is_multiple_of(page) {
            MetalBuf::wrap_no_copy(&self.core.device, data.as_ptr() as *mut u8, data.len())
        } else {
            MetalBuf::new_with_bytes(&self.core.device, data)
        }
    }

    fn can_release_host_weight_pages(&self) -> bool {
        false
    }

    fn gemm(
        &self,
        ty: TensorType,
        weight: &Self::Buffer,
        xs: &[f32],
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        let total = batch.checked_mul(nrows).ok_or_else(|| err("gemm overflow"))?;
        if out.len() < total || xs.len() < batch.saturating_mul(ncols) {
            return Err(err("gemm buffer size mismatch"));
        }
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, batch * ncols * 4)?;
        st.xs.write_f32(&xs[..batch * ncols]);
        ensure(&mut st.out, &self.core, total * 4)?;
        let h_xs = st.xs.clone();
        let h_out = st.out.clone();
        self.dispatch_gemm_handles(&mut st, ty, weight, &h_xs, batch, ncols, nrows, &h_out)?;
        st.out.read_f32(&mut out[..total]);
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) -> Result<(), CoreError> {
        if x.len() != w.len() || out.len() < x.len() {
            return Err(err("rmsnorm shape mismatch"));
        }
        let n = x.len();
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(x);
        ensure(&mut st.aux0, &self.core, n * 4)?;
        st.aux0.write_f32(w);
        ensure(&mut st.out, &self.core, n * 4)?;
        let params = [u32_of(n, "n")?, eps.to_bits()];
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_out = st.out.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            Some(&h_out),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "rmsnorm", bufs, &params, 1)?;
        st.out.read_f32(&mut out[..n]);
        Ok(())
    }

    fn rope(
        &self,
        layout: RopeLayout,
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), CoreError> {
        let half = rope_dim / 2;
        if half == 0 || cos.len() < half || sin.len() < half || x.len() < n_heads * head_dim {
            return Err(err("rope shape mismatch"));
        }
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, x.len() * 4)?;
        st.xs.write_f32(x);
        ensure(&mut st.aux0, &self.core, half * 4)?;
        st.aux0.write_f32(&cos[..half]);
        ensure(&mut st.aux1, &self.core, half * 4)?;
        st.aux1.write_f32(&sin[..half]);
        let layout_u32 = match layout {
            RopeLayout::Adjacent => 0u32,
            RopeLayout::NeoX => 1u32,
        };
        let params = [
            1u32,
            u32_of(n_heads, "n_heads")?,
            u32_of(head_dim, "head_dim")?,
            u32_of(rope_dim, "rope_dim")?,
            layout_u32,
        ];
        let groups = u32_of((n_heads * half).div_ceil(64), "rope groups")?;
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_aux1 = st.aux1.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            Some(&h_aux1),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "rope", bufs, &params, groups)?;
        st.xs.read_f32(x);
        Ok(())
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), CoreError> {
        if gate.len() != up.len() {
            return Err(err("swiglu shape mismatch"));
        }
        let n = gate.len();
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(gate);
        ensure(&mut st.aux0, &self.core, n * 4)?;
        st.aux0.write_f32(up);
        ensure(&mut st.out, &self.core, n * 4)?;
        let params = [u32_of(n, "n")?];
        let groups = u32_of(n.div_ceil(64), "swiglu groups")?;
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_out = st.out.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            Some(&h_out),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "swiglu", bufs, &params, groups)?;
        st.out.read_f32(gate);
        Ok(())
    }

    fn softmax(&self, x: &mut [f32]) -> Result<(), CoreError> {
        let n = x.len();
        if n == 0 {
            return Ok(());
        }
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(x);
        let params = [u32_of(n, "n")?];
                let h_xs = st.xs.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "softmax", bufs, &params, 1)?;
        st.xs.read_f32(x);
        Ok(())
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("add_residual shape mismatch"));
        }
        let n = dst.len();
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(dst);
        ensure(&mut st.aux0, &self.core, n * 4)?;
        st.aux0.write_f32(src);
        let params = [u32_of(n, "n")?];
        let groups = u32_of(n.div_ceil(64), "add groups")?;
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            None,
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "add_residual", bufs, &params, groups)?;
        st.xs.read_f32(dst);
        Ok(())
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("axpy shape mismatch"));
        }
        let n = dst.len();
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(dst);
        ensure(&mut st.aux0, &self.core, n * 4)?;
        st.aux0.write_f32(src);
        let params = [u32_of(n, "n")?, alpha.to_bits()];
        let groups = u32_of(n.div_ceil(64), "axpy groups")?;
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            None,
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "axpy", bufs, &params, groups)?;
        st.xs.read_f32(dst);
        Ok(())
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
        if a.len() != b.len() {
            return Err(err("dot shape mismatch"));
        }
        let n = a.len();
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, n * 4)?;
        st.xs.write_f32(a);
        ensure(&mut st.aux0, &self.core, n * 4)?;
        st.aux0.write_f32(b);
        ensure(&mut st.out, &self.core, 16)?;
        let params = [u32_of(n, "n")?];
                let h_xs = st.xs.clone();
        let h_aux0 = st.aux0.clone();
        let h_out = st.out.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_aux0),
            Some(&h_out),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "dot", bufs, &params, 1)?;
        let mut result = [0.0f32; 1];
        st.out.read_f32(&mut result);
        Ok(result[0])
    }

    fn copy_kv(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        start_pos: usize,
        k: &[f32],
        v: &[f32],
        n_tokens: usize,
    ) -> Result<(), CoreError> {
        let st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("copy_kv layer not pinned on GPU"));
        }
        let hd = cfg.head_dim;
        let n_kv = cfg.n_head_kv;
        let kvd = cfg.kv_dim;
        let len = n_tokens * kvd;
        if k.len() < len || v.len() < len {
            return Err(err("copy_kv input too small"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv exceeds planned GPU KV capacity"));
        }
        let kptr = st.k_buf.contents_ptr() as *mut f32;
        let vptr = st.v_buf.contents_ptr() as *mut f32;
        // Mirror attention.metal's `[layer][kv_head][pos][dim]` layout and
        // round through F16 to match the engine's default F16 KV precision.
        for t in 0..n_tokens {
            let pos = start_pos + t;
            for h in 0..n_kv {
                let src = t * kvd + h * hd;
                let dst = ((layer * n_kv + h) * st.kv_max_seq + pos) * hd;
                for j in 0..hd {
                    unsafe {
                        *kptr.add(dst + j) = f16_to_f32(f32_to_f16(k[src + j]));
                        *vptr.add(dst + j) = f16_to_f32(f32_to_f16(v[src + j]));
                    }
                }
            }
        }
        Ok(())
    }

    fn attention_gqa(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        q: &[f32],
        n_tokens: usize,
        start_pos: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        let hd = cfg.head_dim;
        if hd > 256 {
            return Err(err("head_dim > 256 unsupported by FlashAttention shader"));
        }
        let qd = cfg.q_dim;
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let need = n_tokens * qd;
        if q.len() < need || out.len() < need {
            return Err(err("attention buffers too small"));
        }
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("attention layer not pinned on GPU"));
        }
        let total_len = start_pos + n_tokens;
        if total_len > st.kv_max_seq {
            return Err(err("attention exceeds planned GPU KV capacity"));
        }
        ensure(&mut st.xs, &self.core, need * 4)?;
        st.xs.write_f32(&q[..need]);
        ensure(&mut st.out, &self.core, need * 4)?;
        let layer_off = layer * st.kv_max_seq * cfg.kv_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let params = [
            u32_of(n_head, "n_head")?,
            u32_of(n_kv, "n_kv")?,
            u32_of(hd, "hd")?,
            u32_of(total_len, "total_len")?,
            u32_of(start_pos, "start_pos")?,
            u32_of(n_tokens, "n_tokens")?,
            u32_of(qd, "qd")?,
            u32_of(layer_off, "layer_off")?,
            u32_of(st.kv_max_seq, "max_seq")?,
            scale.to_bits(),
        ];
        let groups = u32_of(n_tokens.saturating_mul(n_head), "attention groups")?;
                let h_xs = st.xs.clone();
        let h_k_buf = st.k_buf.clone();
        let h_v_buf = st.v_buf.clone();
        let h_out = st.out.clone();
        let h_params = st.params.clone();
let bufs = [
            Some(&h_xs),
            Some(&h_k_buf),
            Some(&h_v_buf),
            Some(&h_out),
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "flash_attn", bufs, &params, groups)?;
        st.out.read_f32(&mut out[..need]);
        Ok(())
    }

    fn reset_kv(&self) {}
    fn truncate_kv(&self, _new_len: usize) {}
}

impl GpuResident for MetalDevice {
    type F32Tensor = MetalBuf;

    fn f32_alloc(&self, len: usize) -> Result<Self::F32Tensor, CoreError> {
        MetalBuf::new_shared(&self.core.device, len.max(1) * 4)
    }

    fn f32_upload(&self, data: &[f32]) -> Result<Self::F32Tensor, CoreError> {
        let buf = MetalBuf::new_shared(&self.core.device, data.len().max(1) * 4)?;
        buf.write_f32(data);
        Ok(buf)
    }

    fn f32_write(
        &self,
        dst: &Self::F32Tensor,
        offset: usize,
        data: &[f32],
    ) -> Result<(), CoreError> {
        if (offset + data.len()) * 4 > dst.len {
            return Err(err("f32_write out of bounds"));
        }
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                dst.contents_ptr().add(offset * 4),
                data.len() * 4,
            );
        }
        Ok(())
    }

    fn f32_read(
        &self,
        src: &Self::F32Tensor,
        offset: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        if (offset + out.len()) * 4 > src.len {
            return Err(err("f32_read out of bounds"));
        }
        if out.is_empty() {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.contents_ptr().add(offset * 4),
                out.as_mut_ptr() as *mut u8,
                out.len() * 4,
            );
        }
        Ok(())
    }

    fn rmsnorm_rows_dev(
        &self,
        x: &Self::F32Tensor,
        x_off: usize,
        w: &Self::F32Tensor,
        out: &Self::F32Tensor,
        out_off: usize,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<(), CoreError> {
        if x_off != 0 || out_off != 0 {
            return Err(err("rmsnorm_rows_dev non-zero offset unsupported"));
        }
        if rows * cols * 4 > x.len || cols * 4 > w.len || rows * cols * 4 > out.len {
            return Err(err("rmsnorm_rows_dev bounds"));
        }
        let mut st = self.lock()?;
        let params = [u32_of(rows, "rows")?, u32_of(cols, "cols")?, eps.to_bits()];
        let h_params = st.params.clone();
        let bufs = [
            Some(x),
            Some(w),
            Some(out),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "rmsnorm_rows", bufs, &params, u32_of(rows, "rows")?)
    }

    fn gemm_dev(
        &self,
        ty: TensorType,
        weight: &Self::Buffer,
        xs: &Self::F32Tensor,
        xs_off: usize,
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: &Self::F32Tensor,
        out_off: usize,
    ) -> Result<(), CoreError> {
        if xs_off != 0 || out_off != 0 {
            return Err(err("gemm_dev non-zero offset unsupported"));
        }
        if batch * ncols * 4 > xs.len || batch * nrows * 4 > out.len {
            return Err(err("gemm_dev bounds"));
        }
        let mut st = self.lock()?;
        self.dispatch_gemm_handles(&mut st, ty, weight, xs, batch, ncols, nrows, out)
    }

    fn rope_dev(
        &self,
        layout: RopeLayout,
        x: &Self::F32Tensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        cos: &Self::F32Tensor,
        sin: &Self::F32Tensor,
    ) -> Result<(), CoreError> {
        let half = rope_dim / 2;
        let need = n_tokens * n_heads * head_dim;
        let rneed = n_tokens * half;
        if need * 4 > x.len || rneed * 4 > cos.len || rneed * 4 > sin.len {
            return Err(err("rope_dev bounds"));
        }
        let mut st = self.lock()?;
        let layout_u32 = match layout {
            RopeLayout::Adjacent => 0u32,
            RopeLayout::NeoX => 1u32,
        };
        let params = [
            u32_of(n_tokens, "n_tokens")?,
            u32_of(n_heads, "n_heads")?,
            u32_of(head_dim, "head_dim")?,
            u32_of(rope_dim, "rope_dim")?,
            layout_u32,
        ];
        let groups = u32_of(
            (n_tokens * n_heads * half).div_ceil(64),
            "rope groups",
        )?;
        let h_params = st.params.clone();
        let bufs = [
            Some(x),
            Some(cos),
            Some(sin),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "rope", bufs, &params, groups)
    }

    fn copy_kv_dev(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        start_pos: usize,
        k: &Self::F32Tensor,
        v: &Self::F32Tensor,
        n_tokens: usize,
    ) -> Result<(), CoreError> {
        let kvd = cfg.kv_dim;
        let need = n_tokens * kvd;
        if need * 4 > k.len || need * 4 > v.len {
            return Err(err("copy_kv_dev bounds"));
        }
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("copy_kv_dev layer not pinned on GPU"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv_dev exceeds planned GPU KV capacity"));
        }
        let layer_off = layer * st.kv_n_kv * st.kv_max_seq * st.kv_hd;
        let params = [
            u32_of(n_tokens, "n_tokens")?,
            u32_of(start_pos, "start_pos")?,
            u32_of(cfg.n_head_kv, "n_kv")?,
            u32_of(cfg.head_dim, "hd")?,
            u32_of(st.kv_max_seq, "max_seq")?,
            u32_of(layer_off, "layer_off")?,
        ];
        let groups = u32_of(need.div_ceil(64), "copy_kv groups")?;
        let kbuf = st.k_buf.clone();
        let vbuf = st.v_buf.clone();
        let h_params = st.params.clone();
        let bufs = [
            Some(k),
            Some(v),
            Some(&kbuf),
            Some(&vbuf),
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "copy_kv", bufs, &params, groups)
    }

    fn attention_dev(
        &self,
        cfg: &ModelConfig,
        layer: usize,
        q: &Self::F32Tensor,
        n_tokens: usize,
        start_pos: usize,
        out: &Self::F32Tensor,
    ) -> Result<(), CoreError> {
        let hd = cfg.head_dim;
        if hd > 256 {
            return Err(err("head_dim > 256 unsupported by FlashAttention shader"));
        }
        let need = n_tokens * cfg.q_dim;
        if need * 4 > q.len || need * 4 > out.len {
            return Err(err("attention_dev bounds"));
        }
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("attention_dev layer not pinned on GPU"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("attention_dev exceeds planned GPU KV capacity"));
        }
        let total_len = start_pos + n_tokens;
        let layer_off = layer * st.kv_n_kv * st.kv_max_seq * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let params = [
            u32_of(cfg.n_head, "n_head")?,
            u32_of(cfg.n_head_kv, "n_kv")?,
            u32_of(hd, "hd")?,
            u32_of(total_len, "total_len")?,
            u32_of(start_pos, "start_pos")?,
            u32_of(n_tokens, "n_tokens")?,
            u32_of(cfg.q_dim, "qd")?,
            u32_of(layer_off, "layer_off")?,
            u32_of(st.kv_max_seq, "max_seq")?,
            scale.to_bits(),
        ];
        let groups = u32_of(n_tokens.saturating_mul(cfg.n_head), "attention groups")?;
        let kbuf = st.k_buf.clone();
        let vbuf = st.v_buf.clone();
        let h_params = st.params.clone();
        let bufs = [
            Some(q),
            Some(&kbuf),
            Some(&vbuf),
            Some(out),
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "flash_attn", bufs, &params, groups)
    }

    fn swiglu_dev(
        &self,
        gate: &Self::F32Tensor,
        up: &Self::F32Tensor,
        n: usize,
    ) -> Result<(), CoreError> {
        if n * 4 > gate.len || n * 4 > up.len {
            return Err(err("swiglu_dev bounds"));
        }
        let mut st = self.lock()?;
        let params = [u32_of(n, "n")?];
        let groups = u32_of(n.div_ceil(64), "swiglu groups")?;
        let h_params = st.params.clone();
        let bufs = [
            Some(gate),
            Some(up),
            Some(gate),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "swiglu", bufs, &params, groups)
    }

    fn add_residual_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError> {
        if dst_off != 0 || src_off != 0 {
            return Err(err("add_residual_dev non-zero offset unsupported"));
        }
        if n * 4 > dst.len || n * 4 > src.len {
            return Err(err("add_residual_dev bounds"));
        }
        let mut st = self.lock()?;
        let params = [u32_of(n, "n")?];
        let groups = u32_of(n.div_ceil(64), "add groups")?;
        let h_params = st.params.clone();
        let bufs = [
            Some(dst),
            Some(src),
            None,
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "add_residual", bufs, &params, groups)
    }

    fn bias_add_dev(
        &self,
        out: &Self::F32Tensor,
        out_off: usize,
        bias: &Self::F32Tensor,
        batch: usize,
        nrows: usize,
    ) -> Result<(), CoreError> {
        if out_off != 0 {
            return Err(err("bias_add_dev non-zero offset unsupported"));
        }
        if batch * nrows * 4 > out.len || nrows * 4 > bias.len {
            return Err(err("bias_add_dev bounds"));
        }
        let mut st = self.lock()?;
        let params = [u32_of(batch, "batch")?, u32_of(nrows, "nrows")?];
        let groups = u32_of((batch * nrows).div_ceil(64), "bias groups")?;
        let h_params = st.params.clone();
        let bufs = [
            Some(out),
            Some(bias),
            None,
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, "bias_add", bufs, &params, groups)
    }

    fn copy_f32_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError> {
        if (dst_off + n) * 4 > dst.len || (src_off + n) * 4 > src.len {
            return Err(err("copy_f32_dev bounds"));
        }
        if n == 0 {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.contents_ptr().add(src_off * 4),
                dst.contents_ptr().add(dst_off * 4),
                n * 4,
            );
        }
        Ok(())
    }

    fn sync_dev(&self) -> Result<(), CoreError> {
        Ok(())
    }
}

/// Probe the default Metal device or return a typed error for graceful CPU
/// fallback.
pub fn probe_device_memory() -> Result<GpuMemoryInfo, CoreError> {
    MetalDevice::new().map(|d| d.memory_info())
}

pub fn query_device_memory() -> Option<GpuMemoryInfo> {
    probe_device_memory().ok()
}

pub fn new_backend(layer_limit: Option<usize>, threads: usize) -> Result<MetalBackend, CoreError> {
    let device = MetalDevice::new()?;
    let cpu = rustllm_core::CpuBackend::new(KernelBackend::Auto, threads.max(1))?;
    GpuBackend::new(device, cpu, layer_limit)
}
