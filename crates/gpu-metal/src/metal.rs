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
use rustllm_core::{CoreError, GpuBackend, GpuDevice, ModelConfig};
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

const ENTRY_NAMES: [(&str, &str); 14] = [
    ("matmul_f32", "matmul_f32_"),
    ("matmul_q4_k", "matmul_q4_k"),
    ("matmul_q6_k", "matmul_q6_k"),
    ("matmul_q8_0", "matmul_q8_0_"),
    ("matmul_tq1_0", "matmul_tq1_0_"),
    ("matmul_tq2_0", "matmul_tq2_0_"),
    ("rmsnorm", "rmsnorm"),
    ("rope", "rope"),
    ("swiglu", "swiglu"),
    ("softmax", "softmax"),
    ("add_residual", "add_residual"),
    ("axpy", "axpy"),
    ("dot", "dot"),
    ("flash_attn", "flash_attn"),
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
            "rmsnorm" | "softmax" => &[256, 16],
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
        let sources: [(&str, &[&str]); 3] = [
            (
                shaders::MATMUL,
                &[
                    "matmul_f32_",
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
                    "rope",
                    "swiglu",
                    "softmax",
                    "add_residual",
                    "axpy",
                    "dot",
                ],
            ),
            (shaders::ATTENTION, &["flash_attn"]),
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

    fn entry_for(ty: TensorType) -> Option<&'static str> {
        match ty {
            TensorType::F32 => Some("matmul_f32"),
            TensorType::Q4_K => Some("matmul_q4_k"),
            TensorType::Q6_K => Some("matmul_q6_k"),
            TensorType::Q8_0 => Some("matmul_q8_0"),
            TensorType::TQ1_0 => Some("matmul_tq1_0"),
            TensorType::TQ2_0 => Some("matmul_tq2_0"),
            _ => None,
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
        let entry = Self::entry_for(ty)
            .ok_or_else(|| err(format!("unsupported Metal GEMM type {}", ty.name())))?;
        let total = batch.checked_mul(nrows).ok_or_else(|| err("gemm overflow"))?;
        if out.len() < total || xs.len() < batch.saturating_mul(ncols) {
            return Err(err("gemm buffer size mismatch"));
        }
        let mut st = self.lock()?;
        ensure(&mut st.xs, &self.core, xs.len() * 4)?;
        st.xs.write_f32(xs);
        ensure(&mut st.out, &self.core, total * 4)?;
        let params = [u32_of(batch, "batch")?, u32_of(nrows, "nrows")?, u32_of(ncols, "ncols")?];
        let groups = u32_of(total.div_ceil(64), "gemm groups")?;
        let h_xs = st.xs.clone();
        let h_out = st.out.clone();
        let h_params = st.params.clone();
        let bufs = [
            Some(weight),
            Some(&h_xs),
            Some(&h_out),
            None,
            None,
            None,
            None,
            Some(&h_params),
        ];
        st.dispatch(&self.core, entry, bufs, &params, groups)?;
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
