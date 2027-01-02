//! CUDA device implementation using cudarc's dynamic driver API and the
//! embedded PTX kernel module.

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use rustllm_core::budget::GpuMemoryInfo;
use rustllm_core::{CoreError, GpuBackend, GpuDevice, GpuResident, ModelConfig};
use rustllm_kernels::quant::TensorType;
use rustllm_kernels::{KernelBackend, RopeLayout};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub type CudaBackend = GpuBackend<CudaDevice>;

fn err(msg: impl Into<String>) -> CoreError {
    CoreError::Kernel(format!("cuda: {}", msg.into()))
}

fn derr(e: impl std::fmt::Debug) -> CoreError {
    err(format!("{e:?}"))
}

struct CudaCore {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    funcs: HashMap<String, CudaFunction>,
    name: String,
    total_mem: u64,
}

impl CudaCore {
    fn func(&self, name: &str) -> Result<&CudaFunction, CoreError> {
        self.funcs
            .get(name)
            .ok_or_else(|| err(format!("missing CUDA function {name}")))
    }
}

unsafe impl Send for CudaCore {}
unsafe impl Sync for CudaCore {}

pub struct CudaBuf {
    data: CudaSlice<u32>,
}

unsafe impl Send for CudaBuf {}
unsafe impl Sync for CudaBuf {}

pub struct CudaF32 {
    data: UnsafeCell<CudaSlice<f32>>,
    len: usize,
}

unsafe impl Send for CudaF32 {}
unsafe impl Sync for CudaF32 {}

impl CudaF32 {
    fn view(&self, start: usize, end: usize) -> Result<CudaView<'_, f32>, CoreError> {
        let data: &CudaSlice<f32> = unsafe { &*self.data.get() };
        data.try_slice(start..end).ok_or_else(|| err("CudaF32 view out of bounds"))
    }

    fn view_mut(&self, start: usize, end: usize) -> Result<cudarc::driver::CudaViewMut<'_, f32>, CoreError> {
        let data: &mut CudaSlice<f32> = unsafe { &mut *self.data.get() };
        data.try_slice_mut(start..end).ok_or_else(|| err("CudaF32 mutable view out of bounds"))
    }

}

struct CudaState {
    xs: CudaSlice<f32>,
    out: CudaSlice<f32>,
    aux0: CudaSlice<f32>,
    aux1: CudaSlice<f32>,
    aux2: CudaSlice<f32>,
    q8_0: CudaSlice<u32>,
    q8_k: CudaSlice<u32>,
    k_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,
    kv_layers: usize,
    kv_n_kv: usize,
    kv_max_seq: usize,
    kv_hd: usize,
}

pub struct CudaDevice {
    core: Arc<CudaCore>,
    state: Mutex<CudaState>,
}

unsafe impl Send for CudaDevice {}
unsafe impl Sync for CudaDevice {}

fn ensure(slot: &mut CudaSlice<f32>, core: &CudaCore, len: usize) -> Result<(), CoreError> {
    let want = len.max(1);
    if slot.len() < want {
        *slot = core
            .stream
            .alloc_zeros::<f32>(want)
            .map_err(|e| err(format!("alloc staging: {e:?}")))?;
    }
    Ok(())
}

fn ensure_words(slot: &mut CudaSlice<u32>, core: &CudaCore, words: usize) -> Result<(), CoreError> {
    let want = words.max(1);
    if slot.len() < want {
        *slot = core
            .stream
            .alloc_zeros::<u32>(want)
            .map_err(|e| err(format!("alloc quant scratch: {e:?}")))?;
    }
    Ok(())
}

fn upload(core: &CudaCore, dst: &mut CudaSlice<f32>, src: &[f32]) -> Result<(), CoreError> {
    ensure(dst, core, src.len())?;
    if src.is_empty() {
        return Ok(());
    }
    let mut view = dst
        .try_slice_mut(0..src.len())
        .ok_or_else(|| err("staging subview"))?;
    core.stream
        .memcpy_htod(src, &mut view)
        .map_err(|e| err(format!("memcpy_htod: {e:?}")))
}

fn download(
    core: &CudaCore,
    src: &CudaSlice<f32>,
    dst: &mut [f32],
) -> Result<(), CoreError> {
    if dst.is_empty() {
        return Ok(());
    }
    core.stream
        .synchronize()
        .map_err(|e| err(format!("stream sync: {e:?}")))?;
    let view = src
        .try_slice(0..dst.len())
        .ok_or_else(|| err("output subview"))?;
    core.stream
        .memcpy_dtoh(&view, dst)
        .map_err(|e| err(format!("memcpy_dtoh: {e:?}")))?;
    core.stream
        .synchronize()
        .map_err(|e| err(format!("stream sync: {e:?}")))?;
    Ok(())
}

fn i32_arg(v: usize, what: &str) -> Result<i32, CoreError> {
    i32::try_from(v).map_err(|_| err(format!("{what} overflow")))
}

fn ensure_quant(
    st: &mut CudaState,
    core: &CudaCore,
    ty: TensorType,
    batch: usize,
    ncols: usize,
) -> Result<(), CoreError> {
    match ty {
        TensorType::Q4_K | TensorType::Q6_K => {
            let bytes = batch
                .checked_mul(ncols / 256)
                .and_then(|v| v.checked_mul(292))
                .ok_or_else(|| err("q8_k scratch overflow"))?;
            ensure_words(&mut st.q8_k, core, bytes.div_ceil(4))?;
        }
        TensorType::Q5_0
        | TensorType::Q8_0
        | TensorType::TQ1_0
        | TensorType::TQ2_0 => {
            let bytes = batch
                .checked_mul(ncols / 32)
                .and_then(|v| v.checked_mul(34))
                .ok_or_else(|| err("q8_0 scratch overflow"))?;
            ensure_words(&mut st.q8_0, core, bytes.div_ceil(4))?;
        }
        _ => {}
    }
    Ok(())
}

fn launch_quant_gemm(
    core: &CudaCore,
    st: &CudaState,
    ty: TensorType,
    weight: &CudaSlice<u32>,
    xs: &CudaView<'_, f32>,
    batch: usize,
    ncols: usize,
    nrows: usize,
    out: &CudaView<'_, f32>,
) -> Result<(), CoreError> {
    let batch_i = i32_arg(batch, "batch")?;
    let rows_i = i32_arg(nrows, "nrows")?;
    let cols_i = i32_arg(ncols, "ncols")?;
    let (matmul_name, quant_name, quant_buf, quant_blocks) = match ty {
        TensorType::F32 => {
            let f = core.func("matmul_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (nrows as u32, batch.div_ceil(4) as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = core.stream.launch_builder(f);
            lb.arg(weight);
            lb.arg(xs);
            lb.arg(out);
            lb.arg(&batch_i);
            lb.arg(&rows_i);
            lb.arg(&cols_i);
            unsafe { lb.launch(cfg) }.map_err(|e| err(format!("launch matmul_f32: {e:?}")))?;
            return Ok(());
        }
        TensorType::F16 => {
            let f = core.func("matmul_f16")?;
            let cfg = LaunchConfig {
                grid_dim: (nrows as u32, batch.div_ceil(4) as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = core.stream.launch_builder(f);
            lb.arg(weight);
            lb.arg(xs);
            lb.arg(out);
            lb.arg(&batch_i);
            lb.arg(&rows_i);
            lb.arg(&cols_i);
            unsafe { lb.launch(cfg) }.map_err(|e| err(format!("launch matmul_f16: {e:?}")))?;
            return Ok(());
        }
        TensorType::Q4_K => ("matmul_q4_k", "quantize_q8_k", &st.q8_k, ncols / 256),
        TensorType::Q6_K => ("matmul_q6_k", "quantize_q8_k", &st.q8_k, ncols / 256),
        TensorType::Q5_0 => ("matmul_q5_0", "quantize_q8_0", &st.q8_0, ncols / 32),
        TensorType::Q8_0 => ("matmul_q8_0", "quantize_q8_0", &st.q8_0, ncols / 32),
        TensorType::TQ1_0 => ("matmul_tq1_0", "quantize_q8_0", &st.q8_0, ncols / 32),
        TensorType::TQ2_0 => ("matmul_tq2_0", "quantize_q8_0", &st.q8_0, ncols / 32),
        other => return Err(err(format!("unsupported CUDA GEMM type {}", other.name()))),
    };
    if quant_blocks == 0 || ncols % 32 != 0 {
        return Err(err("quantized GEMM requires ncols multiple of block size"));
    }
    let qf = core.func(quant_name)?;
    let qcfg = LaunchConfig {
        grid_dim: (batch as u32, quant_blocks as u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    {
        let mut lb = core.stream.launch_builder(qf);
        lb.arg(xs);
        lb.arg(quant_buf);
        lb.arg(&batch_i);
        lb.arg(&cols_i);
        unsafe { lb.launch(qcfg) }
            .map_err(|e| err(format!("launch {quant_name}: {e:?}")))?;
    }
    let f = core.func(matmul_name)?;
    let cfg = LaunchConfig {
        grid_dim: (nrows as u32, batch.div_ceil(4) as u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut lb = core.stream.launch_builder(f);
    lb.arg(weight);
    lb.arg(quant_buf);
    lb.arg(out);
    lb.arg(&batch_i);
    lb.arg(&rows_i);
    lb.arg(&cols_i);
    unsafe { lb.launch(cfg) }.map_err(|e| err(format!("launch {matmul_name}: {e:?}")))?;
    Ok(())
}

impl CudaDevice {
    /// Pre-flight dynamic driver check: `cudarc`'s `dynamic-loading` backend
    /// panics inside `culib()` if no driver library can be dlopen'd, so probe
    /// the same candidate names first and return a clean typed error instead.
    fn ensure_cuda_driver_loadable() -> Result<(), CoreError> {
        let mut candidates = cudarc::get_lib_name_candidates("cuda");
        candidates.extend(cudarc::get_lib_name_candidates("nvcuda"));
        for name in &candidates {
            if unsafe { libloading::Library::new(name) }.is_ok() {
                return Ok(());
            }
        }
        Err(err(format!(
            "NVIDIA driver library not found (tried {}); install an NVIDIA driver or use --gpu-layers off",
            candidates.join(", ")
        )))
    }

    pub fn new() -> Result<Self, CoreError> {
        Self::ensure_cuda_driver_loadable()?;
        let ctx = CudaContext::new(0).map_err(|e| {
            err(format!(
                "cannot initialize CUDA driver/device (is an NVIDIA driver present?): {e:?}"
            ))
        })?;
        let name = ctx.name().unwrap_or_else(|_| "CUDA device".to_string());
        let (_, total) = ctx
            .mem_get_info()
            .unwrap_or((0, ctx.total_mem().unwrap_or(0) as usize));
        let stream = ctx.default_stream();
        let module = ctx
            .load_module(Ptx::from_src(crate::kernels::PTX))
            .map_err(|e| err(format!("load embedded PTX: {e:?}")))?;
        let mut funcs = HashMap::new();
        for entry in crate::kernels::REQUIRED_ENTRIES {
            let f = module
                .load_function(entry)
                .map_err(|e| err(format!("load_function {entry}: {e:?}")))?;
            funcs.insert(entry.to_string(), f);
        }
        let core = Arc::new(CudaCore {
            ctx,
            stream,
            _module: module,
            funcs,
            name,
            total_mem: total as u64,
        });
        let empty = core
            .stream
            .alloc_zeros::<f32>(1)
            .map_err(|e| err(format!("alloc staging: {e:?}")))?;
        let empty_u32 = core
            .stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| err(format!("alloc quant scratch: {e:?}")))?;
        let state = CudaState {
            xs: empty.clone(),
            out: empty.clone(),
            aux0: empty.clone(),
            aux1: empty.clone(),
            aux2: empty.clone(),
            q8_0: empty_u32.clone(),
            q8_k: empty_u32.clone(),
            k_buf: empty.clone(),
            v_buf: empty,
            kv_layers: 0,
            kv_n_kv: 0,
            kv_max_seq: 0,
            kv_hd: 0,
        };
        Ok(Self {
            core,
            state: Mutex::new(state),
        })
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, CudaState>, CoreError> {
        self.state.lock().map_err(|_| err("device mutex poisoned"))
    }

    fn upload_f32(&self, data: &[f32]) -> Result<CudaF32, CoreError> {
        let len = data.len().max(1);
        let mut slice = self
            .core
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| err(format!("alloc f32 tensor: {e:?}")))?;
        if !data.is_empty() {
            let mut view = slice
                .try_slice_mut(0..data.len())
                .ok_or_else(|| err("tensor upload view"))?;
            self.core
                .stream
                .memcpy_htod(data, &mut view)
                .map_err(|e| err(format!("memcpy_htod: {e:?}")))?;
        }
        Ok(CudaF32 { data: UnsafeCell::new(slice), len })
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        if let Ok(st) = self.state.lock() {
            let _ = self.core.stream.synchronize();
            let _ = st.xs.len();
        }
    }
}

impl GpuDevice for CudaDevice {
    type Buffer = CudaBuf;

    fn device_name(&self) -> String {
        self.core.name.clone()
    }

    fn memory_info(&self) -> GpuMemoryInfo {
        let (free, total) = self
            .core
            .ctx
            .mem_get_info()
            .unwrap_or((self.core.total_mem as usize, self.core.total_mem as usize));
        GpuMemoryInfo {
            total_bytes: total as u64,
            free_bytes: free as u64,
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
            .max(1);
        st.k_buf = self
            .core
            .stream
            .alloc_zeros::<f32>(kv_elems)
            .map_err(|e| err(format!("alloc KV K: {e:?}")))?;
        st.v_buf = self
            .core
            .stream
            .alloc_zeros::<f32>(kv_elems)
            .map_err(|e| err(format!("alloc KV V: {e:?}")))?;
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
        let xs_elems = max_cols
            .saturating_mul(mb)
            .max(cfg.n_head * cfg.head_dim)
            .max(4);
        ensure(&mut st.xs, &self.core, xs_elems)?;
        ensure(&mut st.out, &self.core, xs_elems)?;
        ensure(&mut st.aux0, &self.core, xs_elems.max(max_seq))?;
        ensure(&mut st.aux1, &self.core, xs_elems.max(max_seq))?;
        ensure(&mut st.aux2, &self.core, xs_elems.max(max_seq))?;
        let q0_words = mb
            .saturating_mul(max_cols.div_ceil(32))
            .saturating_mul(34)
            .div_ceil(4);
        let qk_words = mb
            .saturating_mul(max_cols.div_ceil(256))
            .saturating_mul(292)
            .div_ceil(4);
        ensure_words(&mut st.q8_0, &self.core, q0_words)?;
        ensure_words(&mut st.q8_k, &self.core, qk_words)?;
        Ok(())
    }

    fn upload_weights(&self, data: &[u8]) -> Result<Self::Buffer, CoreError> {
        let mut words = Vec::with_capacity(data.len().div_ceil(4));
        let mut i = 0usize;
        while i < data.len() {
            let mut b = [0u8; 4];
            let n = (data.len() - i).min(4);
            b[..n].copy_from_slice(&data[i..i + n]);
            words.push(u32::from_le_bytes(b));
            i += 4;
        }
        if words.is_empty() {
            words.push(0);
        }
        let data = self
            .core
            .stream
            .clone_htod(&words)
            .map_err(|e| err(format!("upload weights: {e:?}")))?;
        Ok(CudaBuf { data })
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
        upload(&self.core, &mut st.xs, &xs[..batch * ncols])?;
        ensure(&mut st.out, &self.core, total)?;
        ensure_quant(&mut st, &self.core, ty, batch, ncols)?;
        {
            let xs_view = st
                .xs
                .try_slice(0..batch * ncols)
                .ok_or_else(|| err("xs view"))?;
            let out_view = st
                .out
                .try_slice(0..total)
                .ok_or_else(|| err("out view"))?;
            launch_quant_gemm(
                &self.core,
                &st,
                ty,
                &weight.data,
                &xs_view,
                batch,
                ncols,
                nrows,
                &out_view,
            )?;
        }
        download(&self.core, &st.out, &mut out[..total])
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) -> Result<(), CoreError> {
        if x.len() != w.len() || out.len() < x.len() {
            return Err(err("rmsnorm shape mismatch"));
        }
        let n = x.len();
        let f = self.core.func("rmsnorm_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, x)?;
        upload(&self.core, &mut st.aux0, w)?;
        ensure(&mut st.out, &self.core, n)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&st.out);
        lb.arg(&n_i);
        lb.arg(&eps);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.out, &mut out[..n])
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
        let f = self.core.func("rope_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, x)?;
        upload(&self.core, &mut st.aux0, &cos[..half])?;
        upload(&self.core, &mut st.aux1, &sin[..half])?;
        let nh = i32_arg(n_heads, "n_heads")?;
        let hd = i32_arg(head_dim, "head_dim")?;
        let rd = i32_arg(rope_dim, "rope_dim")?;
        let layout_i: i32 = match layout {
            RopeLayout::Adjacent => 0,
            RopeLayout::NeoX => 1,
        };
        let nt_i = 1i32;
        let total = n_heads * half;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&st.aux1);
        lb.arg(&nt_i);
        lb.arg(&nh);
        lb.arg(&hd);
        lb.arg(&rd);
        lb.arg(&layout_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.xs, x)
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), CoreError> {
        if gate.len() != up.len() {
            return Err(err("swiglu shape mismatch"));
        }
        let n = gate.len();
        let f = self.core.func("swiglu_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, gate)?;
        upload(&self.core, &mut st.aux0, up)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.xs, gate)
    }

    fn softmax(&self, x: &mut [f32]) -> Result<(), CoreError> {
        let n = x.len();
        if n == 0 {
            return Ok(());
        }
        let f = self.core.func("softmax_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, x)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.xs, x)
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("add_residual shape mismatch"));
        }
        let n = dst.len();
        let f = self.core.func("add_residual_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, dst)?;
        upload(&self.core, &mut st.aux0, src)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.xs, dst)
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("axpy shape mismatch"));
        }
        let n = dst.len();
        let f = self.core.func("axpy_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, dst)?;
        upload(&self.core, &mut st.aux0, src)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&alpha);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.xs, dst)
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
        if a.len() != b.len() {
            return Err(err("dot shape mismatch"));
        }
        let n = a.len();
        let f = self.core.func("dot_kernel")?;
        let mut st = self.lock()?;
        upload(&self.core, &mut st.xs, a)?;
        upload(&self.core, &mut st.aux0, b)?;
        ensure(&mut st.out, &self.core, 1)?;
        let n_i = i32_arg(n, "n")?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&st.out);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)?;
        let mut result = [0.0f32; 1];
        download(&self.core, &st.out, &mut result)?;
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
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("copy_kv layer not pinned on GPU"));
        }
        let kvd = cfg.kv_dim;
        let len = n_tokens * kvd;
        if k.len() < len || v.len() < len {
            return Err(err("copy_kv input too small"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv exceeds planned GPU KV capacity"));
        }
        let off = (layer * st.kv_max_seq + start_pos) * kvd;
        let kq: Vec<f32> = k[..len]
            .iter()
            .map(|&x| rustllm_kernels::quant::f16_to_f32(rustllm_kernels::quant::f32_to_f16(x)))
            .collect();
        let vq: Vec<f32> = v[..len]
            .iter()
            .map(|&x| rustllm_kernels::quant::f16_to_f32(rustllm_kernels::quant::f32_to_f16(x)))
            .collect();
        let mut kv = st
            .k_buf
            .try_slice_mut(off..off + len)
            .ok_or_else(|| err("K subview"))?;
        self.core
            .stream
            .memcpy_htod(&kq, &mut kv)
            .map_err(|e| err(format!("K memcpy: {e:?}")))?;
        let mut vv = st
            .v_buf
            .try_slice_mut(off..off + len)
            .ok_or_else(|| err("V subview"))?;
        self.core
            .stream
            .memcpy_htod(&vq, &mut vv)
            .map_err(|e| err(format!("V memcpy: {e:?}")))?;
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
            return Err(err("head_dim > 256 unsupported by FlashAttention kernel"));
        }
        let n_head = cfg.n_head;
        let n_kv = cfg.n_head_kv;
        let qd = cfg.q_dim;
        let need = n_tokens * qd;
        if q.len() < need || out.len() < need {
            return Err(err("attention buffers too small"));
        }
        let f = self.core.func("flash_attn_kernel")?;
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("attention layer not pinned on GPU"));
        }
        let total_len = start_pos + n_tokens;
        if total_len > st.kv_max_seq {
            return Err(err("attention exceeds planned GPU KV capacity"));
        }
        upload(&self.core, &mut st.xs, &q[..need])?;
        ensure(&mut st.out, &self.core, need)?;
        let nh = i32_arg(n_head, "n_head")?;
        let nkv = i32_arg(n_kv, "n_kv")?;
        let hdi = i32_arg(hd, "hd")?;
        let sp = i32_arg(start_pos, "start_pos")?;
        let nt = i32_arg(n_tokens, "n_tokens")?;
        let qdi = i32_arg(qd, "qd")?;
        let layer_off = i32_arg(layer * st.kv_max_seq * cfg.kv_dim, "layer offset")?;
        let max_seq_i = i32_arg(st.kv_max_seq, "max_seq")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cfg_launch = LaunchConfig {
            grid_dim: ((n_tokens * n_head) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.k_buf);
        lb.arg(&st.v_buf);
        lb.arg(&st.out);
        lb.arg(&nh);
        lb.arg(&nkv);
        lb.arg(&hdi);
        lb.arg(&sp);
        lb.arg(&nt);
        lb.arg(&qdi);
        lb.arg(&layer_off);
        lb.arg(&max_seq_i);
        lb.arg(&scale);
        unsafe { lb.launch(cfg_launch) }.map(|_| ()).map_err(derr)?;
        download(&self.core, &st.out, &mut out[..need])
    }

    fn reset_kv(&self) {}
    fn truncate_kv(&self, _new_len: usize) {}
}

impl GpuResident for CudaDevice {
    type F32Tensor = CudaF32;

    fn f32_alloc(&self, len: usize) -> Result<Self::F32Tensor, CoreError> {
        let len = len.max(1);
        let data = self
            .core
            .stream
            .alloc_zeros::<f32>(len)
            .map_err(|e| err(format!("alloc f32 tensor: {e:?}")))?;
        Ok(CudaF32 { data: UnsafeCell::new(data), len })
    }

    fn f32_upload(&self, data: &[f32]) -> Result<Self::F32Tensor, CoreError> {
        self.upload_f32(data)
    }

    fn f32_write(
        &self,
        dst: &Self::F32Tensor,
        offset: usize,
        data: &[f32],
    ) -> Result<(), CoreError> {
        if offset + data.len() > dst.len {
            return Err(err("f32_write out of bounds"));
        }
        if data.is_empty() {
            return Ok(());
        }
        let mut view = dst.view_mut(offset, offset + data.len())?;
        self.core
            .stream
            .memcpy_htod(data, &mut view)
            .map_err(|e| err(format!("memcpy_htod: {e:?}")))
    }

    fn f32_read(
        &self,
        src: &Self::F32Tensor,
        offset: usize,
        out: &mut [f32],
    ) -> Result<(), CoreError> {
        if offset + out.len() > src.len {
            return Err(err("f32_read out of bounds"));
        }
        if out.is_empty() {
            return Ok(());
        }
        self.core.stream.synchronize().map_err(derr)?;
        let view = src.view(offset, offset + out.len())?;
        self.core
            .stream
            .memcpy_dtoh(&view, out)
            .map_err(|e| err(format!("memcpy_dtoh: {e:?}")))?;
        self.core.stream.synchronize().map_err(derr)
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
        let need = rows * cols;
        if x_off + need > x.len || out_off + need > out.len || cols > w.len {
            return Err(err("rmsnorm_rows_dev bounds"));
        }
        let f = self.core.func("rmsnorm_rows_kernel")?;
        let xv = x.view(x_off, x_off + need)?;
        let wv = w.view(0, cols)?;
        let ov = out.view(out_off, out_off + need)?;
        let rows_i = i32_arg(rows, "rows")?;
        let cols_i = i32_arg(cols, "cols")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&xv);
        lb.arg(&wv);
        lb.arg(&ov);
        lb.arg(&rows_i);
        lb.arg(&cols_i);
        lb.arg(&eps);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)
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
        let xneed = batch
            .checked_mul(ncols)
            .ok_or_else(|| err("gemm overflow"))?;
        let oneed = batch
            .checked_mul(nrows)
            .ok_or_else(|| err("gemm overflow"))?;
        if xs_off + xneed > xs.len || out_off + oneed > out.len {
            return Err(err("gemm_dev bounds"));
        }
        let mut st = self.lock()?;
        ensure_quant(&mut st, &self.core, ty, batch, ncols)?;
        let xv = xs.view(xs_off, xs_off + xneed)?;
        let ov = out.view(out_off, out_off + oneed)?;
        launch_quant_gemm(
            &self.core,
            &st,
            ty,
            &weight.data,
            &xv,
            batch,
            ncols,
            nrows,
            &ov,
        )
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
        let rhalf = n_tokens * half;
        if need > x.len || rhalf > cos.len || rhalf > sin.len {
            return Err(err("rope_dev bounds"));
        }
        let f = self.core.func("rope_kernel")?;
        let xv = x.view(0, need)?;
        let cv = cos.view(0, rhalf)?;
        let sv = sin.view(0, rhalf)?;
        let nt = i32_arg(n_tokens, "n_tokens")?;
        let nh = i32_arg(n_heads, "n_heads")?;
        let hd = i32_arg(head_dim, "head_dim")?;
        let rd = i32_arg(rope_dim, "rope_dim")?;
        let layout_i: i32 = match layout {
            RopeLayout::Adjacent => 0,
            RopeLayout::NeoX => 1,
        };
        let total = n_tokens * n_heads * half;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&xv);
        lb.arg(&cv);
        lb.arg(&sv);
        lb.arg(&nt);
        lb.arg(&nh);
        lb.arg(&hd);
        lb.arg(&rd);
        lb.arg(&layout_i);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)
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
        if need > k.len || need > v.len {
            return Err(err("copy_kv_dev bounds"));
        }
        let st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("copy_kv_dev layer not pinned on GPU"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv_dev exceeds planned GPU KV capacity"));
        }
        let f = self.core.func("copy_kv_kernel")?;
        let kv = k.view(0, need)?;
        let vv = v.view(0, need)?;
        let nt = i32_arg(n_tokens, "n_tokens")?;
        let sp = i32_arg(start_pos, "start_pos")?;
        let nkv = i32_arg(cfg.n_head_kv, "n_kv")?;
        let hdi = i32_arg(cfg.head_dim, "hd")?;
        let maxs = i32_arg(st.kv_max_seq, "max_seq")?;
        let loff = i32_arg(layer * st.kv_max_seq * kvd, "layer_off")?;
        let cfg_launch = LaunchConfig {
            grid_dim: (need.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&kv);
        lb.arg(&vv);
        lb.arg(&st.k_buf);
        lb.arg(&st.v_buf);
        lb.arg(&nt);
        lb.arg(&sp);
        lb.arg(&nkv);
        lb.arg(&hdi);
        lb.arg(&maxs);
        lb.arg(&loff);
        unsafe { lb.launch(cfg_launch) }.map(|_| ()).map_err(derr)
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
            return Err(err("head_dim > 256 unsupported by FlashAttention kernel"));
        }
        let need = n_tokens * cfg.q_dim;
        if need > q.len || need > out.len {
            return Err(err("attention_dev bounds"));
        }
        let st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("attention_dev layer not pinned on GPU"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("attention_dev exceeds planned GPU KV capacity"));
        }
        let f = self.core.func("flash_attn_kernel")?;
        let qv = q.view(0, need)?;
        let ov = out.view(0, need)?;
        let nh = i32_arg(cfg.n_head, "n_head")?;
        let nkv = i32_arg(cfg.n_head_kv, "n_kv")?;
        let hdi = i32_arg(hd, "hd")?;
        let sp = i32_arg(start_pos, "start_pos")?;
        let nt = i32_arg(n_tokens, "n_tokens")?;
        let qdi = i32_arg(cfg.q_dim, "qd")?;
        let layer_off = i32_arg(layer * st.kv_max_seq * cfg.kv_dim, "layer_off")?;
        let max_seq_i = i32_arg(st.kv_max_seq, "max_seq")?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cfg_launch = LaunchConfig {
            grid_dim: ((n_tokens * cfg.n_head) as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&qv);
        lb.arg(&st.k_buf);
        lb.arg(&st.v_buf);
        lb.arg(&ov);
        lb.arg(&nh);
        lb.arg(&nkv);
        lb.arg(&hdi);
        lb.arg(&sp);
        lb.arg(&nt);
        lb.arg(&qdi);
        lb.arg(&layer_off);
        lb.arg(&max_seq_i);
        lb.arg(&scale);
        unsafe { lb.launch(cfg_launch) }.map(|_| ()).map_err(derr)
    }

    fn swiglu_dev(
        &self,
        gate: &Self::F32Tensor,
        up: &Self::F32Tensor,
        n: usize,
    ) -> Result<(), CoreError> {
        if n > gate.len || n > up.len {
            return Err(err("swiglu_dev bounds"));
        }
        let f = self.core.func("swiglu_kernel")?;
        let gv = gate.view(0, n)?;
        let uv = up.view(0, n)?;
        let ni = i32_arg(n, "n")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&gv);
        lb.arg(&uv);
        lb.arg(&ni);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)
    }

    fn add_residual_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError> {
        if dst_off + n > dst.len || src_off + n > src.len {
            return Err(err("add_residual_dev bounds"));
        }
        let f = self.core.func("add_residual_kernel")?;
        let dv = dst.view(dst_off, dst_off + n)?;
        let sv = src.view(src_off, src_off + n)?;
        let ni = i32_arg(n, "n")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&dv);
        lb.arg(&sv);
        lb.arg(&ni);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)
    }

    fn bias_add_dev(
        &self,
        out: &Self::F32Tensor,
        out_off: usize,
        bias: &Self::F32Tensor,
        batch: usize,
        nrows: usize,
    ) -> Result<(), CoreError> {
        let need = batch * nrows;
        if out_off + need > out.len || nrows > bias.len {
            return Err(err("bias_add_dev bounds"));
        }
        let f = self.core.func("bias_add_kernel")?;
        let ov = out.view(out_off, out_off + need)?;
        let bv = bias.view(0, nrows)?;
        let bi = i32_arg(batch, "batch")?;
        let ri = i32_arg(nrows, "nrows")?;
        let cfg = LaunchConfig {
            grid_dim: (nrows.div_ceil(128) as u32, batch as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&ov);
        lb.arg(&bv);
        lb.arg(&bi);
        lb.arg(&ri);
        unsafe { lb.launch(cfg) }.map(|_| ()).map_err(derr)
    }

    fn copy_f32_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError> {
        if dst_off + n > dst.len || src_off + n > src.len {
            return Err(err("copy_f32_dev bounds"));
        }
        if n == 0 {
            return Ok(());
        }
        let sv = src.view(src_off, src_off + n)?;
        let mut dv = dst.view_mut(dst_off, dst_off + n)?;
        self.core
            .stream
            .memcpy_dtod(&sv, &mut dv)
            .map_err(|e| err(format!("memcpy_dtod: {e:?}")))
    }

    fn sync_dev(&self) -> Result<(), CoreError> {
        self.core.stream.synchronize().map_err(derr)
    }
}

/// Probe the default CUDA device (dynamic driver load) or return a typed error
/// for graceful CPU fallback.
pub fn probe_device_memory() -> Result<GpuMemoryInfo, CoreError> {
    CudaDevice::new().map(|d| d.memory_info())
}

pub fn query_device_memory() -> Option<GpuMemoryInfo> {
    probe_device_memory().ok()
}

pub fn new_backend(layer_limit: Option<usize>, threads: usize) -> Result<CudaBackend, CoreError> {
    let device = CudaDevice::new()?;
    let cpu = rustllm_core::CpuBackend::new(KernelBackend::Auto, threads.max(1))?;
    GpuBackend::new(device, cpu, layer_limit)
}
