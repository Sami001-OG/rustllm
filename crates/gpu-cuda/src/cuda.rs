//! CUDA device implementation using cudarc's dynamic driver API and the
//! embedded PTX kernel module.

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use rustllm_core::budget::GpuMemoryInfo;
use rustllm_core::{CoreError, GpuBackend, GpuDevice, ModelConfig};
use rustllm_kernels::quant::{f16_to_f32, f32_to_f16, TensorType};
use rustllm_kernels::{KernelBackend, RopeLayout};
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

struct CudaState {
    xs: CudaSlice<f32>,
    out: CudaSlice<f32>,
    aux0: CudaSlice<f32>,
    aux1: CudaSlice<f32>,
    aux2: CudaSlice<f32>,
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
        let name = ctx
            .name()
            .unwrap_or_else(|_| "CUDA device".to_string());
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
        let state = CudaState {
            xs: empty.clone(),
            out: empty.clone(),
            aux0: empty.clone(),
            aux1: empty.clone(),
            aux2: empty.clone(),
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

    fn launch_matmul(
        &self,
        func_name: &str,
        weight: &CudaBuf,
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
        let f = self.core.func(func_name)?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, xs)?;
        ensure(&mut st.out, &self.core, total)?;
        let batch_i = i32::try_from(batch).map_err(|_| err("batch overflow"))?;
        let nrows_i = i32::try_from(nrows).map_err(|_| err("nrows overflow"))?;
        let ncols_i = i32::try_from(ncols).map_err(|_| err("ncols overflow"))?;
        let cfg = if func_name == "matmul_q8_0_dp4a" {
            LaunchConfig {
                grid_dim: (nrows as u32, batch as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (nrows as u32, batch.div_ceil(4) as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&weight.data);
        lb.arg(&st.xs);
        lb.arg(&mut st.out);
        lb.arg(&batch_i);
        lb.arg(&nrows_i);
        lb.arg(&ncols_i);
        unsafe { lb.launch(cfg) }.map_err(|e| err(format!("launch {func_name}: {e:?}")))?;
        download(&self.core, &st.out, &mut out[..total])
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
        let xs_bytes = max_cols.saturating_mul(mb).max(cfg.n_head * cfg.head_dim).max(4);
        let aux_bytes = xs_bytes.max(max_seq);
        ensure(&mut st.xs, &self.core, xs_bytes)?;
        ensure(&mut st.out, &self.core, xs_bytes)?;
        ensure(&mut st.aux0, &self.core, aux_bytes)?;
        ensure(&mut st.aux1, &self.core, aux_bytes)?;
        ensure(&mut st.aux2, &self.core, aux_bytes)?;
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
        let name = match ty {
            TensorType::F32 => "matmul_f32",
            TensorType::Q4_K => "matmul_q4_k",
            TensorType::Q6_K => "matmul_q6_k",
            TensorType::Q8_0 => "matmul_q8_0_dp4a",
            TensorType::TQ1_0 => "matmul_tq1_0",
            TensorType::TQ2_0 => "matmul_tq2_0",
            _ => return Err(err(format!("unsupported CUDA GEMM type {}", ty.name()))),
        };
        self.launch_matmul(name, weight, xs, batch, ncols, nrows, out)
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) -> Result<(), CoreError> {
        if x.len() != w.len() || out.len() < x.len() {
            return Err(err("rmsnorm shape mismatch"));
        }
        let n = x.len();
        let f = self.core.func("rmsnorm_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, x)?;
        upload(&self.core, &mut st.aux0, w)?;
        ensure(&mut st.out, &self.core, n)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&mut st.out);
        lb.arg(&n_i);
        lb.arg(&eps);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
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
        let st = &mut *st;
        upload(&self.core, &mut st.xs, x)?;
        upload(&self.core, &mut st.aux0, &cos[..half])?;
        upload(&self.core, &mut st.aux1, &sin[..half])?;
        let nh = i32::try_from(n_heads).map_err(|_| err("n_heads overflow"))?;
        let hd = i32::try_from(head_dim).map_err(|_| err("head_dim overflow"))?;
        let rd = i32::try_from(rope_dim).map_err(|_| err("rope_dim overflow"))?;
        let layout_i: i32 = match layout {
            RopeLayout::Adjacent => 0,
            RopeLayout::NeoX => 1,
        };
        let total = n_heads * half;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&mut st.xs);
        lb.arg(&st.aux0);
        lb.arg(&st.aux1);
        lb.arg(&nh);
        lb.arg(&hd);
        lb.arg(&rd);
        lb.arg(&layout_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
        download(&self.core, &st.xs, x)
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), CoreError> {
        if gate.len() != up.len() {
            return Err(err("swiglu shape mismatch"));
        }
        let n = gate.len();
        let f = self.core.func("swiglu_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, gate)?;
        upload(&self.core, &mut st.aux0, up)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&mut st.xs);
        lb.arg(&st.aux0);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
        download(&self.core, &st.xs, gate)
    }

    fn softmax(&self, x: &mut [f32]) -> Result<(), CoreError> {
        let n = x.len();
        if n == 0 {
            return Ok(());
        }
        let f = self.core.func("softmax_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, x)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&mut st.xs);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
        download(&self.core, &st.xs, x)
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("add_residual shape mismatch"));
        }
        let n = dst.len();
        let f = self.core.func("add_residual_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, dst)?;
        upload(&self.core, &mut st.aux0, src)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&mut st.xs);
        lb.arg(&st.aux0);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
        download(&self.core, &st.xs, dst)
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("axpy shape mismatch"));
        }
        let n = dst.len();
        let f = self.core.func("axpy_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, dst)?;
        upload(&self.core, &mut st.aux0, src)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&mut st.xs);
        lb.arg(&st.aux0);
        lb.arg(&alpha);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
        download(&self.core, &st.xs, dst)
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
        if a.len() != b.len() {
            return Err(err("dot shape mismatch"));
        }
        let n = a.len();
        let f = self.core.func("dot_kernel")?;
        let mut st = self.lock()?;
        let st = &mut *st;
        upload(&self.core, &mut st.xs, a)?;
        upload(&self.core, &mut st.aux0, b)?;
        ensure(&mut st.out, &self.core, 1)?;
        let n_i = i32::try_from(n).map_err(|_| err("n overflow"))?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut lb = self.core.stream.launch_builder(f);
        lb.arg(&st.xs);
        lb.arg(&st.aux0);
        lb.arg(&mut st.out);
        lb.arg(&n_i);
        unsafe { lb.launch(cfg) }.map_err(derr)?;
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
        let kq: Vec<f32> = k[..len].iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect();
        let vq: Vec<f32> = v[..len].iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect();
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
        let st = &mut *st;
        upload(&self.core, &mut st.xs, &q[..need])?;
        ensure(&mut st.out, &self.core, need)?;
        let nh = i32::try_from(n_head).map_err(|_| err("n_head overflow"))?;
        let nkv = i32::try_from(n_kv).map_err(|_| err("n_kv overflow"))?;
        let hdi = i32::try_from(hd).map_err(|_| err("hd overflow"))?;
        let sp = i32::try_from(start_pos).map_err(|_| err("start_pos overflow"))?;
        let nt = i32::try_from(n_tokens).map_err(|_| err("n_tokens overflow"))?;
        let qdi = i32::try_from(qd).map_err(|_| err("qd overflow"))?;
        let layer_off = i32::try_from(layer * st.kv_max_seq * cfg.kv_dim)
            .map_err(|_| err("layer offset overflow"))?;
        let max_seq_i = i32::try_from(st.kv_max_seq).map_err(|_| err("max_seq overflow"))?;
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
        lb.arg(&mut st.out);
        lb.arg(&nh);
        lb.arg(&nkv);
        lb.arg(&hdi);
        lb.arg(&sp);
        lb.arg(&nt);
        lb.arg(&qdi);
        lb.arg(&layer_off);
        lb.arg(&max_seq_i);
        lb.arg(&scale);
        unsafe { lb.launch(cfg_launch) }.map_err(derr)?;
        download(&self.core, &st.out, &mut out[..need])
    }

    fn reset_kv(&self) {}
    fn truncate_kv(&self, _new_len: usize) {}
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
