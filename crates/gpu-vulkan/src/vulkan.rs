//! Vulkan 1.2+ compute device implementing `core::GpuDevice` with `ash`
//! dynamically loading the Vulkan loader and `naga` compiling WGSL -> SPIR-V.

use ash::{vk, Device, Entry, Instance};
use rustllm_core::budget::GpuMemoryInfo;
use rustllm_core::{CoreError, GpuBackend, GpuDevice, GpuResident, ModelConfig};
use rustllm_kernels::quant::{f16_to_f32, f32_to_f16, TensorType};
use rustllm_kernels::{KernelBackend, RopeLayout};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

use crate::shaders;

pub type VulkanBackend = GpuBackend<VulkanDevice>;

const ENTRY_MATMUL_F32: &str = "matmul_f32";
const ENTRY_MATMUL_F16: &str = "matmul_f16";
const ENTRY_MATMUL_Q4_K: &str = "matmul_q4_k";
const ENTRY_MATMUL_Q6_K: &str = "matmul_q6_k";
const ENTRY_MATMUL_Q8_0: &str = "matmul_q8_0";
const ENTRY_MATMUL_TQ1_0: &str = "matmul_tq1_0";
const ENTRY_MATMUL_TQ2_0: &str = "matmul_tq2_0";

/// Host descriptor-set layout has 8 storage-buffer bindings (0..=7).
pub(crate) const DESCRIPTOR_BINDINGS: usize = 8;

pub(crate) const MATMUL_ENTRY_POINTS: [&str; 7] = [
    ENTRY_MATMUL_F32,
    ENTRY_MATMUL_F16,
    ENTRY_MATMUL_Q4_K,
    ENTRY_MATMUL_Q6_K,
    ENTRY_MATMUL_Q8_0,
    ENTRY_MATMUL_TQ1_0,
    ENTRY_MATMUL_TQ2_0,
];

pub(crate) const OPS_ENTRY_POINTS: [&str; 9] = [
    "rmsnorm",
    "rmsnorm_rows",
    "rope",
    "swiglu",
    "softmax",
    "add_residual",
    "axpy",
    "dot",
    "bias_add",
];

pub(crate) const ATTENTION_ENTRY_POINTS: [&str; 1] = ["flash_attn"];

pub(crate) const QUANT_ENTRY_POINTS: [&str; 6] = [
    "matmul_q4_k_q8",
    "matmul_q6_k_q8",
    "matmul_q5_0_q8",
    "matmul_q8_0_q8",
    "matmul_tq1_0_q8",
    "matmul_tq2_0_q8",
];

pub(crate) const QUANTIZE_ENTRY_POINTS: [&str; 2] = ["quantize_q8_0", "quantize_q8_k"];

pub(crate) const KV_ENTRY_POINTS: [&str; 1] = ["copy_kv"];

const WORKGROUP: u32 = 64;

#[inline]
fn err(msg: impl Into<String>) -> CoreError {
    CoreError::Kernel(format!("vulkan: {}", msg.into()))
}

/// Compile one WGSL entry point to SPIR-V words with pure-Rust `naga`.
pub fn compile_wgsl(source: &str, entry: &str) -> Result<Vec<u32>, CoreError> {
    let mut out = compile_wgsl_entries(source, &[entry])?;
    Ok(out.remove(0).1)
}

fn compile_wgsl_entries(
    source: &str,
    entries: &[&str],
) -> Result<Vec<(String, Vec<u32>)>, CoreError> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| err(format!("WGSL parse failed: {e}")))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|e| err(format!("WGSL validation failed: {e}")))?;
    let options = naga::back::spv::Options::default();
    let mut result = Vec::with_capacity(entries.len());
    for entry in entries {
        let pipeline_options = naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: (*entry).to_string(),
        };
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &options,
            Some(&pipeline_options),
        )
        .map_err(|e| err(format!("SPIR-V emit failed for {entry}: {e}")))?;
        if words.first().copied() != Some(0x0723_0203) {
            return Err(err(format!("invalid SPIR-V magic for {entry}")));
        }
        result.push(((*entry).to_string(), words));
    }
    Ok(result)
}

fn load_entry() -> Result<Entry, CoreError> {
    unsafe {
        if let Ok(e) = Entry::load() {
            return Ok(e);
        }
        let mut candidates = Vec::new();
        if let Ok(prefix) = std::env::var("PREFIX") {
            candidates.push(format!("{prefix}/lib/libvulkan.so.1"));
            candidates.push(format!("{prefix}/lib/libvulkan.so"));
        }
        if let Ok(path) = std::env::var("RUSTLLM_VULKAN_LIB") {
            candidates.push(path);
        }
        candidates.push("/data/data/com.termux/files/usr/lib/libvulkan.so.1".into());
        for path in candidates {
            if std::path::Path::new(&path).exists() {
                if let Ok(e) = Entry::load_from(&path) {
                    return Ok(e);
                }
            }
        }
        Err(err("failed to load libvulkan (install a Vulkan loader / driver)"))
    }
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    want: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && (props.memory_types[i as usize].property_flags & want) == want
    })
}

struct VkCore {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    desc_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    device_name: String,
    vram_total: u64,
}

unsafe impl Send for VkCore {}
unsafe impl Sync for VkCore {}

impl Drop for VkCore {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct VkBuf {
    core: Arc<VkCore>,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: usize,
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

impl VkBuf {
    fn new(core: Arc<VkCore>, bytes: usize) -> Result<Self, CoreError> {
        let size = bytes.max(16).div_ceil(4) * 4;
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let handle = unsafe { core.device.create_buffer(&info, None) }
            .map_err(|e| err(format!("create_buffer: {e:?}")))?;
        let req = unsafe { core.device.get_buffer_memory_requirements(handle) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(type_index) = find_memory_type(&core.mem_props, req.memory_type_bits, want) else {
            unsafe { core.device.destroy_buffer(handle, None) };
            return Err(err("no host-visible coherent Vulkan memory type"));
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        let memory = match unsafe { core.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { core.device.destroy_buffer(handle, None) };
                return Err(err(format!("allocate_memory: {e:?}")));
            }
        };
        if let Err(e) = unsafe { core.device.bind_buffer_memory(handle, memory, 0) } {
            unsafe {
                core.device.free_memory(memory, None);
                core.device.destroy_buffer(handle, None);
            }
            return Err(err(format!("bind_buffer_memory: {e:?}")));
        }
        let ptr = unsafe {
            core.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| err(format!("map_memory: {e:?}")))? as *mut u8;
        Ok(Self {
            core,
            handle,
            memory,
            ptr,
            size,
        })
    }

    #[inline]
    fn write_bytes(&self, data: &[u8]) {
        assert!(data.len() <= self.size, "VkBuf write overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, data.len());
        }
    }

    #[inline]
    fn write_u32(&self, data: &[u32]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.write_bytes(bytes);
    }

    #[inline]
    fn write_f32(&self, data: &[f32]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.write_bytes(bytes);
    }

    #[inline]
    fn read_f32(&self, out: &mut [f32]) {
        assert!(out.len() * 4 <= self.size, "VkBuf read_f32 overflow");
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr as *const f32, out.as_mut_ptr(), out.len());
        }
    }
}

impl Drop for VkBuf {
    fn drop(&mut self) {
        unsafe {
            self.core.device.unmap_memory(self.memory);
            self.core.device.destroy_buffer(self.handle, None);
            self.core.device.free_memory(self.memory, None);
        }
    }
}

struct VkState {
    core: Arc<VkCore>,
    pipelines: HashMap<String, vk::Pipeline>,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    dummy: VkBuf,
    xs: VkBuf,
    out: VkBuf,
    aux0: VkBuf,
    aux1: VkBuf,
    aux2: VkBuf,
    params: VkBuf,
    q8_0: VkBuf,
    q8_k: VkBuf,
    k_buf: VkBuf,
    v_buf: VkBuf,
    kv_layers: usize,
    kv_n_kv: usize,
    kv_max_seq: usize,
    kv_hd: usize,
}

fn ensure<'a>(slot: &'a mut VkBuf, core: &Arc<VkCore>, bytes: usize) -> Result<&'a VkBuf, CoreError> {
    if slot.size < bytes.max(16) {
        *slot = VkBuf::new(core.clone(), bytes.max(16))?;
    }
    Ok(slot)
}

impl VkState {
    fn new(core: Arc<VkCore>) -> Result<Self, CoreError> {
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(8)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { core.device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| err(format!("create_descriptor_pool: {e:?}")))?;
        let layouts = [core.desc_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let sets = unsafe { core.device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| err(format!("allocate_descriptor_sets: {e:?}")))?;
        let desc_set = sets[0];
        let cmd_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(core.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { core.device.create_command_pool(&cmd_pool_info, None) }
            .map_err(|e| err(format!("create_command_pool: {e:?}")))?;
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmds = unsafe { core.device.allocate_command_buffers(&cmd_alloc) }
            .map_err(|e| err(format!("allocate_command_buffers: {e:?}")))?;
        let cmd = cmds[0];
        let dummy = VkBuf::new(core.clone(), 64)?;
        let xs = VkBuf::new(core.clone(), 64)?;
        let out = VkBuf::new(core.clone(), 64)?;
        let aux0 = VkBuf::new(core.clone(), 64)?;
        let aux1 = VkBuf::new(core.clone(), 64)?;
        let aux2 = VkBuf::new(core.clone(), 64)?;
        let params = VkBuf::new(core.clone(), 64)?;
        let q8_0 = VkBuf::new(core.clone(), 64)?;
        let q8_k = VkBuf::new(core.clone(), 64)?;
        let k_buf = VkBuf::new(core.clone(), 16)?;
        let v_buf = VkBuf::new(core.clone(), 16)?;
        Ok(Self {
            core,
            pipelines: HashMap::new(),
            desc_pool,
            desc_set,
            cmd_pool,
            cmd,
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

    fn add_pipeline(&mut self, name: &str, words: &[u32]) -> Result<(), CoreError> {
        let module_info = vk::ShaderModuleCreateInfo::default().code(words);
        let module = unsafe { self.core.device.create_shader_module(&module_info, None) }
            .map_err(|e| err(format!("create_shader_module {name}: {e:?}")))?;
        let cname = std::ffi::CString::new(name).map_err(|_| err("pipeline name nul"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(cname.as_c_str());
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.core.pipeline_layout);
        let res = unsafe {
            self.core
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        };
        unsafe { self.core.device.destroy_shader_module(module, None) };
        let pipelines = res.map_err(|(_, e)| err(format!("create_compute_pipelines {name}: {e:?}")))?;
        self.pipelines.insert(name.to_string(), pipelines[0]);
        Ok(())
    }

    fn dispatch(
        &mut self,
        entry: &str,
        buffers: [vk::Buffer; 8],
        params: &[u32],
        groups: u32,
    ) -> Result<(), CoreError> {
        if groups == 0 {
            return Ok(());
        }
        let pipeline = *self
            .pipelines
            .get(entry)
            .ok_or_else(|| err(format!("missing Vulkan pipeline {entry}")))?;
        let pbytes = params.len() * 4;
        {
            let pbuf = ensure(&mut self.params, &self.core, pbytes)?;
            pbuf.write_u32(params);
        }
        let dummy = self.dummy.handle;
        let mut handles = [dummy; 8];
        for i in 0..8 {
            if buffers[i] != vk::Buffer::null() {
                handles[i] = buffers[i];
            }
        }
        let infos: [vk::DescriptorBufferInfo; 8] = std::array::from_fn(|i| {
            vk::DescriptorBufferInfo::default()
                .buffer(handles[i])
                .offset(0)
                .range(vk::WHOLE_SIZE)
        });
        let writes: Vec<vk::WriteDescriptorSet> = (0..8)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .buffer_info(std::slice::from_ref(&infos[i]))
            })
            .collect();
        unsafe {
            self.core
                .device
                .update_descriptor_sets(&writes, &[]);
            self.core
                .device
                .reset_command_pool(self.cmd_pool, vk::CommandPoolResetFlags::empty())
                .map_err(|e| err(format!("reset_command_pool: {e:?}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.core
                .device
                .begin_command_buffer(self.cmd, &begin)
                .map_err(|e| err(format!("begin_command_buffer: {e:?}")))?;
            self.core.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline,
            );
            self.core.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.core.pipeline_layout,
                0,
                &[self.desc_set],
                &[],
            );
            self.core.device.cmd_dispatch(self.cmd, groups, 1, 1);
            self.core
                .device
                .end_command_buffer(self.cmd)
                .map_err(|e| err(format!("end_command_buffer: {e:?}")))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            self.core
                .device
                .queue_submit(self.core.queue, &[submit], vk::Fence::null())
                .map_err(|e| err(format!("queue_submit: {e:?}")))?;
            self.core
                .device
                .queue_wait_idle(self.core.queue)
                .map_err(|e| err(format!("queue_wait_idle: {e:?}")))?;
        }
        Ok(())
    }
}

impl Drop for VkState {
    fn drop(&mut self) {
        unsafe {
            let _ = self.core.device.queue_wait_idle(self.core.queue);
            for (_, p) in self.pipelines.drain() {
                self.core.device.destroy_pipeline(p, None);
            }
            self.core.device.destroy_descriptor_pool(self.desc_pool, None);
            self.core.device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}

pub struct VulkanDevice {
    core: Arc<VkCore>,
    state: Mutex<VkState>,
}

unsafe impl Send for VulkanDevice {}
unsafe impl Sync for VulkanDevice {}

impl VulkanDevice {
    pub fn new() -> Result<Self, CoreError> {
        let entry = load_entry()?;
        let app_name = c"rustllm";
        let engine_name = c"rustllm";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .engine_name(engine_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| err(format!("vkCreateInstance: {e:?}")))?;
        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| err(format!("enumerate_physical_devices: {e:?}")))?;
        let mut chosen: Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
        'outer: for pd in physicals {
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::make_api_version(0, 1, 2, 0) {
                continue;
            }
            for (i, fam) in families.iter().enumerate() {
                if fam.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    chosen = Some((pd, i as u32, props));
                    break 'outer;
                }
            }
        }
        let Some((physical, queue_family, props)) = chosen else {
            unsafe { instance.destroy_instance(None) };
            return Err(err("no Vulkan 1.2 compute device found"));
        };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        let device = match unsafe { instance.create_device(physical, &device_info, None) } {
            Ok(d) => d,
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                return Err(err(format!("vkCreateDevice: {e:?}")));
            }
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..DESCRIPTOR_BINDINGS)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let desc_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| {
                unsafe { device.destroy_device(None) };
                err(format!("create_descriptor_set_layout: {e:?}"))
            })?;
        let set_layouts = [desc_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| err(format!("create_pipeline_layout: {e:?}")))?;
        let mut vram_total = 0u64;
        for i in 0..mem_props.memory_heap_count {
            vram_total = vram_total.saturating_add(mem_props.memory_heaps[i as usize].size);
        }
        let core = Arc::new(VkCore {
            _entry: entry,
            instance,
            device,
            queue,
            queue_family,
            mem_props,
            desc_layout,
            pipeline_layout,
            device_name,
            vram_total,
        });
        let mut state = VkState::new(core.clone())?;
        for (name, words) in compile_wgsl_entries(shaders::MATMUL, &MATMUL_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        for (name, words) in compile_wgsl_entries(shaders::OPS, &OPS_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        for (name, words) in compile_wgsl_entries(shaders::ATTENTION, &ATTENTION_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        for (name, words) in compile_wgsl_entries(shaders::QUANT, &QUANT_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        for (name, words) in compile_wgsl_entries(shaders::QUANTIZE, &QUANTIZE_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        for (name, words) in compile_wgsl_entries(shaders::KV, &KV_ENTRY_POINTS)? {
            state.add_pipeline(&name, &words)?;
        }
        Ok(Self {
            core,
            state: Mutex::new(state),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm_handles(
        &self,
        st: &mut VkState,
        ty: TensorType,
        weight: vk::Buffer,
        xs: vk::Buffer,
        batch: usize,
        ncols: usize,
        nrows: usize,
        out: vk::Buffer,
    ) -> Result<(), CoreError> {
        let (quant_entry, matmul_entry, quantized) = Self::gemm_path(ty)
            .ok_or_else(|| err(format!("unsupported GPU GEMM type {}", ty.name())))?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        if let Some(qentry) = quant_entry {
            let block = if ty == TensorType::Q4_K || ty == TensorType::Q6_K {
                256usize
            } else {
                32usize
            };
            let bytes = if block == 256 {
                batch * (ncols / 256) * 292
            } else {
                batch * (ncols / 32) * 34
            };
            let qbuf = if block == 256 {
                ensure(&mut st.q8_k, &self.core, bytes.max(16))?.handle
            } else {
                ensure(&mut st.q8_0, &self.core, bytes.max(16))?.handle
            };
            let qparams = [check_u32(batch, "batch")?, check_u32(ncols, "ncols")?];
            let qgroups = check_u32(
                (batch * (ncols / block)).div_ceil(WORKGROUP as usize),
                "quantize groups",
            )?;
            st.dispatch(
                qentry,
                [xs, qbuf, dummy, dummy, dummy, dummy, dummy, h_params],
                &qparams,
                qgroups,
            )?;
            let _ = quantized;
            let params = [
                check_u32(batch, "batch")?,
                check_u32(nrows, "nrows")?,
                check_u32(ncols, "ncols")?,
            ];
            let groups = check_u32((batch * nrows).div_ceil(WORKGROUP as usize), "gemm groups")?;
            st.dispatch(
                matmul_entry,
                [weight, qbuf, out, dummy, dummy, dummy, dummy, h_params],
                &params,
                groups,
            )?;
        } else {
            let params = [
                check_u32(batch, "batch")?,
                check_u32(nrows, "nrows")?,
                check_u32(ncols, "ncols")?,
            ];
            let groups = check_u32((batch * nrows).div_ceil(WORKGROUP as usize), "gemm groups")?;
            st.dispatch(
                matmul_entry,
                [weight, xs, out, dummy, dummy, dummy, dummy, h_params],
                &params,
                groups,
            )?;
        }
        Ok(())
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, VkState>, CoreError> {
        self.state
            .lock()
            .map_err(|_| err("device mutex poisoned"))
    }

    fn gemm_path(ty: TensorType) -> Option<(Option<&'static str>, &'static str, bool)> {
        match ty {
            TensorType::F32 => Some((None, ENTRY_MATMUL_F32, false)),
            TensorType::F16 => Some((None, ENTRY_MATMUL_F16, false)),
            TensorType::Q4_K => Some((Some("quantize_q8_k"), "matmul_q4_k_q8", true)),
            TensorType::Q6_K => Some((Some("quantize_q8_k"), "matmul_q6_k_q8", true)),
            TensorType::Q5_0 => Some((Some("quantize_q8_0"), "matmul_q5_0_q8", true)),
            TensorType::Q8_0 => Some((Some("quantize_q8_0"), "matmul_q8_0_q8", true)),
            TensorType::TQ1_0 => Some((Some("quantize_q8_0"), "matmul_tq1_0_q8", true)),
            TensorType::TQ2_0 => Some((Some("quantize_q8_0"), "matmul_tq2_0_q8", true)),
            _ => None,
        }
    }
}

fn check_u32(v: usize, what: &str) -> Result<u32, CoreError> {
    u32::try_from(v).map_err(|_| err(format!("{what} exceeds u32")))
}

impl GpuDevice for VulkanDevice {
    type Buffer = VkBuf;

    fn device_name(&self) -> String {
        self.core.device_name.clone()
    }

    fn memory_info(&self) -> GpuMemoryInfo {
        GpuMemoryInfo {
            total_bytes: self.core.vram_total,
            free_bytes: self.core.vram_total,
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
            .saturating_mul(st.kv_n_kv)
            .saturating_mul(st.kv_max_seq)
            .saturating_mul(st.kv_hd)
            .max(4);
        st.k_buf = VkBuf::new(self.core.clone(), kv_elems * 4)?;
        st.v_buf = VkBuf::new(self.core.clone(), kv_elems * 4)?;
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
        let out_bytes = xs_bytes;
        let aux_bytes = xs_bytes.max(max_seq).saturating_mul(4);
        ensure(&mut st.xs, &self.core, xs_bytes)?;
        ensure(&mut st.out, &self.core, out_bytes)?;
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
        st.q8_0 = VkBuf::new(self.core.clone(), q0_bytes)?;
        st.q8_k = VkBuf::new(self.core.clone(), qk_bytes)?;
        Ok(())
    }

    fn upload_weights(&self, data: &[u8]) -> Result<Self::Buffer, CoreError> {
        let buf = VkBuf::new(self.core.clone(), data.len().max(4))?;
        buf.write_bytes(data);
        Ok(buf)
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
        {
            let b = ensure(&mut st.xs, &self.core, batch * ncols * 4)?;
            b.write_f32(&xs[..batch * ncols]);
        }
        let h_out = {
            let b = ensure(&mut st.out, &self.core, total * 4)?;
            b.handle
        };
        let h_xs = st.xs.handle;
        let weight_handle = weight.handle;
        self.dispatch_gemm_handles(
            &mut st, ty, weight_handle, h_xs, batch, ncols, nrows, h_out,
        )?;
        st.out.read_f32(&mut out[..total]);
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], out: &mut [f32], eps: f32) -> Result<(), CoreError> {
        if x.len() != w.len() || out.len() < x.len() {
            return Err(err("rmsnorm shape mismatch"));
        }
        let n = x.len();
        let mut st = self.lock()?;
        let bytes = n * 4;
        {
            let b = ensure(&mut st.xs, &self.core, bytes)?;
            b.write_f32(x);
        }
        let h_w = {
            let b = ensure(&mut st.aux0, &self.core, bytes)?;
            b.write_f32(w);
            b.handle
        };
        let h_out = {
            let b = ensure(&mut st.out, &self.core, bytes)?;
            b.handle
        };
        let h_xs = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?, eps.to_bits()];
        let bufs = [h_xs, h_w, h_out, dummy, dummy, dummy, dummy, h_params];
        st.dispatch("rmsnorm", bufs, &params, 1)?;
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
        let bytes = x.len() * 4;
        {
            let b = ensure(&mut st.xs, &self.core, bytes)?;
            b.write_f32(x);
        }
        let h_cos = {
            let b = ensure(&mut st.aux0, &self.core, half * 4)?;
            b.write_f32(&cos[..half]);
            b.handle
        };
        let h_sin = {
            let b = ensure(&mut st.aux1, &self.core, half * 4)?;
            b.write_f32(&sin[..half]);
            b.handle
        };
        let h_xs = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let layout_u32 = match layout {
            RopeLayout::Adjacent => 0u32,
            RopeLayout::NeoX => 1u32,
        };
        let params = [
            1u32,
            check_u32(n_heads, "n_heads")?,
            check_u32(head_dim, "head_dim")?,
            check_u32(rope_dim, "rope_dim")?,
            layout_u32,
        ];
        let bufs = [h_xs, h_cos, h_sin, dummy, dummy, dummy, dummy, h_params];
        let total = n_heads * half;
        let groups = check_u32(total.div_ceil(WORKGROUP as usize), "rope groups")?;
        st.dispatch("rope", bufs, &params, groups)?;
        st.xs.read_f32(x);
        Ok(())
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) -> Result<(), CoreError> {
        if gate.len() != up.len() {
            return Err(err("swiglu shape mismatch"));
        }
        let n = gate.len();
        let mut st = self.lock()?;
        let bytes = n * 4;
        {
            let b = ensure(&mut st.xs, &self.core, bytes)?;
            b.write_f32(gate);
        }
        let h_up = {
            let b = ensure(&mut st.aux0, &self.core, bytes)?;
            b.write_f32(up);
            b.handle
        };
        let h_out = {
            let b = ensure(&mut st.out, &self.core, bytes)?;
            b.handle
        };
        let h_xs = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [h_xs, h_up, h_out, dummy, dummy, dummy, dummy, h_params];
        let groups = check_u32(n.div_ceil(WORKGROUP as usize), "swiglu groups")?;
        st.dispatch("swiglu", bufs, &params, groups)?;
        st.out.read_f32(gate);
        Ok(())
    }

    fn softmax(&self, x: &mut [f32]) -> Result<(), CoreError> {
        let n = x.len();
        if n == 0 {
            return Ok(());
        }
        let mut st = self.lock()?;
        {
            let b = ensure(&mut st.xs, &self.core, n * 4)?;
            b.write_f32(x);
        }
        let h_xs = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [h_xs, dummy, dummy, dummy, dummy, dummy, dummy, h_params];
        st.dispatch("softmax", bufs, &params, 1)?;
        st.xs.read_f32(x);
        Ok(())
    }

    fn add_residual(&self, dst: &mut [f32], src: &[f32]) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("add_residual shape mismatch"));
        }
        let n = dst.len();
        let mut st = self.lock()?;
        {
            let b = ensure(&mut st.xs, &self.core, n * 4)?;
            b.write_f32(dst);
        }
        let h_src = {
            let b = ensure(&mut st.aux0, &self.core, n * 4)?;
            b.write_f32(src);
            b.handle
        };
        let h_dst = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [h_dst, h_src, dummy, dummy, dummy, dummy, dummy, h_params];
        let groups = check_u32(n.div_ceil(WORKGROUP as usize), "add groups")?;
        st.dispatch("add_residual", bufs, &params, groups)?;
        st.xs.read_f32(dst);
        Ok(())
    }

    fn axpy(&self, dst: &mut [f32], src: &[f32], alpha: f32) -> Result<(), CoreError> {
        if dst.len() != src.len() {
            return Err(err("axpy shape mismatch"));
        }
        let n = dst.len();
        let mut st = self.lock()?;
        {
            let b = ensure(&mut st.xs, &self.core, n * 4)?;
            b.write_f32(dst);
        }
        let h_src = {
            let b = ensure(&mut st.aux0, &self.core, n * 4)?;
            b.write_f32(src);
            b.handle
        };
        let h_dst = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?, alpha.to_bits()];
        let bufs = [h_dst, h_src, dummy, dummy, dummy, dummy, dummy, h_params];
        let groups = check_u32(n.div_ceil(WORKGROUP as usize), "axpy groups")?;
        st.dispatch("axpy", bufs, &params, groups)?;
        st.xs.read_f32(dst);
        Ok(())
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
        if a.len() != b.len() {
            return Err(err("dot shape mismatch"));
        }
        let n = a.len();
        let mut st = self.lock()?;
        {
            let buf = ensure(&mut st.xs, &self.core, n * 4)?;
            buf.write_f32(a);
        }
        let h_b = {
            let buf = ensure(&mut st.aux0, &self.core, n * 4)?;
            buf.write_f32(b);
            buf.handle
        };
        let h_out = {
            let buf = ensure(&mut st.out, &self.core, 16)?;
            buf.handle
        };
        let h_a = st.xs.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [h_a, h_b, h_out, dummy, dummy, dummy, dummy, h_params];
        st.dispatch("dot", bufs, &params, 1)?;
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
        if k.len() < n_tokens * kvd || v.len() < n_tokens * kvd {
            return Err(err("copy_kv input too small"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv exceeds planned GPU KV capacity"));
        }
        let kptr = st.k_buf.ptr as *mut f32;
        let vptr = st.v_buf.ptr as *mut f32;
        for t in 0..n_tokens {
            let pos = start_pos + t;
            for h in 0..n_kv {
                let src = t * kvd + h * hd;
                let dst = ((layer * n_kv + h) * st.kv_max_seq + pos) * hd;
                unsafe {
                    for j in 0..hd {
                        // Mirror the engine's F16 KV cache storage precision
                        // in the GPU-resident KV mirror.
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
        {
            let b = ensure(&mut st.xs, &self.core, need * 4)?;
            b.write_f32(&q[..need]);
        }
        let h_out = {
            let b = ensure(&mut st.out, &self.core, need * 4)?;
            b.handle
        };
        let h_q = st.xs.handle;
        let h_k = st.k_buf.handle;
        let h_v = st.v_buf.handle;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let layer_off = layer * n_kv * st.kv_max_seq * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let params = [
            check_u32(n_head, "n_head")?,
            check_u32(n_kv, "n_kv")?,
            check_u32(hd, "hd")?,
            check_u32(total_len, "total_len")?,
            check_u32(start_pos, "start_pos")?,
            check_u32(n_tokens, "n_tokens")?,
            check_u32(qd, "qd")?,
            check_u32(layer_off, "layer_off")?,
            check_u32(st.kv_max_seq, "max_seq")?,
            scale.to_bits(),
        ];
        let bufs = [h_q, h_k, h_v, h_out, dummy, dummy, dummy, h_params];
        let groups = check_u32(n_tokens.saturating_mul(n_head), "attention groups")?;
        st.dispatch("flash_attn", bufs, &params, groups)?;
        st.out.read_f32(&mut out[..need]);
        Ok(())
    }

    fn reset_kv(&self) {
        // The GPU KV mirror is position-addressed and overwritten before use;
        // reset only needs to leave no logical length (attention always uses
        // the engine-supplied start_pos + n_tokens causal bound).
    }

    fn truncate_kv(&self, _new_len: usize) {
        // Position-addressed mirror: stale entries past new_len are never read
        // and are overwritten by subsequent copy_kv calls.
    }
}

impl GpuResident for VulkanDevice {
    type F32Tensor = VkBuf;

    fn f32_alloc(&self, len: usize) -> Result<Self::F32Tensor, CoreError> {
        VkBuf::new(self.core.clone(), len.max(1) * 4)
    }

    fn f32_upload(&self, data: &[f32]) -> Result<Self::F32Tensor, CoreError> {
        let buf = VkBuf::new(self.core.clone(), data.len().max(1) * 4)?;
        buf.write_f32(data);
        Ok(buf)
    }

    fn f32_write(
        &self,
        dst: &Self::F32Tensor,
        offset: usize,
        data: &[f32],
    ) -> Result<(), CoreError> {
        if (offset + data.len()) * 4 > dst.size {
            return Err(err("f32_write out of bounds"));
        }
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                (dst.ptr as *mut u8).add(offset * 4),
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
        if (offset + out.len()) * 4 > src.size {
            return Err(err("f32_read out of bounds"));
        }
        if out.is_empty() {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                (src.ptr as *const u8).add(offset * 4),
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
        if rows * cols * 4 > x.size || cols * 4 > w.size || rows * cols * 4 > out.size {
            return Err(err("rmsnorm_rows_dev bounds"));
        }
        let mut st = self.lock()?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [
            check_u32(rows, "rows")?,
            check_u32(cols, "cols")?,
            eps.to_bits(),
        ];
        st.dispatch(
            "rmsnorm_rows",
            [x.handle, w.handle, out.handle, dummy, dummy, dummy, dummy, h_params],
            &params,
            check_u32(rows, "rows")?,
        )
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
        if batch * ncols * 4 > xs.size || batch * nrows * 4 > out.size {
            return Err(err("gemm_dev bounds"));
        }
        let mut st = self.lock()?;
        let weight_handle = weight.handle;
        let xs_handle = xs.handle;
        let out_handle = out.handle;
        self.dispatch_gemm_handles(
            &mut st, ty, weight_handle, xs_handle, batch, ncols, nrows, out_handle,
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
        let rneed = n_tokens * half;
        if need * 4 > x.size || rneed * 4 > cos.size || rneed * 4 > sin.size {
            return Err(err("rope_dev bounds"));
        }
        let mut st = self.lock()?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let layout_u32 = match layout {
            RopeLayout::Adjacent => 0u32,
            RopeLayout::NeoX => 1u32,
        };
        let params = [
            check_u32(n_tokens, "n_tokens")?,
            check_u32(n_heads, "n_heads")?,
            check_u32(head_dim, "head_dim")?,
            check_u32(rope_dim, "rope_dim")?,
            layout_u32,
        ];
        let bufs = [x.handle, cos.handle, sin.handle, dummy, dummy, dummy, dummy, h_params];
        let total = n_tokens * n_heads * half;
        st.dispatch(
            "rope",
            bufs,
            &params,
            check_u32(total.div_ceil(WORKGROUP as usize), "rope groups")?,
        )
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
        if need * 4 > k.size || need * 4 > v.size {
            return Err(err("copy_kv_dev bounds"));
        }
        let mut st = self.lock()?;
        if layer >= st.kv_layers {
            return Err(err("copy_kv_dev layer not pinned on GPU"));
        }
        if start_pos + n_tokens > st.kv_max_seq {
            return Err(err("copy_kv_dev exceeds planned GPU KV capacity"));
        }
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let layer_off = layer * st.kv_n_kv * st.kv_max_seq * st.kv_hd;
        let params = [
            check_u32(n_tokens, "n_tokens")?,
            check_u32(start_pos, "start_pos")?,
            check_u32(cfg.n_head_kv, "n_kv")?,
            check_u32(cfg.head_dim, "hd")?,
            check_u32(st.kv_max_seq, "max_seq")?,
            check_u32(layer_off, "layer_off")?,
        ];
        let kbuf = st.k_buf.handle;
        let vbuf = st.v_buf.handle;
        let bufs = [k.handle, v.handle, kbuf, vbuf, dummy, dummy, dummy, h_params];
        st.dispatch(
            "copy_kv",
            bufs,
            &params,
            check_u32(need.div_ceil(WORKGROUP as usize), "copy_kv groups")?,
        )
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
        if need * 4 > q.size || need * 4 > out.size {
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
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let layer_off = layer * st.kv_n_kv * st.kv_max_seq * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let params = [
            check_u32(cfg.n_head, "n_head")?,
            check_u32(cfg.n_head_kv, "n_kv")?,
            check_u32(hd, "hd")?,
            check_u32(total_len, "total_len")?,
            check_u32(start_pos, "start_pos")?,
            check_u32(n_tokens, "n_tokens")?,
            check_u32(cfg.q_dim, "qd")?,
            check_u32(layer_off, "layer_off")?,
            check_u32(st.kv_max_seq, "max_seq")?,
            scale.to_bits(),
        ];
        let kbuf = st.k_buf.handle;
        let vbuf = st.v_buf.handle;
        let bufs = [q.handle, kbuf, vbuf, out.handle, dummy, dummy, dummy, h_params];
        let groups = check_u32(n_tokens * cfg.n_head, "attention groups")?;
        st.dispatch("flash_attn", bufs, &params, groups)
    }

    fn swiglu_dev(
        &self,
        gate: &Self::F32Tensor,
        up: &Self::F32Tensor,
        n: usize,
    ) -> Result<(), CoreError> {
        if n * 4 > gate.size || n * 4 > up.size {
            return Err(err("swiglu_dev bounds"));
        }
        let mut st = self.lock()?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [gate.handle, up.handle, gate.handle, dummy, dummy, dummy, dummy, h_params];
        st.dispatch(
            "swiglu",
            bufs,
            &params,
            check_u32(n.div_ceil(WORKGROUP as usize), "swiglu groups")?,
        )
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
        if n * 4 > dst.size || n * 4 > src.size {
            return Err(err("add_residual_dev bounds"));
        }
        let mut st = self.lock()?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [check_u32(n, "n")?];
        let bufs = [dst.handle, src.handle, dummy, dummy, dummy, dummy, dummy, h_params];
        st.dispatch(
            "add_residual",
            bufs,
            &params,
            check_u32(n.div_ceil(WORKGROUP as usize), "add groups")?,
        )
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
        if batch * nrows * 4 > out.size || nrows * 4 > bias.size {
            return Err(err("bias_add_dev bounds"));
        }
        let mut st = self.lock()?;
        let dummy = st.dummy.handle;
        let h_params = st.params.handle;
        let params = [
            check_u32(batch, "batch")?,
            check_u32(nrows, "nrows")?,
        ];
        let bufs = [out.handle, bias.handle, dummy, dummy, dummy, dummy, dummy, h_params];
        st.dispatch(
            "bias_add",
            bufs,
            &params,
            check_u32((batch * nrows).div_ceil(WORKGROUP as usize), "bias groups")?,
        )
    }

    fn copy_f32_dev(
        &self,
        dst: &Self::F32Tensor,
        dst_off: usize,
        src: &Self::F32Tensor,
        src_off: usize,
        n: usize,
    ) -> Result<(), CoreError> {
        if (dst_off + n) * 4 > dst.size || (src_off + n) * 4 > src.size {
            return Err(err("copy_f32_dev bounds"));
        }
        if n == 0 {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                (src.ptr as *const u8).add(src_off * 4),
                (dst.ptr as *mut u8).add(dst_off * 4),
                n * 4,
            );
        }
        Ok(())
    }

    fn sync_dev(&self) -> Result<(), CoreError> {
        Ok(())
    }
}

/// Probe the default Vulkan compute device and return its memory snapshot or
/// a typed error suitable for graceful CPU fallback.
pub fn probe_device_memory() -> Result<GpuMemoryInfo, CoreError> {
    VulkanDevice::new().map(|d| d.memory_info())
}

/// Query available Vulkan memory by briefly opening the default compute device.
pub fn query_device_memory() -> Option<GpuMemoryInfo> {
    probe_device_memory().ok()
}

/// Construct a hybrid Vulkan/CPU backend pinned on the first `layer_limit`
/// layers (`None` = all layers when VRAM allows, decided by the caller/planner).
pub fn new_backend(
    layer_limit: Option<usize>,
    threads: usize,
) -> Result<VulkanBackend, CoreError> {
    let device = VulkanDevice::new()?;
    let cpu = rustllm_core::CpuBackend::new(KernelBackend::Auto, threads.max(1))?;
    GpuBackend::new(device, cpu, layer_limit)
}
