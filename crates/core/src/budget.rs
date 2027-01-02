//! Live memory-budget planner.
//!
//! Queries available system RAM (Linux/Android `/proc/meminfo`, Windows
//! `GlobalMemoryStatusEx`, macOS `sysctl`/`vm_stat`) and optional GPU VRAM
//! (filled by a GPU backend in later phases), reserves an OS safety headroom
//! (default 15% or 512 MiB minimum), and computes the memory-optimal layout:
//!
//! * pinned GPU layer count (`--gpu-layers auto|N`)
//! * KV cache dtype (`f16` vs outlier-robust `q8_0`) and maximum safe context
//! * packed weights (offline mmap sidecar / in-memory repack / zero-copy mmap)
//! * MoE hot-expert cache capacity (for MoE models in later phases)
//!
//! All planning is allocation-only at startup (`rustllm plan` or explicit
//! `--max-ram` / `--max-vram` / `--gpu-layers` flags); the decode loop and
//! forward pass are unaffected.

use crate::config::ModelConfig;
#[cfg(feature = "qwen4")]
use crate::config::Qwen4Config;
use crate::error::CoreError;
use crate::gguf::{AlignmentPolicy, GgufFile};
use crate::kv_cache::KvCacheDtype;
use crate::packfile::{default_pack_path, eligible_jobs, try_map_pack_file};
use crate::scratch::Scratch;
use rustllm_kernels::packed::packed_bytes_for;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

pub const MIB: u64 = 1024 * 1024;
pub const DEFAULT_SAFETY_FRACTION: f64 = 0.15;
pub const DEFAULT_SAFETY_MIN_BYTES: u64 = 512 * MIB;

/// GPU layer pinning choice for the planner / future GPU backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuLayersMode {
    /// Pin as many leading layers as fit in the usable VRAM budget.
    #[default]
    Auto,
    /// Do not pin any layer on the GPU.
    Off,
    /// Request an exact number of leading layers (clamped to what fits and
    /// to `n_layers`).
    Fixed(usize),
}

impl FromStr for GpuLayersMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "auto" | "all" => Ok(Self::Auto),
            "off" | "none" => Ok(Self::Off),
            other => other
                .parse::<usize>()
                .map(Self::Fixed)
                .map_err(|_| format!("invalid --gpu-layers value `{other}` (use auto, off, or a layer count)")),
        }
    }
}

impl fmt::Display for GpuLayersMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Off => write!(f, "off"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

/// Weight-repacking layout selected by the planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedRepack {
    /// Offline `.rustllm-pack` sidecar is valid and will be mmapped.
    Sidecar,
    /// Pack weights into anonymous memory at load time.
    InMemory,
    /// Keep raw GGUF matrix rows zero-copy (no packing).
    Off,
    /// Keep weights file-backed and stream them with an estimated resident
    /// working set (advisory `madvise`/page-cache behavior, not a hard cap).
    Stream,
}

impl fmt::Display for PlannedRepack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sidecar => write!(f, "sidecar"),
            Self::InMemory => write!(f, "in-memory"),
            Self::Off => write!(f, "off (zero-copy mmap)"),
            Self::Stream => write!(f, "stream (advisory; cgroup for hard cap)"),
        }
    }
}

/// Live system memory snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub source: &'static str,
}

/// GPU VRAM snapshot supplied by an active GPU backend (None in CPU builds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMemoryInfo {
    pub total_bytes: u64,
    pub free_bytes: u64,
}

/// Planner configuration (CLI flags and defaults).
#[derive(Clone, Debug)]
pub struct BudgetConfig {
    /// Requested context capacity before memory-driven reduction.
    pub requested_ctx: usize,
    pub prefill_batch: usize,
    /// Hard cap on usable CPU budget in bytes (after OS safety headroom).
    pub max_ram_bytes: Option<u64>,
    /// Hard cap on usable GPU VRAM budget in bytes (or planning projection
    /// when no GPU backend is active).
    pub max_vram_bytes: Option<u64>,
    pub gpu_layers: GpuLayersMode,
    /// Whether weight repacking (offline sidecar / in-memory) is allowed.
    pub repack_allowed: bool,
    /// Opt-in CPU streaming-weight layout. Only an estimated working set is
    /// counted as resident weights; residency is advisory unless the OS/cgroup
    /// enforces a hard memory limit.
    pub stream_weights: bool,
    /// True when a GPU backend crate/device is active (future phases).
    pub gpu_backend_active: bool,
    /// Free VRAM reported by a GPU backend; if None, `query_gpu_vram()` or
    /// `max_vram_bytes` is used.
    pub gpu_free_vram_bytes: Option<u64>,
    /// Explicitly requested KV cache dtype (`--kv-cache`). When set, the
    /// planner keeps this dtype if it fits instead of preferring F16.
    pub requested_kv_dtype: Option<KvCacheDtype>,
    /// Fraction of live available RAM reserved as safety headroom.
    pub safety_fraction: f64,
    /// Minimum safety headroom in bytes.
    pub safety_min_bytes: u64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            requested_ctx: 2048,
            prefill_batch: 32,
            max_ram_bytes: None,
            max_vram_bytes: None,
            gpu_layers: GpuLayersMode::Auto,
            repack_allowed: true,
            stream_weights: false,
            requested_kv_dtype: None,
            gpu_backend_active: false,
            gpu_free_vram_bytes: None,
            safety_fraction: DEFAULT_SAFETY_FRACTION,
            safety_min_bytes: DEFAULT_SAFETY_MIN_BYTES,
        }
    }
}

/// MoE hot-expert cache plan (populated when the GGUF describes an MoE model).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoePlan {
    pub experts_per_layer: usize,
    pub experts_used_per_token: usize,
    pub expert_instances_total: usize,
    pub bytes_per_expert: u64,
    pub hot_cache_experts: usize,
    pub hot_cache_bytes: u64,
}

/// Exact planned memory layout for one model + budget.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub model_tensor_bytes: u64,
    pub system_ram_total_bytes: u64,
    pub system_ram_available_bytes: u64,
    pub memory_source: &'static str,
    pub safety_reserve_bytes: u64,
    pub usable_cpu_budget_bytes: u64,
    pub packed_tensors: usize,
    pub packed_raw_bytes: u64,
    pub packed_bytes: u64,
    pub sidecar_valid: bool,
    pub sidecar_file_bytes: u64,
    pub repack: PlannedRepack,
    /// Peak resident weight bytes for the chosen layout (raw mmap rows plus
    /// in-memory packed copy when applicable; estimated stream working set
    /// when streaming).
    pub weights_peak_bytes: u64,
    /// Retained hot file-cache budget for adaptive Stream mode when an
    /// explicit `max_ram_bytes` cap is supplied (0 otherwise; unchanged when
    /// no explicit budget is provided).
    pub stream_cache_bytes: u64,
    /// Number of layers estimated as cold (evicted from file cache) by the
    /// adaptive Stream file-cache selection.
    pub stream_cold_layers: usize,
    pub requested_ctx: usize,
    pub planned_ctx: usize,
    pub ctx_reduced: bool,
    pub kv_dtype: KvCacheDtype,
    pub kv_bytes_per_token: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub planned_cpu_bytes: u64,
    pub fits_cpu: bool,
    pub gpu_backend_active: bool,
    pub gpu_planned: bool,
    pub gpu_available_vram_bytes: Option<u64>,
    pub gpu_usable_vram_bytes: u64,
    pub gpu_layers_requested: GpuLayersMode,
    pub gpu_layers_total: usize,
    pub gpu_layers_pinned: usize,
    pub gpu_weights_bytes: u64,
    pub gpu_kv_bytes: u64,
    pub gpu_layer_bytes_total: u64,
    pub gpu_kv_bytes_per_token: u64,
    pub moe: Option<MoePlan>,
    /// Additional CPU memory required by an optional draft model (weights +
    /// KV cache + scratch + runtime overhead at the planned context).
    pub draft_model_bytes: u64,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct MoeInventory {
    experts_per_layer: usize,
    used_per_token: usize,
    expert_instances_total: usize,
    bytes_per_expert: u64,
}

#[derive(Clone, Debug)]
struct Inventory {
    total_tensor_bytes: u64,
    base_raw_bytes: u64,
    per_layer_raw_bytes: Vec<u64>,
    packed_tensors: usize,
    packed_raw_bytes: u64,
    packed_bytes: u64,
    base_packed_raw_bytes: u64,
    base_packed_bytes: u64,
    per_layer_packed_raw_bytes: Vec<u64>,
    per_layer_packed_bytes: Vec<u64>,
    moe: Option<MoeInventory>,
}

// ---------------------------------------------------------------------------
// System memory / GPU VRAM queries
// ---------------------------------------------------------------------------

/// Parse Linux `/proc/meminfo` text into `(total_bytes, available_bytes)`.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb = 0u64;
    let mut buffers_kb = 0u64;
    let mut cached_kb = 0u64;
    let mut sreclaim_kb = 0u64;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let val = rest
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<u64>().ok());
        let Some(v) = val else { continue };
        match key.trim() {
            "MemTotal" => total_kb = Some(v),
            "MemAvailable" => avail_kb = Some(v),
            "MemFree" => free_kb = v,
            "Buffers" => buffers_kb = v,
            "Cached" => cached_kb = v,
            "SReclaimable" => sreclaim_kb = v,
            _ => {}
        }
    }
    let total = total_kb?;
    let available = avail_kb.unwrap_or_else(|| free_kb + buffers_kb + cached_kb + sreclaim_kb);
    Some((total.saturating_mul(1024), available.saturating_mul(1024)))
}

/// Query live system RAM. Never fails: returns zero bytes with source
/// `"unavailable"` when the platform query cannot be read.
pub fn query_system_memory() -> SystemMemory {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some((total_bytes, available_bytes)) = parse_meminfo(&text) {
                return SystemMemory {
                    total_bytes,
                    available_bytes,
                    source: "/proc/meminfo",
                };
            }
        }
    }
    #[cfg(windows)]
    {
        if let Some((total_bytes, available_bytes)) = windows_memory::query() {
            return SystemMemory {
                total_bytes,
                available_bytes,
                source: "GlobalMemoryStatusEx",
            };
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some((total_bytes, available_bytes)) = macos_memory::query() {
            return SystemMemory {
                total_bytes,
                available_bytes,
                source: "sysctl/vm_stat",
            };
        }
    }
    SystemMemory {
        total_bytes: 0,
        available_bytes: 0,
        source: "unavailable",
    }
}

/// Query free GPU VRAM. CPU-only builds have no active GPU backend and return
/// `None`; GPU backend crates (Phase 5) replace this hook.
pub fn query_gpu_vram() -> Option<GpuMemoryInfo> {
    None
}

#[cfg(windows)]
mod windows_memory {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn query() -> Option<(u64, u64)> {
        let mut status = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: kernel32 writes the fixed-size MEMORYSTATUSEX struct whose
        // dwLength field we set correctly.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        if ok && status.ull_total_phys > 0 {
            Some((status.ull_total_phys, status.ull_avail_phys))
        } else {
            None
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_memory {
    use std::process::Command;

    fn sysctl_u64(name: &str) -> Option<u64> {
        let out = Command::new("sysctl").args(["-n", name]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }

    pub fn query() -> Option<(u64, u64)> {
        let total = sysctl_u64("hw.memsize")?;
        let page_size = sysctl_u64("hw.pagesize").unwrap_or(16384);
        let out = Command::new("vm_stat").output().ok();
        let mut avail_pages = 0u64;
        let mut parsed_any = false;
        if let Some(out) = out {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let line = line.trim();
                    let Some(rest) = line.strip_prefix("Pages ") else {
                        continue;
                    };
                    let Some((kind, count)) = rest.split_once(':') else {
                        continue;
                    };
                    if matches!(kind, "free" | "inactive" | "speculative") {
                        if let Ok(pages) = count
                            .trim()
                            .trim_end_matches('.')
                            .parse::<u64>()
                        {
                            avail_pages = avail_pages.saturating_add(pages);
                            parsed_any = true;
                        }
                    }
                }
            }
        }
        let available = if parsed_any {
            avail_pages.saturating_mul(page_size).min(total)
        } else {
            // Conservative fallback when vm_stat is unavailable.
            total / 2
        };
        Some((total, available))
    }
}

// ---------------------------------------------------------------------------
// Exact memory accounting helpers
// ---------------------------------------------------------------------------

/// Safety headroom: max(fraction * available, minimum), capped at available.
pub fn safety_reserve_bytes(available_bytes: u64, fraction: f64, min_bytes: u64) -> u64 {
    let frac = (available_bytes as f64 * fraction.max(0.0)).ceil() as u64;
    frac.max(min_bytes).min(available_bytes)
}

/// Exact KV-cache byte footprint for `n_layers` identical transformer layers.
fn kv_cache_bytes_for_layers(
    cfg: &ModelConfig,
    dtype: KvCacheDtype,
    ctx: usize,
    n_layers: usize,
) -> Option<u64> {
    if ctx == 0 || n_layers == 0 {
        return Some(0);
    }
    let layers = n_layers as u64;
    let kv_heads = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let ctx64 = ctx as u64;
    let values_one_set = layers.checked_mul(kv_heads)?.checked_mul(hd)?; // K values = V values
    match dtype {
        KvCacheDtype::F16 => {
            // K + V values * 2 bytes/value
            ctx64.checked_mul(values_one_set)?.checked_mul(4)
        }
        KvCacheDtype::Q8_0 => {
            // Per-token V blocks require head_dim % 32 == 0 (KvCache::new check).
            if !cfg.head_dim.is_multiple_of(32) {
                return None;
            }
            // K: int8 codes + f16 per-channel scale per 32-token group.
            let k_codes = ctx64.checked_mul(values_one_set)?;
            let groups = ctx64.div_ceil(32);
            let k_scales = groups
                .checked_mul(layers)?
                .checked_mul(kv_heads)?
                .checked_mul(hd)?
                .checked_mul(2)?;
            // V: per-token Q8_0 blocks of 34 bytes per 32 values.
            let v_blocks = ctx64
                .checked_mul(layers)?
                .checked_mul(kv_heads)?
                .checked_mul(hd / 32)?;
            let v_bytes = v_blocks.checked_mul(34)?;
            // Recent f32 K rollback ring: min(ctx, 64) vectors per head/layer.
            let ring = ctx64.min(64);
            let ring_bytes = ring
                .checked_mul(layers)?
                .checked_mul(kv_heads)?
                .checked_mul(hd)?
                .checked_mul(4)?;
            Some(
                k_codes
                    .checked_add(k_scales)?
                    .checked_add(v_bytes)?
                    .checked_add(ring_bytes)?,
            )
        }
    }
}

/// Exact KV-cache bytes for all layers at `ctx` with `dtype`.
pub fn kv_cache_bytes(cfg: &ModelConfig, dtype: KvCacheDtype, ctx: usize) -> Option<u64> {
    kv_cache_bytes_for_layers(cfg, dtype, ctx, cfg.n_layers)
}

fn runtime_overhead_bytes(cfg: &ModelConfig) -> u64 {
    let vocab = cfg.n_vocab as u64;
    // External logits buffer (f32) + SamplingScratch (indices u32, probs f32,
    // adjusted f32, 2048 radix buckets f32) + ~2 MiB worker stacks/allocator.
    let logits = vocab.saturating_mul(4);
    let sampling = vocab
        .saturating_mul(12)
        .saturating_add(2048 * 4);
    logits
        .saturating_add(sampling)
        .saturating_add(2 * MIB)
}

fn layer_index(name: &str, n_layers: usize) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let idx = rest[..dot].parse::<usize>().ok()?;
    (idx < n_layers).then_some(idx)
}

fn build_inventory(cfg: &ModelConfig, gguf: &GgufFile) -> Inventory {
    let n = cfg.n_layers;
    let mut inv = Inventory {
        total_tensor_bytes: 0,
        base_raw_bytes: 0,
        per_layer_raw_bytes: vec![0; n],
        packed_tensors: 0,
        packed_raw_bytes: 0,
        packed_bytes: 0,
        base_packed_raw_bytes: 0,
        base_packed_bytes: 0,
        per_layer_packed_raw_bytes: vec![0; n],
        per_layer_packed_bytes: vec![0; n],
        moe: None,
    };
    for view in gguf.tensors() {
        let bytes = view.info().byte_len as u64;
        inv.total_tensor_bytes = inv.total_tensor_bytes.saturating_add(bytes);
        if let Some(i) = layer_index(view.name(), n) {
            inv.per_layer_raw_bytes[i] = inv.per_layer_raw_bytes[i].saturating_add(bytes);
        } else {
            inv.base_raw_bytes = inv.base_raw_bytes.saturating_add(bytes);
        }
    }
    for (name, ty, rows, cols) in eligible_jobs(gguf) {
        let raw = gguf
            .tensor(&name)
            .map(|v| v.info().byte_len as u64)
            .unwrap_or(0);
        let packed = packed_bytes_for(ty, rows, cols)
            .map(|v| v as u64)
            .unwrap_or(0);
        inv.packed_tensors += 1;
        inv.packed_raw_bytes = inv.packed_raw_bytes.saturating_add(raw);
        inv.packed_bytes = inv.packed_bytes.saturating_add(packed);
        if let Some(i) = layer_index(&name, n) {
            inv.per_layer_packed_raw_bytes[i] =
                inv.per_layer_packed_raw_bytes[i].saturating_add(raw);
            inv.per_layer_packed_bytes[i] =
                inv.per_layer_packed_bytes[i].saturating_add(packed);
        } else {
            inv.base_packed_raw_bytes = inv.base_packed_raw_bytes.saturating_add(raw);
            inv.base_packed_bytes = inv.base_packed_bytes.saturating_add(packed);
        }
    }
    inv.moe = detect_moe(cfg, gguf);
    inv
}

fn detect_moe(cfg: &ModelConfig, gguf: &GgufFile) -> Option<MoeInventory> {
    let arch = cfg.arch.name();
    let experts = gguf.get_u64(&format!("{arch}.expert_count")).ok()? as usize;
    let used = gguf.get_u64(&format!("{arch}.expert_used_count")).ok()? as usize;
    if experts == 0 || used == 0 {
        return None;
    }
    let used = used.min(experts);
    let mut exps_bytes = 0u64;
    for view in gguf.tensors() {
        if view.name().contains("_exps") {
            exps_bytes = exps_bytes.saturating_add(view.info().byte_len as u64);
        }
    }
    let total = cfg.n_layers.checked_mul(experts)?;
    let bytes_per_expert = if total > 0 {
        exps_bytes / total as u64
    } else {
        0
    };
    Some(MoeInventory {
        experts_per_layer: experts,
        used_per_token: used,
        expert_instances_total: total,
        bytes_per_expert,
    })
}

/// Peak resident weight bytes for the CPU-resident layers `pinned..n_layers`
/// under a repacking layout. Streaming keeps all non-layer weights plus one
/// active transformer layer resident (`MADV_DONTNEED` drops completed layers);
/// that working set is an advisory planning estimate, not an enforced cap.
fn cpu_weights_peak(inv: &Inventory, repack: PlannedRepack, pinned_layers: usize) -> u64 {
    let skip = pinned_layers.min(inv.per_layer_raw_bytes.len());
    let raw_layers: u64 = inv.per_layer_raw_bytes[skip..].iter().sum();
    let raw_cpu = inv.base_raw_bytes.saturating_add(raw_layers);
    if repack == PlannedRepack::Stream {
        let max_layer = inv.per_layer_raw_bytes[skip..]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        return inv.base_raw_bytes.saturating_add(max_layer).min(raw_cpu);
    }
    if inv.packed_tensors == 0 {
        return raw_cpu;
    }
    let packed_layers: u64 = inv.per_layer_packed_bytes[skip..].iter().sum();
    let packed_raw_layers: u64 = inv.per_layer_packed_raw_bytes[skip..].iter().sum();
    let packed_cpu = inv.base_packed_bytes.saturating_add(packed_layers);
    let packed_raw_cpu = inv.base_packed_raw_bytes.saturating_add(packed_raw_layers);
    match repack {
        PlannedRepack::Off => raw_cpu,
        PlannedRepack::InMemory => raw_cpu.saturating_add(packed_cpu),
        PlannedRepack::Sidecar => {
            let nonpacked_raw = raw_cpu.saturating_sub(packed_raw_cpu);
            nonpacked_raw.saturating_add(packed_cpu).max(raw_cpu)
        }
        PlannedRepack::Stream => raw_cpu,
    }
}

/// Choose a bounded cold subset of layers for adaptive Stream page-cache
/// retention: greedily keep whole layers hot while their total weight bytes fit
/// in `retained_bytes`; every other layer is marked cold and will be evicted
/// with range-targeted `posix_fadvise(DONTNEED)` after its MADV_DONTNEED.
pub(crate) fn select_cold_layers(layer_bytes: &[u64], retained_bytes: u64) -> Vec<bool> {
    let mut remaining = retained_bytes;
    let mut cold = Vec::with_capacity(layer_bytes.len());
    for &bytes in layer_bytes {
        if bytes > remaining {
            cold.push(true);
        } else {
            remaining -= bytes;
            cold.push(false);
        }
    }
    cold
}

fn stream_cache_plan(
    inv: &Inventory,
    budget: &BudgetConfig,
    repack: PlannedRepack,
    usable_cpu: u64,
    planned_cpu_bytes: u64,
    fits_cpu: bool,
) -> (u64, usize) {
    if !(budget.stream_weights
        && budget.max_ram_bytes.is_some()
        && repack == PlannedRepack::Stream
        && fits_cpu)
    {
        return (0, 0);
    }
    // Headroom covers non-layer weights + one active layer (`weights_peak`),
    // KV cache, scratch, and runtime overhead (`planned_cpu_bytes`); any
    // remaining explicit-budget headroom can retain whole hot layers. This
    // applies to dense and MoE layers alike; MoE layers include all routed
    // expert tensors.
    let retained = usable_cpu.saturating_sub(planned_cpu_bytes);
    let cold = select_cold_layers(&inv.per_layer_raw_bytes, retained);
    let cold_layers = cold.iter().filter(|&&c| c).count();
    (retained, cold_layers)
}

#[derive(Clone, Copy, Debug)]
struct MemFit {
    dtype: KvCacheDtype,
    ctx: usize,
    kv_bytes: u64,
    scratch_bytes: u64,
    total_bytes: u64,
    fits: bool,
}

fn mem_fit_at(
    cfg: &ModelConfig,
    weights_peak: u64,
    dtype: KvCacheDtype,
    ctx: usize,
    prefill_batch: usize,
    usable: u64,
) -> Option<MemFit> {
    let kv_bytes = kv_cache_bytes(cfg, dtype, ctx)?;
    let scratch_bytes = Scratch::estimate_bytes(cfg, ctx, prefill_batch) as u64;
    let overhead = runtime_overhead_bytes(cfg);
    let total_bytes = weights_peak
        .saturating_add(kv_bytes)
        .saturating_add(scratch_bytes)
        .saturating_add(overhead);
    Some(MemFit {
        dtype,
        ctx,
        kv_bytes,
        scratch_bytes,
        total_bytes,
        fits: total_bytes <= usable,
    })
}

fn max_fit_ctx(
    cfg: &ModelConfig,
    weights_peak: u64,
    dtype: KvCacheDtype,
    ctx_cap: usize,
    prefill_batch: usize,
    usable: u64,
) -> Option<MemFit> {
    if ctx_cap == 0 {
        return None;
    }
    let one = mem_fit_at(cfg, weights_peak, dtype, 1, prefill_batch, usable)?;
    if !one.fits {
        return None;
    }
    let mut lo = 1usize;
    let mut hi = ctx_cap;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match mem_fit_at(cfg, weights_peak, dtype, mid, prefill_batch, usable) {
            Some(m) if m.fits => lo = mid,
            _ => hi = mid - 1,
        }
    }
    mem_fit_at(cfg, weights_peak, dtype, lo, prefill_batch, usable)
}

/// Evaluate a repacking choice, preferring F16 at the requested context, then
/// Q8_0 at the requested context, then the dtype/context combination that
/// maximizes safe context (F16 on ties).
fn eval_repack(
    cfg: &ModelConfig,
    weights_peak: u64,
    ctx_cap: usize,
    prefill_batch: usize,
    usable: u64,
    requested: Option<KvCacheDtype>,
) -> MemFit {
    if let Some(dtype) = requested {
        if let Some(fit) = mem_fit_at(cfg, weights_peak, dtype, ctx_cap, prefill_batch, usable) {
            if fit.fits {
                return fit;
            }
        }
        if let Some(fit) = max_fit_ctx(cfg, weights_peak, dtype, ctx_cap, prefill_batch, usable) {
            return fit;
        }
    }
    if let Some(f16) = mem_fit_at(cfg, weights_peak, KvCacheDtype::F16, ctx_cap, prefill_batch, usable) {
        if f16.fits {
            return f16;
        }
    }
    if let Some(q8) = mem_fit_at(cfg, weights_peak, KvCacheDtype::Q8_0, ctx_cap, prefill_batch, usable) {
        if q8.fits {
            return q8;
        }
    }
    let f16 = max_fit_ctx(cfg, weights_peak, KvCacheDtype::F16, ctx_cap, prefill_batch, usable);
    let q8 = max_fit_ctx(cfg, weights_peak, KvCacheDtype::Q8_0, ctx_cap, prefill_batch, usable);
    match (f16, q8) {
        (Some(a), Some(b)) => {
            if b.ctx > a.ctx {
                b
            } else {
                a
            }
        }
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => {
            // Nothing fits even at ctx=1: report the least-bad candidate
            // (prefer F16 if supported; Qwen-style head_dim%32==0 still reports
            // Q8_0 only if F16 itself is unavailable, which cannot happen for
            // valid configs).
            mem_fit_at(cfg, weights_peak, KvCacheDtype::F16, 1, prefill_batch, usable)
                .unwrap_or(MemFit {
                    dtype: KvCacheDtype::F16,
                    ctx: 1,
                    kv_bytes: 0,
                    scratch_bytes: 0,
                    total_bytes: u64::MAX,
                    fits: false,
                })
        }
    }
}

fn dtype_rank(dtype: KvCacheDtype) -> u8 {
    match dtype {
        KvCacheDtype::F16 => 0,
        KvCacheDtype::Q8_0 => 1,
    }
}

fn repack_rank(r: PlannedRepack) -> u8 {
    match r {
        PlannedRepack::Sidecar => 0,
        PlannedRepack::InMemory => 1,
        PlannedRepack::Stream | PlannedRepack::Off => 2,
    }
}

fn plan_inventory(
    cfg: &ModelConfig,
    inv: &Inventory,
    budget: &BudgetConfig,
    sys: SystemMemory,
    gpu: Option<GpuMemoryInfo>,
    sidecar_valid: bool,
    sidecar_file_bytes: u64,
) -> MemoryPlan {
    let mut warnings: Vec<String> = Vec::new();
    let reserve = safety_reserve_bytes(
        sys.available_bytes,
        budget.safety_fraction,
        budget.safety_min_bytes,
    );
    let live_budget = sys.available_bytes.saturating_sub(reserve);
    let usable_cpu = match budget.max_ram_bytes {
        Some(cap) => live_budget.min(cap),
        None => live_budget,
    };
    if sys.available_bytes == 0 {
        warnings.push("could not query live system memory; available budget is 0".into());
    }
    if let Some(cap) = budget.max_ram_bytes {
        if cap > live_budget {
            warnings.push(format!(
                "--max-ram cap {} MiB exceeds live usable memory {} MiB after safety reserve; using live budget",
                cap / MIB,
                live_budget / MIB
            ));
        }
    }

    let requested_ctx = budget.requested_ctx.max(1);
    let ctx_cap = if cfg.n_ctx_train > 0 {
        if requested_ctx > cfg.n_ctx_train {
            warnings.push(format!(
                "requested context {} exceeds model training context {}; capped",
                requested_ctx, cfg.n_ctx_train
            ));
        }
        requested_ctx.min(cfg.n_ctx_train)
    } else {
        requested_ctx
    };

    let candidates: Vec<PlannedRepack> = if budget.stream_weights {
        vec![PlannedRepack::Stream]
    } else if !budget.repack_allowed {
        vec![PlannedRepack::Off]
    } else if sidecar_valid {
        vec![PlannedRepack::Sidecar]
    } else if inv.packed_tensors > 0 {
        vec![PlannedRepack::InMemory, PlannedRepack::Off]
    } else {
        vec![PlannedRepack::Off]
    };
    let evals: Vec<(PlannedRepack, MemFit)> = candidates
        .iter()
        .map(|&repack| {
            let weights = cpu_weights_peak(inv, repack, 0);
            let fit = eval_repack(
                cfg,
                weights,
                ctx_cap,
                budget.prefill_batch,
                usable_cpu,
                budget.requested_kv_dtype,
            );
            (repack, fit)
        })
        .collect();
    let requested_fit = |r: &(PlannedRepack, MemFit)| r.1.fits && r.1.ctx == ctx_cap;
    let chosen_pair = if let Some(pair) = evals
        .iter()
        .filter(|r| requested_fit(r))
        .min_by_key(|r| (dtype_rank(r.1.dtype), repack_rank(r.0)))
    {
        *pair
    } else if let Some(pair) = evals
        .iter()
        .filter(|r| r.1.fits)
        .max_by_key(|r| (r.1.ctx, u8::MAX - dtype_rank(r.1.dtype), u8::MAX - repack_rank(r.0)))
    {
        *pair
    } else {
        // Nothing fits even at context 1: pick the layout with the smallest
        // peak footprint (zero-copy rows are smallest when packing adds RSS).
        *evals
            .iter()
            .min_by_key(|r| (r.1.total_bytes, repack_rank(r.0), dtype_rank(r.1.dtype)))
            .unwrap()
    };
    let (chosen_repack, mut chosen_fit) = chosen_pair;
    if chosen_repack == PlannedRepack::Off && inv.packed_tensors > 0 && !sidecar_valid {
        warnings.push(
            "in-memory weight repacking did not fit the budget; using zero-copy GGUF rows (run `rustllm pack` for an offline sidecar to regain packed decode speed with low RSS)"
                .into(),
        );
    }
    if chosen_repack == PlannedRepack::InMemory && inv.packed_tensors > 0 && !sidecar_valid {
        warnings.push(
            "weights will be repacked into memory (+packed RSS); run `rustllm pack -m MODEL` to build an offline mmap sidecar"
                .into(),
        );
    }
    if !chosen_fit.fits {
        warnings.push(format!(
            "model does not fit the CPU budget even at context 1 (need {} MiB, usable {} MiB)",
            chosen_fit.total_bytes / MIB,
            usable_cpu / MIB
        ));
    } else if chosen_fit.ctx < ctx_cap {
        warnings.push(format!(
            "context reduced from requested {} to {} to fit the memory budget",
            ctx_cap, chosen_fit.ctx
        ));
    }

    // ---- GPU / hybrid layer split ----------------------------------------
    // Stream mode is CPU-only: never offload/pin layers or subtract weights
    // from the CPU footprint even if a GPU backend/VRAM budget is present.
    let live_gpu = budget.gpu_free_vram_bytes.or_else(|| gpu.map(|g| g.free_bytes));
    let gpu_planned = !budget.stream_weights
        && (budget.gpu_backend_active || live_gpu.is_some() || budget.max_vram_bytes.is_some());
    let gpu_usable_vram = if budget.stream_weights {
        0
    } else {
        match (live_gpu, budget.max_vram_bytes) {
            (Some(free), Some(cap)) => {
                let reserve = safety_reserve_bytes(free, budget.safety_fraction, budget.safety_min_bytes);
                free.saturating_sub(reserve).min(cap)
            }
            (Some(free), None) => {
                let reserve = safety_reserve_bytes(free, budget.safety_fraction, budget.safety_min_bytes);
                free.saturating_sub(reserve)
            }
            (None, Some(cap)) => cap,
            (None, None) => 0,
        }
    };
    if budget.max_vram_bytes.is_some() && !budget.gpu_backend_active {
        warnings.push(
            "--max-vram given without an active GPU backend (CPU-only build); the VRAM layer split is a planning projection"
                .into(),
        );
    }
    let gpu_layers_total = cfg.n_layers;
    let mut gpu_layers_pinned = 0usize;


    let gpu_kv_bytes_per_token;
    let (gpu_weights_bytes, gpu_kv_bytes) = if gpu_planned && gpu_usable_vram > 0 {
        let per_layer_kv = kv_cache_bytes_for_layers(cfg, chosen_fit.dtype, chosen_fit.ctx, 1)
            .unwrap_or(0);
        gpu_kv_bytes_per_token =
            kv_cache_bytes_for_layers(cfg, chosen_fit.dtype, 1, 1).unwrap_or(0);
        let target = match budget.gpu_layers {
            GpuLayersMode::Off => 0,
            GpuLayersMode::Auto => gpu_layers_total,
            GpuLayersMode::Fixed(n) => n.min(gpu_layers_total),
        };
        let mut used = 0u64;
        for i in 0..target {
            let layer_bytes = inv.per_layer_raw_bytes[i].saturating_add(per_layer_kv);
            if used.saturating_add(layer_bytes) > gpu_usable_vram {
                break;
            }
            used = used.saturating_add(layer_bytes);
            gpu_layers_pinned = i + 1;
        }
        if let GpuLayersMode::Fixed(n) = budget.gpu_layers {
            let req = n.min(gpu_layers_total);
            if gpu_layers_pinned < req {
                warnings.push(format!(
                    "requested {} GPU layers but only {} fit in {} MiB usable VRAM at context {}",
                    req,
                    gpu_layers_pinned,
                    gpu_usable_vram / MIB,
                    chosen_fit.ctx
                ));
            }
        }
        let pinned_raw: u64 = inv.per_layer_raw_bytes[..gpu_layers_pinned].iter().sum();
        (pinned_raw, per_layer_kv.saturating_mul(gpu_layers_pinned as u64))
    } else {
        gpu_kv_bytes_per_token = 0;
        if let GpuLayersMode::Fixed(n) = budget.gpu_layers {
            if n > 0 {
                warnings.push(format!(
                    "requested {} GPU layers but no active GPU backend / VRAM budget is available; pinning 0 layers",
                    n
                ));
            }
        }
        (0, 0)
    };
    let gpu_layer_bytes_total = gpu_weights_bytes.saturating_add(gpu_kv_bytes);

    // ---- CPU footprint after optional GPU offload ------------------------
    // Only an active GPU backend actually removes layer weights/KV from the
    // CPU resident set; `--max-vram` without a GPU backend is a projection
    // and must not make a non-fitting CPU model look like it fits.
    let cpu_offloaded_layers = if budget.gpu_backend_active && !budget.stream_weights {
        gpu_layers_pinned
    } else {
        0
    };
    if gpu_planned && !budget.gpu_backend_active && gpu_layers_pinned > 0 {
        warnings.push(
            "projected GPU-pinned layers are not subtracted from the CPU footprint because no GPU backend is active"
                .into(),
        );
    }
    let weights_peak = cpu_weights_peak(inv, chosen_repack, cpu_offloaded_layers);
    let cpu_layers = cfg.n_layers.saturating_sub(cpu_offloaded_layers);
    let cpu_kv_bytes = if cpu_layers == cfg.n_layers {
        chosen_fit.kv_bytes
    } else {
        kv_cache_bytes_for_layers(cfg, chosen_fit.dtype, chosen_fit.ctx, cpu_layers)
            .unwrap_or(chosen_fit.kv_bytes)
    };
    let overhead = runtime_overhead_bytes(cfg);
    let planned_cpu_bytes = weights_peak
        .saturating_add(cpu_kv_bytes)
        .saturating_add(chosen_fit.scratch_bytes)
        .saturating_add(overhead);
    let fits_cpu = planned_cpu_bytes <= usable_cpu;
    let (stream_cache_bytes, stream_cold_layers) = stream_cache_plan(
        inv,
        budget,
        chosen_repack,
        usable_cpu,
        planned_cpu_bytes,
        fits_cpu,
    );
    // Update chosen fit total to include GPU-adjusted CPU footprint for
    // reporting consistency (ctx/kv stay the full-model plan).
    chosen_fit.total_bytes = planned_cpu_bytes;

    // ---- MoE hot-expert cache plan ---------------------------------------
    let moe = inv.moe.as_ref().map(|m| {
        let remaining = usable_cpu.saturating_sub(planned_cpu_bytes);
        let slots = if chosen_repack == PlannedRepack::Stream {
            0
        } else if m.bytes_per_expert > 0 {
            (remaining / m.bytes_per_expert) as usize
        } else {
            0
        }
        .min(m.expert_instances_total);
        MoePlan {
            experts_per_layer: m.experts_per_layer,
            experts_used_per_token: m.used_per_token,
            expert_instances_total: m.expert_instances_total,
            bytes_per_expert: m.bytes_per_expert,
            hot_cache_experts: slots,
            hot_cache_bytes: (slots as u64).saturating_mul(m.bytes_per_expert),
        }
    });

    let kv_bytes_per_token = if chosen_fit.ctx > 0 {
        chosen_fit.kv_bytes / chosen_fit.ctx as u64
    } else {
        0
    };
    MemoryPlan {
        model_tensor_bytes: inv.total_tensor_bytes,
        system_ram_total_bytes: sys.total_bytes,
        system_ram_available_bytes: sys.available_bytes,
        memory_source: sys.source,
        safety_reserve_bytes: reserve,
        usable_cpu_budget_bytes: usable_cpu,
        packed_tensors: inv.packed_tensors,
        packed_raw_bytes: inv.packed_raw_bytes,
        packed_bytes: inv.packed_bytes,
        sidecar_valid,
        sidecar_file_bytes,
        repack: chosen_repack,
        weights_peak_bytes: weights_peak,
        stream_cache_bytes,
        stream_cold_layers,
        requested_ctx,
        planned_ctx: chosen_fit.ctx,
        ctx_reduced: chosen_fit.ctx < ctx_cap,
        kv_dtype: chosen_fit.dtype,
        kv_bytes_per_token,
        kv_cache_bytes: chosen_fit.kv_bytes,
        scratch_bytes: chosen_fit.scratch_bytes,
        runtime_overhead_bytes: overhead,
        planned_cpu_bytes,
        fits_cpu,
        gpu_backend_active: budget.gpu_backend_active && !budget.stream_weights,
        gpu_planned,
        gpu_available_vram_bytes: if budget.stream_weights {
            None
        } else {
            live_gpu.or(budget.max_vram_bytes)
        },
        gpu_usable_vram_bytes: gpu_usable_vram,
        gpu_layers_requested: budget.gpu_layers,
        gpu_layers_total,
        gpu_layers_pinned,
        gpu_weights_bytes,
        gpu_kv_bytes,
        gpu_layer_bytes_total,
        gpu_kv_bytes_per_token,
        moe,
        draft_model_bytes: 0,
        warnings,
    }
}

/// Plan memory for a target model plus an optional draft model used for
/// speculative decoding. The draft model's weights, KV cache, scratch and
/// runtime overhead at the planned target context are added to the CPU
/// footprint so `rustllm plan --draft-model ...` stays accurate.
pub fn plan_model_path_with_draft(
    target_path: &Path,
    draft_path: &Path,
    policy: AlignmentPolicy,
    budget: &BudgetConfig,
) -> Result<MemoryPlan, CoreError> {
    let (_, target_inv, mut plan) =
        plan_model_path_with_inventory(target_path, policy, budget)?;
    let draft_gguf = GgufFile::open(draft_path, policy)?;
    let draft_cfg = ModelConfig::from_gguf(&draft_gguf)?;
    let draft_inv = build_inventory(&draft_cfg, &draft_gguf);
    apply_draft_plan(
        &target_inv,
        &draft_cfg,
        &draft_inv,
        budget,
        &mut plan,
    )?;
    Ok(plan)
}

fn apply_draft_plan(
    target_inv: &Inventory,
    draft_cfg: &ModelConfig,
    draft_inv: &Inventory,
    budget: &BudgetConfig,
    plan: &mut MemoryPlan,
) -> Result<(), CoreError> {
    let ctx = plan.planned_ctx.max(1);
    let draft_kv = kv_cache_bytes(draft_cfg, plan.kv_dtype, ctx).ok_or_else(|| {
        CoreError::Config(format!(
            "draft model cannot use planned KV dtype {:?} at context {ctx}",
            plan.kv_dtype
        ))
    })?;
    let draft_scratch =
        Scratch::estimate_bytes(draft_cfg, ctx, budget.prefill_batch.max(1)) as u64;
    let draft_repack = match plan.repack {
        PlannedRepack::Off | PlannedRepack::Stream => plan.repack,
        _ => PlannedRepack::InMemory,
    };
    let draft_weights = cpu_weights_peak(draft_inv, draft_repack, 0);
    let draft_bytes = draft_weights
        .saturating_add(draft_kv)
        .saturating_add(draft_scratch)
        .saturating_add(runtime_overhead_bytes(draft_cfg));
    plan.draft_model_bytes = draft_bytes;
    plan.planned_cpu_bytes = plan.planned_cpu_bytes.saturating_add(draft_bytes);
    plan.fits_cpu = plan.planned_cpu_bytes <= plan.usable_cpu_budget_bytes;
    let (cache_bytes, cold_layers) = stream_cache_plan(
        target_inv,
        budget,
        plan.repack,
        plan.usable_cpu_budget_bytes,
        plan.planned_cpu_bytes,
        plan.fits_cpu,
    );
    plan.stream_cache_bytes = cache_bytes;
    plan.stream_cold_layers = cold_layers;
    if !plan.fits_cpu {
        plan.warnings.push(format!(
            "draft model adds {:.1} MiB at context {ctx}; combined plan exceeds usable CPU budget",
            draft_bytes as f64 / MIB as f64
        ));
    }
    Ok(())
}

/// Plan memory for a model with explicit live/GPU readings (deterministic
/// helper used by tests).
pub fn plan_model_with(
    cfg: &ModelConfig,
    gguf: &GgufFile,
    path: &Path,
    budget: &BudgetConfig,
    sys: SystemMemory,
    gpu: Option<GpuMemoryInfo>,
) -> MemoryPlan {
    let (sidecar_valid, sidecar_file_bytes) = sidecar_plan_state(path, gguf);
    let inv = build_inventory(cfg, gguf);
    plan_inventory(cfg, &inv, budget, sys, gpu, sidecar_valid, sidecar_file_bytes)
}

fn sidecar_plan_state(path: &Path, gguf: &GgufFile) -> (bool, u64) {
    let pack_path = default_pack_path(path);
    let valid = try_map_pack_file(&pack_path, path, gguf)
        .ok()
        .flatten()
        .is_some();
    let bytes = if valid {
        std::fs::metadata(&pack_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    (valid, bytes)
}

/// Plan memory for a model path using live system RAM and GPU readings.
pub fn plan_model(
    cfg: &ModelConfig,
    gguf: &GgufFile,
    path: &Path,
    budget: &BudgetConfig,
) -> MemoryPlan {
    let sys = query_system_memory();
    let gpu = query_gpu_vram();
    plan_model_with(cfg, gguf, path, budget, sys, gpu)
}

/// Open a GGUF model, extract its config, and produce a memory plan.
pub fn plan_model_path(
    path: impl AsRef<Path>,
    policy: AlignmentPolicy,
    budget: &BudgetConfig,
) -> Result<MemoryPlan, CoreError> {
    Ok(plan_model_path_with_inventory(path.as_ref(), policy, budget)?.2)
}

fn plan_model_path_with_inventory(
    path: &Path,
    policy: AlignmentPolicy,
    budget: &BudgetConfig,
) -> Result<(ModelConfig, Inventory, MemoryPlan), CoreError> {
    let gguf = GgufFile::open(path, policy)?;
    let cfg = ModelConfig::from_gguf(&gguf)?;
    let (sidecar_valid, sidecar_file_bytes) = sidecar_plan_state(path, &gguf);
    let inv = build_inventory(&cfg, &gguf);
    let sys = query_system_memory();
    let gpu = query_gpu_vram();
    let plan = plan_inventory(
        &cfg,
        &inv,
        budget,
        sys,
        gpu,
        sidecar_valid,
        sidecar_file_bytes,
    );
    Ok((cfg, inv, plan))
}


// ---------------------------------------------------------------------------
// Qwen4 hybrid state + memory planning (Q11, opt-in `qwen4` feature)
// ---------------------------------------------------------------------------

/// System page granularity used when accounting mmap hot pages per shard.
#[cfg(feature = "qwen4")]
pub const QWEN4_PAGE_BYTES: u64 = 4096;

/// Inputs for [`plan_qwen4_memory`]. Shard file sizes and expected hot mapped
/// bytes are supplied per shard (zero-copy split GGUF shards are mapped
/// separately; hot pages are counted page-rounded per shard). `active_weight_bytes`
/// is the separately resident/active weight working set (base tensors plus
/// selected expert rows or packed buffers), and `tokenizer_bytes` is the
/// tokenizer heap footprint (use a measured tokenizer size or conservative
/// estimate from its metadata).
#[cfg(feature = "qwen4")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MemoryInputs {
    pub requested_ctx: usize,
    pub prefill_batch: usize,
    pub shard_file_bytes: Vec<u64>,
    pub shard_hot_bytes: Vec<u64>,
    pub active_weight_bytes: u64,
    pub tokenizer_bytes: u64,
    pub max_ram_bytes: Option<u64>,
    pub gpu_backend_active: bool,
    pub gpu_layers: GpuLayersMode,
    pub speculative: bool,
}

#[cfg(feature = "qwen4")]
impl Default for Qwen4MemoryInputs {
    fn default() -> Self {
        Self {
            requested_ctx: 2048,
            prefill_batch: 32,
            shard_file_bytes: Vec::new(),
            shard_hot_bytes: Vec::new(),
            active_weight_bytes: 0,
            tokenizer_bytes: 0,
            max_ram_bytes: None,
            gpu_backend_active: false,
            gpu_layers: GpuLayersMode::Off,
            speculative: false,
        }
    }
}

/// Exact planned CPU memory footprint for a Qwen4 hybrid model at a context /
/// prefill budget. All state/scratch/workspace numbers are derived from the
/// same `allocation_bytes` formulas used by the allocations themselves so a
/// synthetic allocation harness can assert equality.
#[cfg(feature = "qwen4")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MemoryPlan {
    pub requested_ctx: usize,
    pub planned_ctx: usize,
    pub ctx_reduced: bool,
    pub prefill_batch: usize,
    pub linear_layers: usize,
    pub full_layers: usize,
    pub ple_layers: usize,
    /// Gated DeltaNet recurrent state (`H_v * D_k * D_v * 4` per linear layer).
    pub gdn_recurrent_bytes: u64,
    /// Gated DeltaNet convolution history (`(K-1) * conv_dim * 4` per linear layer).
    pub gdn_conv_bytes: u64,
    /// Full-attention retained KV history (`max_seq * H_kv * D * 2 * 4` per full layer).
    pub qsa_kv_bytes: u64,
    /// Indexer completed-group + partial-tail state per full layer.
    pub qsa_indexer_bytes: u64,
    /// PLE token history + short-convolution state per PLE layer.
    pub ple_state_bytes: u64,
    /// Persistent state payload bytes excluding small owning-vector headers.
    pub state_payload_bytes: u64,
    /// Exact persistent state heap allocation (payload + owning containers).
    pub state_allocation_bytes: u64,
    /// Shared block workspaces reused across layers.
    pub workspace_bytes: u64,
    /// Batch residual/hyper-connection stream buffers.
    pub residual_stream_bytes: u64,
    /// `workspace_bytes + residual_stream_bytes` (total scratch).
    pub scratch_bytes: u64,
    pub tokenizer_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub active_weight_bytes: u64,
    pub shard_file_bytes: Vec<u64>,
    pub model_file_bytes: u64,
    pub shard_hot_bytes: Vec<u64>,
    pub shard_hot_page_bytes: Vec<u64>,
    pub hot_page_bytes: u64,
    pub total_memory_bytes: u64,
    pub budget_bytes: Option<u64>,
    pub fits_budget: bool,
    pub gpu_supported: bool,
    pub rollback_supported: bool,
    pub speculative_supported: bool,
    pub warnings: Vec<String>,
}

#[cfg(feature = "qwen4")]
fn qwen4_round_pages(bytes: u64, page: u64) -> Option<u64> {
    if bytes == 0 {
        Some(0)
    } else {
        bytes
            .checked_add(page - 1)
            .map(|v| (v / page) * page)
    }
}

#[cfg(feature = "qwen4")]
fn qwen4_runtime_overhead_bytes(cfg: &Qwen4Config) -> Result<u64, CoreError> {
    let vocab = cfg.n_vocab as u64;
    let logits = vocab
        .checked_mul(4)
        .ok_or_else(|| CoreError::Config("qwen4: logits buffer size overflow".into()))?;
    let sampling = vocab
        .checked_mul(12)
        .and_then(|v| v.checked_add(2048 * 4))
        .ok_or_else(|| CoreError::Config("qwen4: sampling scratch size overflow".into()))?;
    logits
        .checked_add(sampling)
        .and_then(|v| v.checked_add(2 * MIB))
        .ok_or_else(|| CoreError::Config("qwen4: runtime overhead overflow".into()))
}

/// Plan CPU memory for Qwen4 hybrid state/workspaces plus tokenizer, runtime,
/// active weights and per-shard mapped hot pages. Rejects GPU and speculative
/// execution paths explicitly; rollback is not implemented.
#[cfg(feature = "qwen4")]
pub fn plan_qwen4_memory(
    cfg: &Qwen4Config,
    inputs: &Qwen4MemoryInputs,
) -> Result<Qwen4MemoryPlan, CoreError> {
    use crate::kv_cache::Qwen4HybridState;
    use crate::qwen4_shapes;
    use crate::scratch::Qwen4Scratch;

    crate::engine::validate_qwen4_execution_path(
        inputs.gpu_backend_active,
        inputs.gpu_layers,
        inputs.speculative,
    )?;

    if inputs.shard_file_bytes.len() != inputs.shard_hot_bytes.len() {
        return Err(CoreError::Config(format!(
            "qwen4: shard_file_bytes len {} != shard_hot_bytes len {}",
            inputs.shard_file_bytes.len(),
            inputs.shard_hot_bytes.len()
        )));
    }
    let mut shard_hot_page_bytes = Vec::with_capacity(inputs.shard_hot_bytes.len());
    let mut hot_page_bytes = 0u64;
    let mut model_file_bytes = 0u64;
    for (i, (&file, &hot)) in inputs
        .shard_file_bytes
        .iter()
        .zip(inputs.shard_hot_bytes.iter())
        .enumerate()
    {
        if hot > file {
            return Err(CoreError::Config(format!(
                "qwen4: shard {i} hot bytes {hot} exceed shard file size {file}"
            )));
        }
        let rounded = qwen4_round_pages(hot, QWEN4_PAGE_BYTES)
            .ok_or_else(|| CoreError::Config("qwen4: hot page size overflow".into()))?;
        let max_page = qwen4_round_pages(file, QWEN4_PAGE_BYTES)
            .ok_or_else(|| CoreError::Config("qwen4: shard page size overflow".into()))?;
        if rounded > max_page {
            return Err(CoreError::Config(format!(
                "qwen4: shard {i} rounded hot pages {rounded} exceed mapped shard pages {max_page}"
            )));
        }
        shard_hot_page_bytes.push(rounded);
        hot_page_bytes = hot_page_bytes
            .checked_add(rounded)
            .ok_or_else(|| CoreError::Config("qwen4: total hot page size overflow".into()))?;
        model_file_bytes = model_file_bytes
            .checked_add(file)
            .ok_or_else(|| CoreError::Config("qwen4: model file size overflow".into()))?;
    }

    let requested_ctx = inputs.requested_ctx.max(1);
    let planned_ctx = requested_ctx.min(cfg.n_ctx_train);
    let ctx_reduced = planned_ctx < requested_ctx;
    let prefill_batch = qwen4_shapes::normalize_prefill_batch(inputs.prefill_batch);
    qwen4_shapes::validate_runtime_config(cfg, planned_ctx)?;

    let gdn = qwen4_shapes::gdn_shape(cfg);
    let qsa = qwen4_shapes::qsa_config(cfg, planned_ctx);
    let ple = qwen4_shapes::ple_shape(cfg);
    let linear_layers = cfg.recurrent_layers.iter().filter(|&&r| r).count();
    let full_layers = cfg.n_layers - linear_layers;
    let ple_layers = cfg.ple_layers.len();

    let u64_of = |v: usize, what: &str| -> Result<u64, CoreError> {
        u64::try_from(v).map_err(|_| CoreError::Config(format!("qwen4: {what} exceeds u64")))
    };
    let mul_u64 = |count: usize, per: usize, what: &str| -> Result<u64, CoreError> {
        (count as u64)
            .checked_mul(u64_of(per, what)?)
            .ok_or_else(|| CoreError::Config(format!("qwen4: {what} overflow")))
    };

    let gdn_recurrent_per = gdn.recurrent_len() * core::mem::size_of::<f32>();
    let gdn_conv_per = gdn.conv_state_len() * core::mem::size_of::<f32>();
    let gdn_recurrent_bytes = mul_u64(linear_layers, gdn_recurrent_per, "GDN recurrent state")?;
    let gdn_conv_bytes = mul_u64(linear_layers, gdn_conv_per, "GDN convolution state")?;
    let qsa_kv_bytes = mul_u64(full_layers, qsa.kv_cache_bytes(), "QSA KV state")?;
    let qsa_indexer_bytes = mul_u64(full_layers, qsa.indexer_state_bytes(), "QSA indexer state")?;
    let ple_state_bytes = mul_u64(
        ple_layers,
        rustllm_kernels::qwen4_ple::PleState::allocation_bytes_shape(ple),
        "PLE state",
    )?;
    let state_payload_bytes = gdn_recurrent_bytes
        .checked_add(gdn_conv_bytes)
        .and_then(|v| v.checked_add(qsa_kv_bytes))
        .and_then(|v| v.checked_add(qsa_indexer_bytes))
        .and_then(|v| v.checked_add(ple_state_bytes))
        .ok_or_else(|| CoreError::Config("qwen4: state payload overflow".into()))?;
    let state_payload_expected = u64_of(
        Qwen4HybridState::payload_bytes(cfg, planned_ctx)?,
        "state payload",
    )?;
    if state_payload_bytes != state_payload_expected {
        return Err(CoreError::Config("qwen4: state payload accounting mismatch".into()));
    }
    let state_allocation_bytes = u64_of(
        Qwen4HybridState::allocation_bytes(cfg, planned_ctx)?,
        "state allocation",
    )?;
    let workspace_bytes = u64_of(
        Qwen4Scratch::workspace_bytes(cfg, planned_ctx, prefill_batch)?,
        "workspace",
    )?;
    let residual_stream_bytes = u64_of(
        Qwen4Scratch::residual_stream_bytes(cfg, prefill_batch)?,
        "residual streams",
    )?;
    let scratch_bytes = u64_of(
        Qwen4Scratch::allocation_bytes(cfg, planned_ctx, prefill_batch)?,
        "scratch",
    )?;
    if scratch_bytes
        != workspace_bytes
            .checked_add(residual_stream_bytes)
            .ok_or_else(|| CoreError::Config("qwen4: scratch component overflow".into()))?
    {
        return Err(CoreError::Config(
            "qwen4: scratch allocation accounting mismatch".into(),
        ));
    }
    let runtime_overhead_bytes = qwen4_runtime_overhead_bytes(cfg)?;
    let total_memory_bytes = state_allocation_bytes
        .checked_add(scratch_bytes)
        .and_then(|v| v.checked_add(inputs.tokenizer_bytes))
        .and_then(|v| v.checked_add(runtime_overhead_bytes))
        .and_then(|v| v.checked_add(inputs.active_weight_bytes))
        .and_then(|v| v.checked_add(hot_page_bytes))
        .ok_or_else(|| CoreError::Config("qwen4: total memory size overflow".into()))?;
    let fits_budget = inputs
        .max_ram_bytes
        .is_none_or(|cap| total_memory_bytes <= cap);
    let mut warnings = Vec::new();
    if ctx_reduced {
        warnings.push(format!(
            "requested context {} exceeds training context {}; capped",
            requested_ctx, cfg.n_ctx_train
        ));
    }
    if !fits_budget {
        warnings.push(format!(
            "planned qwen4 memory {} bytes exceeds budget {} bytes",
            total_memory_bytes,
            inputs.max_ram_bytes.unwrap_or(0)
        ));
    }
    Ok(Qwen4MemoryPlan {
        requested_ctx,
        planned_ctx,
        ctx_reduced,
        prefill_batch,
        linear_layers,
        full_layers,
        ple_layers,
        gdn_recurrent_bytes,
        gdn_conv_bytes,
        qsa_kv_bytes,
        qsa_indexer_bytes,
        ple_state_bytes,
        state_payload_bytes,
        state_allocation_bytes,
        workspace_bytes,
        residual_stream_bytes,
        scratch_bytes,
        tokenizer_bytes: inputs.tokenizer_bytes,
        runtime_overhead_bytes,
        active_weight_bytes: inputs.active_weight_bytes,
        shard_file_bytes: inputs.shard_file_bytes.clone(),
        model_file_bytes,
        shard_hot_bytes: inputs.shard_hot_bytes.clone(),
        shard_hot_page_bytes,
        hot_page_bytes,
        total_memory_bytes,
        budget_bytes: inputs.max_ram_bytes,
        fits_budget,
        gpu_supported: false,
        rollback_supported: false,
        speculative_supported: false,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini_cfg() -> ModelConfig {
        ModelConfig {
            arch: crate::config::Architecture::Llama,
            n_vocab: 32,
            n_ctx_train: 128,
            n_embd: 16,
            n_layers: 4,
            n_ffn: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            q_dim: 32,
            kv_dim: 16,
            rope_dim: 8,
            rope_theta: 10_000.0,
            rope_freq_scale: 1.0,
            rope_attn_factor: 1.0,
            rope_yarn: None,
            rope_layout: rustllm_kernels::RopeLayout::Adjacent,
            rms_eps: 1e-5,
            has_qkv_bias: false,
            rope_freqs: None,
            n_expert: 0,
            n_expert_used: 0,
            n_expert_shared: 0,
            n_ff_exp: 32,
            n_ff_shexp: 32,
            moe_norm_topk: false,
            moe_gating: crate::config::MoeGating::Softmax,
            moe_weights_scale: 1.0,
            n_expert_groups: 0,
            n_group_used: 0,
        }
    }

    fn mini_inventory(cfg: &ModelConfig) -> Inventory {
        Inventory {
            total_tensor_bytes: 400 * MIB,
            base_raw_bytes: 80 * MIB,
            per_layer_raw_bytes: vec![80 * MIB; cfg.n_layers],
            packed_tensors: 4,
            packed_raw_bytes: 320 * MIB,
            packed_bytes: 330 * MIB,
            base_packed_raw_bytes: 0,
            base_packed_bytes: 0,
            per_layer_packed_raw_bytes: vec![80 * MIB; cfg.n_layers],
            per_layer_packed_bytes: vec![(330 * MIB) / 4; cfg.n_layers],
            moe: None,
        }
    }

    fn sys(avail_mib: u64) -> SystemMemory {
        SystemMemory {
            total_bytes: 4096 * MIB,
            available_bytes: avail_mib * MIB,
            source: "test",
        }
    }

    #[test]
    fn parses_meminfo_available_and_fallback() {
        let text = "MemTotal:       5725980 kB\nMemFree:         100000 kB\nBuffers:          1000 kB\nCached:          500000 kB\nMemAvailable:    1013416 kB\nSReclaimable:     2000 kB\n";
        let (total, avail) = parse_meminfo(text).unwrap();
        assert_eq!(total, 5_725_980 * 1024);
        assert_eq!(avail, 1_013_416 * 1024);
        let no_avail = "MemTotal: 1000 kB\nMemFree: 100 kB\nBuffers: 10 kB\nCached: 50 kB\nSReclaimable: 5 kB\n";
        let (_, avail2) = parse_meminfo(no_avail).unwrap();
        assert_eq!(avail2, 165 * 1024);
    }

    #[test]
    fn kv_cache_bytes_are_exact() {
        let cfg = mini_cfg();
        let vals = (cfg.n_layers * cfg.kv_dim) as u64;
        assert_eq!(
            kv_cache_bytes(&cfg, KvCacheDtype::F16, 64).unwrap(),
            64 * vals * 4
        );
        // mini_cfg head_dim=8 is not divisible by 32, so Q8_0 is unavailable.
        assert!(kv_cache_bytes(&cfg, KvCacheDtype::Q8_0, 64).is_none());
        let mut cfg32 = cfg.clone();
        cfg32.head_dim = 32;
        cfg32.rope_dim = 32;
        cfg32.q_dim = cfg32.n_head * 32;
        cfg32.kv_dim = cfg32.n_head_kv * 32;
        let vals32 = (cfg32.n_layers * cfg32.kv_dim) as u64;
        let q8 = kv_cache_bytes(&cfg32, KvCacheDtype::Q8_0, 64).unwrap();
        // K codes + K scales (2 groups of 32) + V Q8_0 blocks.
        let expected = 64 * vals32
            + 2 * cfg32.n_layers as u64 * cfg32.n_head_kv as u64 * 32 * 2
            + (64 * cfg32.n_layers as u64 * cfg32.n_head_kv as u64) * 34
            + 64 * cfg32.n_layers as u64 * cfg32.n_head_kv as u64 * 32 * 4;
        assert_eq!(q8, expected);
    }

    #[test]
    fn reserve_uses_fraction_or_minimum() {
        assert_eq!(safety_reserve_bytes(1000 * MIB, 0.15, 512 * MIB), 512 * MIB);
        assert_eq!(
            safety_reserve_bytes(8192 * MIB, 0.15, 512 * MIB),
            (8192.0 * 0.15 * MIB as f64).ceil() as u64
        );
        assert_eq!(safety_reserve_bytes(100 * MIB, 0.15, 512 * MIB), 100 * MIB);
    }

    #[test]
    fn planner_picks_repack_and_context_under_budget() {
        let cfg = mini_cfg();
        let inv = mini_inventory(&cfg);
        let budget = BudgetConfig {
            requested_ctx: 128,
            prefill_batch: 4,
            ..Default::default()
        };
        // Plenty of memory: in-memory repack, F16, full context.
        let plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        assert_eq!(plan.repack, PlannedRepack::InMemory);
        assert_eq!(plan.kv_dtype, KvCacheDtype::F16);
        assert_eq!(plan.planned_ctx, 128);
        assert!(plan.fits_cpu);
        // Sidecar valid takes precedence and lowers weights peak.
        let side = plan_inventory(&cfg, &inv, &budget, sys(4096), None, true, 330 * MIB);
        assert_eq!(side.repack, PlannedRepack::Sidecar);
        assert!(side.weights_peak_bytes < plan.weights_peak_bytes);
        // Tight memory: in-memory repack (400+330) cannot fit, zero-copy 400 does.
        let tight = plan_inventory(&cfg, &inv, &budget, sys(950), None, false, 0);
        // usable = 950 - 512 = 438 MiB, so 400 MiB raw + KV/scratch fits only reduced ctx.
        assert_eq!(tight.repack, PlannedRepack::Off);
        assert!(tight.fits_cpu);
        // Even tighter: Q8_0 KV selected or context reduced; force tiny budget.
        let very_tight = BudgetConfig {
            max_ram_bytes: Some(415 * MIB),
            ..budget.clone()
        };
        let p2 = plan_inventory(&cfg, &inv, &very_tight, sys(4096), None, false, 0);
        assert!(p2.planned_ctx <= 128);
        assert!(p2.fits_cpu);
    }

    #[test]
    fn planner_gpu_layer_projection_and_moe_budget() {
        let cfg = mini_cfg();
        let mut inv = mini_inventory(&cfg);
        inv.moe = Some(MoeInventory {
            experts_per_layer: 8,
            used_per_token: 2,
            expert_instances_total: 4 * 8,
            bytes_per_expert: 4 * MIB,
        });
        let budget = BudgetConfig {
            requested_ctx: 64,
            prefill_batch: 4,
            max_vram_bytes: Some(170 * MIB), // fits 2 layers (80 MiB weights + KV)
            gpu_layers: GpuLayersMode::Auto,
            ..Default::default()
        };
        let plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        assert!(plan.gpu_planned);
        assert_eq!(plan.gpu_layers_pinned, 2);
        assert_eq!(plan.gpu_weights_bytes, 160 * MIB);
        assert!(plan.gpu_kv_bytes > 0);
        assert!(plan.gpu_layer_bytes_total <= 170 * MIB);
        let moe = plan.moe.as_ref().unwrap();
        assert_eq!(moe.experts_per_layer, 8);
        assert_eq!(moe.experts_used_per_token, 2);
        assert!(moe.hot_cache_experts <= moe.expert_instances_total);
        assert_eq!(
            moe.hot_cache_bytes,
            moe.hot_cache_experts as u64 * moe.bytes_per_expert
        );
        // Fixed request too large is clamped with a warning.
        let budget_fixed = BudgetConfig {
            gpu_layers: GpuLayersMode::Fixed(4),
            ..budget
        };
        let p_fixed = plan_inventory(&cfg, &inv, &budget_fixed, sys(4096), None, false, 0);
        assert_eq!(p_fixed.gpu_layers_pinned, 2);
        assert!(p_fixed.warnings.iter().any(|w| w.contains("requested 4 GPU layers")));
    }

    #[test]
    fn cold_layer_selection_is_bounded() {
        assert_eq!(select_cold_layers(&[10, 10, 10], 30), vec![false, false, false]);
        assert_eq!(select_cold_layers(&[10, 10, 10], 25), vec![false, false, true]);
        assert_eq!(select_cold_layers(&[10, 10, 10], 20), vec![false, false, true]);
        assert_eq!(select_cold_layers(&[10, 10, 10], 0), vec![true, true, true]);
        assert_eq!(select_cold_layers(&[80, 20, 80], 100), vec![false, false, true]);
    }

    #[test]
    fn streaming_plan_accounts_working_set_and_rejects_too_tight_budget() {
        let cfg = mini_cfg();
        let inv = mini_inventory(&cfg);
        let budget = BudgetConfig {
            requested_ctx: 128,
            prefill_batch: 4,
            stream_weights: true,
            max_ram_bytes: Some(200 * MIB),
            ..Default::default()
        };
        let plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        assert_eq!(plan.repack, PlannedRepack::Stream);
        assert_eq!(plan.weights_peak_bytes, 160 * MIB);
        assert!(plan.fits_cpu);
        assert!(PlannedRepack::Stream.to_string().contains("cgroup"));
        // Explicit max-ram reserves working-set headroom (non-layer + active
        // layer + KV + scratch + overhead) before retaining hot file cache.
        assert_eq!(
            plan.stream_cache_bytes,
            plan.usable_cpu_budget_bytes - plan.planned_cpu_bytes
        );
        assert_eq!(plan.stream_cold_layers, 4, "200 MiB leaves no room for layer cache");
        // A larger explicit cap keeps a bounded prefix of layers hot.
        let roomy = BudgetConfig {
            max_ram_bytes: Some(450 * MIB),
            ..budget.clone()
        };
        let p_roomy = plan_inventory(&cfg, &inv, &roomy, sys(4096), None, false, 0);
        assert_eq!(
            p_roomy.stream_cache_bytes,
            p_roomy.usable_cpu_budget_bytes - p_roomy.planned_cpu_bytes
        );
        assert!(
            p_roomy.stream_cold_layers > 0
                && p_roomy.stream_cold_layers < cfg.n_layers,
            "expected a bounded mixed cold subset, got {}",
            p_roomy.stream_cold_layers
        );
        // Without explicit max-ram the adaptive cache is disabled/unchanged.
        let stream_no_cap = BudgetConfig {
            max_ram_bytes: None,
            ..budget.clone()
        };
        let p_no_cap = plan_inventory(&cfg, &inv, &stream_no_cap, sys(4096), None, false, 0);
        assert_eq!(p_no_cap.stream_cache_bytes, 0);
        assert_eq!(p_no_cap.stream_cold_layers, 0);
        // Inevitable KV + scratch + overhead + working set can still exceed an
        // explicit budget and must be rejected.
        let tiny = BudgetConfig {
            max_ram_bytes: Some(150 * MIB),
            ..budget
        };
        let rejected = plan_inventory(&cfg, &inv, &tiny, sys(4096), None, false, 0);
        assert!(!rejected.fits_cpu);
        // Defaults remain non-streaming and the old planner choice is intact.
        let default = plan_inventory(&cfg, &inv, &BudgetConfig::default(), sys(4096), None, false, 0);
        assert_ne!(default.repack, PlannedRepack::Stream);
    }

    #[test]
    fn draft_plan_recomputes_stream_cache_and_cold_layers() {
        let cfg = mini_cfg();
        let inv = mini_inventory(&cfg);
        let budget = BudgetConfig {
            requested_ctx: 128,
            prefill_batch: 4,
            stream_weights: true,
            max_ram_bytes: Some(450 * MIB),
            ..Default::default()
        };
        let mut plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        let target_cache = plan.stream_cache_bytes;
        let target_cold = plan.stream_cold_layers;
        assert!(target_cold > 0);
        apply_draft_plan(&inv, &cfg, &inv, &budget, &mut plan).unwrap();
        assert!(plan.fits_cpu);
        assert!(plan.stream_cache_bytes < target_cache);
        assert_eq!(
            plan.stream_cache_bytes,
            plan.usable_cpu_budget_bytes - plan.planned_cpu_bytes
        );
        let expected_cold = select_cold_layers(&inv.per_layer_raw_bytes, plan.stream_cache_bytes)
            .iter()
            .filter(|&&c| c)
            .count();
        assert!(expected_cold > target_cold);
        assert_eq!(plan.stream_cold_layers, expected_cold);

        // A tight combined budget clears both stale cache and cold-layer state.
        let tight_budget = BudgetConfig {
            max_ram_bytes: Some(300 * MIB),
            ..budget
        };
        let mut tight = plan_inventory(&cfg, &inv, &tight_budget, sys(4096), None, false, 0);
        assert!(tight.fits_cpu && tight.stream_cold_layers > 0);
        apply_draft_plan(&inv, &cfg, &inv, &tight_budget, &mut tight).unwrap();
        assert!(!tight.fits_cpu);
        assert_eq!(tight.stream_cache_bytes, 0);
        assert_eq!(tight.stream_cold_layers, 0);
    }

    #[test]
    fn moe_stream_plan_uses_explicit_headroom_and_recomputes_with_draft() {
        let mut cfg = mini_cfg();
        cfg.n_expert = 2;
        cfg.n_expert_used = 1;
        let mut inv = mini_inventory(&cfg);
        inv.moe = Some(MoeInventory {
            experts_per_layer: 2,
            used_per_token: 1,
            expert_instances_total: 8,
            bytes_per_expert: 4 * MIB,
        });
        let budget = BudgetConfig {
            requested_ctx: 128,
            prefill_batch: 4,
            stream_weights: true,
            max_ram_bytes: Some(450 * MIB),
            ..Default::default()
        };
        let mut plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        assert_eq!(plan.repack, PlannedRepack::Stream);
        assert!(plan.fits_cpu);
        // The retained layer budget is exactly the explicit-budget headroom
        // left after working set, KV, scratch, and overhead: planned CPU peak
        // plus retained file cache stays within usable budget.
        assert!(plan.stream_cache_bytes > 0);
        assert_eq!(
            plan.planned_cpu_bytes + plan.stream_cache_bytes,
            plan.usable_cpu_budget_bytes
        );
        let cold = select_cold_layers(&inv.per_layer_raw_bytes, plan.stream_cache_bytes);
        let expected_cold = cold.iter().filter(|&&c| c).count();
        assert_eq!(plan.stream_cold_layers, expected_cold);
        assert!(expected_cold > 0 && expected_cold < cfg.n_layers);
        assert!(!cold[0], "early whole layer should stay hot");
        assert!(cold[cfg.n_layers - 1], "late layer should be evicted");
        let hot_bytes: u64 = inv
            .per_layer_raw_bytes
            .iter()
            .zip(cold.iter())
            .filter(|(_, is_cold)| !**is_cold)
            .map(|(&bytes, _)| bytes)
            .sum();
        assert!(
            hot_bytes <= plan.stream_cache_bytes,
            "retained whole layers must fit within explicit-budget headroom"
        );
        // Streaming keeps the MoE heap hot-expert cache disabled even though
        // the planner now grants file-cache retention to MoE layers.
        let moe = plan.moe.as_ref().unwrap();
        assert_eq!(moe.hot_cache_experts, 0);
        assert_eq!(moe.hot_cache_bytes, 0);

        // Without an explicit max-ram cap, MoE adaptive retention stays off.
        let no_cap = BudgetConfig {
            max_ram_bytes: None,
            ..budget.clone()
        };
        let p_no_cap = plan_inventory(&cfg, &inv, &no_cap, sys(4096), None, false, 0);
        assert_eq!(p_no_cap.stream_cache_bytes, 0);
        assert_eq!(p_no_cap.stream_cold_layers, 0);

        // A draft model consumes explicit-budget headroom and recalculates
        // the MoE hot-layer selection from the remaining budget.
        let target_cache = plan.stream_cache_bytes;
        let target_cold = plan.stream_cold_layers;
        apply_draft_plan(&inv, &cfg, &inv, &budget, &mut plan).unwrap();
        assert!(plan.fits_cpu);
        assert!(plan.stream_cache_bytes < target_cache);
        assert_eq!(
            plan.planned_cpu_bytes + plan.stream_cache_bytes,
            plan.usable_cpu_budget_bytes
        );
        let expected_cold = select_cold_layers(&inv.per_layer_raw_bytes, plan.stream_cache_bytes)
            .iter()
            .filter(|&&c| c)
            .count();
        assert!(expected_cold > target_cold);
        assert_eq!(plan.stream_cold_layers, expected_cold);
    }

    #[test]
    fn streaming_plan_ignores_active_gpu_and_keeps_cpu_footprint() {
        let cfg = mini_cfg();
        let inv = mini_inventory(&cfg);
        let budget = BudgetConfig {
            requested_ctx: 128,
            prefill_batch: 4,
            stream_weights: true,
            max_ram_bytes: Some(200 * MIB),
            gpu_backend_active: true,
            gpu_free_vram_bytes: Some(1024 * MIB),
            max_vram_bytes: Some(512 * MIB),
            gpu_layers: GpuLayersMode::Fixed(4),
            ..Default::default()
        };
        let plan = plan_inventory(&cfg, &inv, &budget, sys(4096), None, false, 0);
        assert_eq!(plan.repack, PlannedRepack::Stream);
        assert!(!plan.gpu_planned);
        assert!(!plan.gpu_backend_active);
        assert_eq!(plan.gpu_usable_vram_bytes, 0);
        assert!(plan.gpu_available_vram_bytes.is_none());
        assert_eq!(plan.gpu_layers_pinned, 0);
        assert_eq!(plan.gpu_weights_bytes, 0);
        assert_eq!(plan.gpu_kv_bytes, 0);
        assert_eq!(plan.gpu_layer_bytes_total, 0);
        // All layers remain in the CPU streaming working set (base 80 + max
        // layer 80 MiB); an offloaded-layer bug would shrink this to 80 MiB.
        assert_eq!(plan.weights_peak_bytes, 160 * MIB);
        assert!(plan.fits_cpu);
    }

    #[test]
    fn gpu_layers_mode_parsing() {
        assert_eq!("auto".parse::<GpuLayersMode>().unwrap(), GpuLayersMode::Auto);
        assert_eq!("off".parse::<GpuLayersMode>().unwrap(), GpuLayersMode::Off);
        assert_eq!("6".parse::<GpuLayersMode>().unwrap(), GpuLayersMode::Fixed(6));
        assert!("bogus".parse::<GpuLayersMode>().is_err());
    }
}
