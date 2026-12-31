use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::gguf::GgufFile;
use rustllm_kernels::quant::*;
use rustllm_kernels::{self as kernels, scalar, ComputeContext};

/// Storage format of the KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheDtype {
    /// IEEE binary16 (default; best accuracy/size trade-off).
    F16,
    /// Int8 KV cache (~3.8x smaller than FP32): K uses symmetric per-channel
    /// scaling in groups of 32 tokens (robust to high-magnitude outlier
    /// channels), V uses per-token GGML Q8_0-style 32-value blocks.
    Q8_0,
}

impl std::str::FromStr for KvCacheDtype {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            other => Err(format!("unknown KV cache type `{other}` (use f16 or q8_0)")),
        }
    }
}

/// Number of token positions sharing one per-channel K quantization scale.
/// K is quantized independently per head_dim channel over each 32-token group,
/// which isolates high-magnitude outlier channels that ruin per-token block
/// quantization on models such as Qwen2.5.
pub const KV_K_GROUP: usize = 32;
/// Number of recent f32 K vectors retained per head for exact Q8_0 rollback.
pub const KV_ROLLBACK_RING: usize = 64;

enum KvStore {
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Q8_0 {
        /// K int8 codes, layout `[layer][kv_head][pos][dim]`.
        k_q: Vec<i8>,
        /// Per-channel f16 K scales, layout `[layer][kv_head][group][dim]`.
        k_scale: Vec<u16>,
        /// Per-token V Q8_0 blocks, layout `[layer][kv_head][pos][block]`.
        v: Vec<BlockQ8_0>,
        /// Recent f32 K vectors ring `[layer][kv_head][slot][dim]` used to
        /// recompute exact per-channel scales/codes after KV rollback.
        k_f32: Vec<f32>,
    },
}

/// Pre-allocated paged-by-head KV cache. Memory is reserved up front for the
/// full context (`n_layers * n_kv_heads * max_seq * head_dim` per K/V), so
/// appends never allocate. Layout is `[layer][kv_head][pos][dim]`, which makes
/// the positions of one KV head contiguous for fast attention and GQA sharing.
pub struct KvCache {
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq: usize,
    dtype: KvCacheDtype,
    /// Q8_0 blocks per head vector for V (`head_dim / 32`).
    blocks_per_head: usize,
    /// Number of 32-token groups allocated for per-channel K scales.
    k_groups: usize,
    /// Number of f32 K rollback ring slots per head (`min(max_seq, 64)`).
    ring_len: usize,
    /// Logical number of token positions currently stored (updated by append
    /// and truncate; used for exact Q8_0 rollback metadata cleanup).
    len: usize,
    store: KvStore,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize, max_seq: usize, dtype: KvCacheDtype) -> Result<Self, CoreError> {
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || max_seq == 0 {
            return Err(CoreError::Config("KV cache dimensions must be non-zero".into()));
        }
        let blocks_per_head = head_dim / QK8_0;
        if dtype == KvCacheDtype::Q8_0 && !head_dim.is_multiple_of(QK8_0) {
            return Err(CoreError::Config(format!(
                "Q8_0 KV cache requires head_dim to be a multiple of 32 (got {head_dim})"
            )));
        }
        let heads = n_layers
            .checked_mul(n_kv_heads)
            .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
        let k_groups = max_seq.div_ceil(KV_K_GROUP);
        let ring_len = max_seq.min(KV_ROLLBACK_RING);
        let store = match dtype {
            KvCacheDtype::F16 => {
                let n = heads
                    .checked_mul(max_seq)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
                let what = format!("F16 KV cache ({n} values each for K/V)");
                KvStore::F16 {
                    k: crate::error::zeroed_vec(n, &what)?,
                    v: crate::error::zeroed_vec(n, &what)?,
                }
            }
            KvCacheDtype::Q8_0 => {
                let n_k = heads
                    .checked_mul(max_seq)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
                let n_scale = heads
                    .checked_mul(k_groups)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
                let n_v = heads
                    .checked_mul(max_seq)
                    .and_then(|v| v.checked_mul(blocks_per_head))
                    .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
                let n_ring = heads
                    .checked_mul(ring_len)
                    .and_then(|v| v.checked_mul(head_dim))
                    .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
                KvStore::Q8_0 {
                    k_q: crate::error::zeroed_vec(n_k, "Q8_0 KV cache K codes")?,
                    k_scale: crate::error::zeroed_vec(
                        n_scale,
                        "Q8_0 KV cache per-channel K scales",
                    )?,
                    v: crate::error::zeroed_vec(n_v, "Q8_0 KV cache V blocks")?,
                    k_f32: crate::error::zeroed_vec(n_ring, "Q8_0 KV rollback ring")?,
                }
            }
        };
        Ok(Self {
            n_layers,
            n_kv_heads,
            head_dim,
            max_seq,
            dtype,
            blocks_per_head,
            k_groups,
            ring_len,
            len: 0,
            store,
        })
    }

    pub fn for_config(cfg: &ModelConfig, max_seq: usize, dtype: KvCacheDtype) -> Result<Self, CoreError> {
        Self::new(cfg.n_layers, cfg.n_head_kv, cfg.head_dim, max_seq, dtype)
    }

    #[inline]
    pub fn dtype(&self) -> KvCacheDtype {
        self.dtype
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn bytes(&self) -> usize {
        match &self.store {
            KvStore::F16 { k, v } => (k.len() + v.len()) * core::mem::size_of::<u16>(),
            KvStore::Q8_0 { k_q, k_scale, v, k_f32 } => {
                k_q.len() * core::mem::size_of::<i8>()
                    + k_scale.len() * core::mem::size_of::<u16>()
                    + v.len() * core::mem::size_of::<BlockQ8_0>()
                    + k_f32.len() * core::mem::size_of::<f32>()
            }
        }
    }

    #[inline]
    fn f16_index(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.max_seq + pos) * self.head_dim
    }

    #[inline]
    fn q8_v_index(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.max_seq + pos) * self.blocks_per_head
    }

    #[inline]
    fn k_scale_index(&self, layer: usize, kv_head: usize, group: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.k_groups + group) * self.head_dim
    }

    #[inline]
    fn k_q_index(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.max_seq + pos) * self.head_dim
    }

    #[inline]
    fn ring_index(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_head) * self.ring_len
            + (pos % self.ring_len))
            * self.head_dim
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Logical reset (new sequence restarts at position 0; stale values are
    /// overwritten by subsequent appends).
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Append one head vector for K and V at absolute position `pos`.
    pub fn append(
        &mut self,
        layer: usize,
        kv_head: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), CoreError> {
        if layer >= self.n_layers || kv_head >= self.n_kv_heads {
            return Err(CoreError::Format(format!(
                "KV append out of range: layer {layer}, kv_head {kv_head}"
            )));
        }
        if pos >= self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: pos,
                requested: 1,
                capacity: self.max_seq,
            });
        }
        if k.len() != self.head_dim || v.len() != self.head_dim {
            return Err(CoreError::Format(format!(
                "KV append vector length {} / {} != head_dim {}",
                k.len(),
                v.len(),
                self.head_dim
            )));
        }
        let f16_base = self.f16_index(layer, kv_head, pos);
        let q8_v_base = self.q8_v_index(layer, kv_head, pos);
        let k_q_base = self.k_q_index(layer, kv_head, pos);
        let group = pos / KV_K_GROUP;
        let slot = pos % KV_K_GROUP;
        let k_scale_base = self.k_scale_index(layer, kv_head, group);
        let hd = self.head_dim;
        let group_pos_base = self.k_q_index(layer, kv_head, group * KV_K_GROUP);
        let ring_base = self.ring_index(layer, kv_head, pos);
        match &mut self.store {
            KvStore::F16 { k: kb, v: vb } => {
                let base = f16_base;
                for j in 0..hd {
                    kb[base + j] = f32_to_f16(k[j]);
                    vb[base + j] = f32_to_f16(v[j]);
                }
            }
            KvStore::Q8_0 { k_q, k_scale, v: vb, k_f32 } => {
                for j in 0..hd {
                    k_f32[ring_base + j] = k[j];
                }
                // Per-channel symmetric int8 quantization of K over this
                // 32-token group. Growing a channel's scale rescales only the
                // previously stored codes in the current group.
                for j in 0..hd {
                    let val = k[j];
                    let abs = val.abs();
                    let old_d = f16_to_f32(k_scale[k_scale_base + j]);
                    if old_d == 0.0 {
                        if abs == 0.0 {
                            k_q[k_q_base + j] = 0;
                            continue;
                        }
                        let nd = f32_to_f16(abs / 127.0);
                        let ndf = f16_to_f32(nd);
                        if ndf == 0.0 {
                            k_q[k_q_base + j] = 0;
                            continue;
                        }
                        k_scale[k_scale_base + j] = nd;
                        k_q[k_q_base + j] =
                            (val / ndf).round().clamp(-127.0, 127.0) as i8;
                    } else if abs > old_d * 127.0 {
                        let cand = (abs / 127.0).max(old_d);
                        let nd = f32_to_f16(cand);
                        let ndf = f16_to_f32(nd);
                        if ndf <= old_d {
                            k_q[k_q_base + j] =
                                (val / old_d).round().clamp(-127.0, 127.0) as i8;
                        } else {
                            let ratio = old_d / ndf;
                            for s in 0..slot {
                                let idx = group_pos_base + s * hd + j;
                                let old_q = k_q[idx] as f32;
                                k_q[idx] = (old_q * ratio).round().clamp(-127.0, 127.0) as i8;
                            }
                            k_scale[k_scale_base + j] = nd;
                            k_q[k_q_base + j] =
                                (val / ndf).round().clamp(-127.0, 127.0) as i8;
                        }
                    } else {
                        k_q[k_q_base + j] =
                            (val / old_d).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                let bph = self.blocks_per_head;
                scalar::quantize_row_q8_0(v, &mut vb[q8_v_base..q8_v_base + bph]);
            }
        }
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
        Ok(())
    }

    /// Zero-allocation logical rollback to `new_len` positions. F16 caches
    /// simply advance the logical length (later appends overwrite stale
    /// slots). Q8_0 caches also clear/rewrite per-channel K group scales so
    /// online scale growth beyond `new_len` cannot leak into future tokens;
    /// the current partial 32-token group is recomputed exactly from the
    /// recent f32 K rollback ring (rollback horizon: recent 64 positions,
    /// sufficient for speculative windows K <= 31 across group boundaries).
    pub fn truncate(&mut self, new_len: usize) -> Result<(), CoreError> {
        if new_len > self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: new_len,
                requested: 0,
                capacity: self.max_seq,
            });
        }
        if new_len > self.len {
            return Err(CoreError::Format(format!(
                "KV truncate to {new_len} beyond current length {}",
                self.len
            )));
        }
        if new_len == self.len {
            return Ok(());
        }
        match &mut self.store {
            KvStore::F16 { .. } => {
                self.len = new_len;
                Ok(())
            }
            KvStore::Q8_0 { k_q, k_scale, v: _, k_f32 } => {
                let old_len = self.len;
                let hd = self.head_dim;
                let n_heads = self.n_kv_heads;
                let n_layers = self.n_layers;
                let max_seq = self.max_seq;
                let k_groups = self.k_groups;
                let ring_len = self.ring_len;
                let old_groups = old_len.div_ceil(KV_K_GROUP);
                let _new_groups = new_len.div_ceil(KV_K_GROUP);
                let partial = new_len % KV_K_GROUP;
                let g_new = new_len / KV_K_GROUP;
                if partial != 0 {
                    let group_start = g_new * KV_K_GROUP;
                    if old_len > group_start + ring_len {
                        return Err(CoreError::Format(format!(
                            "Q8_0 KV rollback to {new_len} exceeds exact ring horizon (current {old_len})"
                        )));
                    }
                    for layer in 0..n_layers {
                        for head in 0..n_heads {
                            let sc_base = ((layer * n_heads + head) * k_groups + g_new) * hd;
                            let q_base = ((layer * n_heads + head) * max_seq + group_start) * hd;
                            for sc in k_scale[sc_base..sc_base + hd].iter_mut() {
                                *sc = 0;
                            }
                            let slots = new_len - group_start;
                            for slot in 0..slots {
                                let pos = group_start + slot;
                                let ring_base = ((layer * n_heads + head) * ring_len
                                    + (pos % ring_len))
                                    * hd;
                                for j in 0..hd {
                                    let val = k_f32[ring_base + j];
                                    let abs = val.abs();
                                    let old_d = f16_to_f32(k_scale[sc_base + j]);
                                    let q_idx = q_base + slot * hd + j;
                                    if old_d == 0.0 {
                                        if abs == 0.0 {
                                            k_q[q_idx] = 0;
                                            continue;
                                        }
                                        let nd = f32_to_f16(abs / 127.0);
                                        let ndf = f16_to_f32(nd);
                                        if ndf == 0.0 {
                                            k_q[q_idx] = 0;
                                            continue;
                                        }
                                        k_scale[sc_base + j] = nd;
                                        k_q[q_idx] =
                                            (val / ndf).round().clamp(-127.0, 127.0) as i8;
                                    } else if abs > old_d * 127.0 {
                                        let cand = (abs / 127.0).max(old_d);
                                        let nd = f32_to_f16(cand);
                                        let ndf = f16_to_f32(nd);
                                        if ndf <= old_d {
                                            k_q[q_idx] =
                                                (val / old_d).round().clamp(-127.0, 127.0) as i8;
                                        } else {
                                            let ratio = old_d / ndf;
                                            for s in 0..slot {
                                                let idx = q_base + s * hd + j;
                                                let old_q = k_q[idx] as f32;
                                                k_q[idx] = (old_q * ratio)
                                                    .round()
                                                    .clamp(-127.0, 127.0)
                                                    as i8;
                                            }
                                            k_scale[sc_base + j] = nd;
                                            k_q[q_idx] =
                                                (val / ndf).round().clamp(-127.0, 127.0) as i8;
                                        }
                                    } else {
                                        k_q[q_idx] =
                                            (val / old_d).round().clamp(-127.0, 127.0) as i8;
                                    }
                                }
                            }
                        }
                    }
                }
                let clear_from = if partial != 0 { g_new + 1 } else { g_new };
                if clear_from < old_groups {
                    // Clear scale rows for groups written by the truncated
                    // tail (g_new was already recomputed above when partial
                    // != 0; when group-aligned it is future/unused).
                    for layer in 0..n_layers {
                        for head in 0..n_heads {
                            for group in clear_from..old_groups {
                                let sc_base =
                                    ((layer * n_heads + head) * k_groups + group) * hd;
                                for sc in k_scale[sc_base..sc_base + hd].iter_mut() {
                                    *sc = 0;
                                }
                            }
                        }
                    }
                }
                self.len = new_len;
                Ok(())
            }
        }
    }

    /// Recompute dequantized Q8_0 K for positions `active_start..prefix_len`
    /// exactly as the online per-channel per-group quantizer saw them after
    /// appending the prefix ending at `prefix_len` (used by speculative batch
    /// verification so future draft tokens cannot alter earlier K scales).
    /// Writes into `k_out[active_start*hd..prefix_len*hd]`.
    pub fn dequantize_k_prefix_q8(
        &self,
        layer: usize,
        kv_head: usize,
        active_start: usize,
        prefix_len: usize,
        k_out: &mut [f32],
    ) -> Result<(), CoreError> {
        let hd = self.head_dim;
        if layer >= self.n_layers || kv_head >= self.n_kv_heads {
            return Err(CoreError::Format("KV prefix read out of range".into()));
        }
        if prefix_len > self.max_seq || prefix_len > self.len || active_start > prefix_len {
            return Err(CoreError::ContextOverflow {
                used: prefix_len,
                requested: 0,
                capacity: self.max_seq,
            });
        }
        if k_out.len() < prefix_len * hd {
            return Err(CoreError::Format("KV prefix scratch too small".into()));
        }
        let KvStore::Q8_0 { k_f32, .. } = &self.store else {
            return Ok(());
        };
        if self.len > active_start + self.ring_len {
            return Err(CoreError::Format(format!(
                "Q8_0 prefix dequant horizon exceeded (len {} active_start {} ring {})",
                self.len, active_start, self.ring_len
            )));
        }
        let ring_len = self.ring_len;
        let n_heads = self.n_kv_heads;
        let g_start = active_start / KV_K_GROUP;
        let g_end = prefix_len.div_ceil(KV_K_GROUP);
        let mut codes = [0i8; KV_K_GROUP];
        for g in g_start..g_end {
            let group_start = g * KV_K_GROUP;
            let group_len = (prefix_len - group_start).min(KV_K_GROUP);
            for j in 0..hd {
                for c in codes[..group_len].iter_mut() {
                    *c = 0;
                }
                let mut scale = 0.0f32;
                for slot in 0..group_len {
                    let pos = group_start + slot;
                    let ring_base =
                        ((layer * n_heads + kv_head) * ring_len + (pos % ring_len)) * hd;
                    let val = k_f32[ring_base + j];
                    let abs = val.abs();
                    if scale == 0.0 {
                        if abs == 0.0 {
                            codes[slot] = 0;
                        } else {
                            let nd = f32_to_f16(abs / 127.0);
                            let ndf = f16_to_f32(nd);
                            if ndf == 0.0 {
                                codes[slot] = 0;
                            } else {
                                scale = ndf;
                                codes[slot] =
                                    (val / ndf).round().clamp(-127.0, 127.0) as i8;
                            }
                        }
                    } else if abs > scale * 127.0 {
                        let cand = (abs / 127.0).max(scale);
                        let nd = f32_to_f16(cand);
                        let ndf = f16_to_f32(nd);
                        if ndf <= scale {
                            codes[slot] =
                                (val / scale).round().clamp(-127.0, 127.0) as i8;
                        } else {
                            let ratio = scale / ndf;
                            for s in 0..slot {
                                let old_q = codes[s] as f32;
                                codes[s] = (old_q * ratio).round().clamp(-127.0, 127.0) as i8;
                            }
                            scale = ndf;
                            codes[slot] = (val / ndf).round().clamp(-127.0, 127.0) as i8;
                        }
                    } else {
                        codes[slot] = (val / scale).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                for slot in 0..group_len {
                    let pos = group_start + slot;
                    k_out[pos * hd + j] = codes[slot] as f32 * scale;
                }
            }
        }
        Ok(())
    }

    /// Dequantize positions `0..len` of one KV head into two contiguous f32
    /// scratch buffers. Both outputs must have length `len * head_dim`.
    pub fn dequantize_head(
        &self,
        ctx: &ComputeContext,
        layer: usize,
        kv_head: usize,
        len: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), CoreError> {
        if layer >= self.n_layers || kv_head >= self.n_kv_heads {
            return Err(CoreError::Format(format!(
                "KV read out of range: layer {layer}, kv_head {kv_head}"
            )));
        }
        if len > self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: 0,
                requested: len,
                capacity: self.max_seq,
            });
        }
        let need = len * self.head_dim;
        if k_out.len() < need || v_out.len() < need {
            return Err(CoreError::Format(format!(
                "KV scratch too small: need {need}, got {} / {}",
                k_out.len(),
                v_out.len()
            )));
        }
        match &self.store {
            KvStore::F16 { k, v } => {
                let base = self.f16_index(layer, kv_head, 0);
                let k_src = &k[base..base + need];
                let v_src = &v[base..base + need];
                let threads = ctx.threads();
                let hd = self.head_dim;
                // Below this size the pool barrier costs more than the saved
                // conversion work; larger long-context reads split positions
                // into contiguous per-thread chunks (no extra scratch).
                const PAR_MIN_VALUES: usize = 32 * 1024;
                if threads <= 1 || need < PAR_MIN_VALUES {
                    kernels::dequantize_f16_slice(ctx, k_src, &mut k_out[..need]);
                    kernels::dequantize_f16_slice(ctx, v_src, &mut v_out[..need]);
                } else {
                    let chunks = threads.min(len);
                    let kd = k_out.as_mut_ptr() as usize;
                    let vd = v_out.as_mut_ptr() as usize;
                    ctx.parallel_for_limited(chunks, threads, |_, task| {
                        let t0 = len * task / chunks;
                        let t1 = len * (task + 1) / chunks;
                        let off = t0 * hd;
                        let n = (t1 - t0) * hd;
                        // SAFETY: each task owns a disjoint position range in
                        // both checked output slices. The pool joins all tasks
                        // before either exclusive borrow can be reused.
                        let (ko, vo) = unsafe {
                            (
                                core::slice::from_raw_parts_mut((kd as *mut f32).add(off), n),
                                core::slice::from_raw_parts_mut((vd as *mut f32).add(off), n),
                            )
                        };
                        kernels::dequantize_f16_slice(ctx, &k_src[off..off + n], ko);
                        kernels::dequantize_f16_slice(ctx, &v_src[off..off + n], vo);
                    });
                }
            }
            KvStore::Q8_0 {
                k_q,
                k_scale,
                v,
                k_f32: _,
            } => {
                // Dequantize per-channel K group by group (scale hoisted per
                // channel), writing token-major output for attention.
                let hd = self.head_dim;
                let k_base = self.k_q_index(layer, kv_head, 0);
                let sc_head = (layer * self.n_kv_heads + kv_head) * self.k_groups * hd;
                let ng = len.div_ceil(KV_K_GROUP);
                for g in 0..ng {
                    let t0 = g * KV_K_GROUP;
                    let slots = (len - t0).min(KV_K_GROUP);
                    let sc = &k_scale[sc_head + g * hd..sc_head + (g + 1) * hd];
                    let qg = &k_q[k_base + t0 * hd..k_base + (t0 + slots) * hd];
                    for j in 0..hd {
                        let s = f16_to_f32(sc[j]);
                        for t in 0..slots {
                            k_out[(t0 + t) * hd + j] = qg[t * hd + j] as f32 * s;
                        }
                    }
                }
                let v_base = self.q8_v_index(layer, kv_head, 0);
                let nb = len * self.blocks_per_head;
                kernels::dequantize_q8_0_slice(ctx, &v[v_base..v_base + nb], &mut v_out[..need]);
            }
        }
        Ok(())
    }
}

/// Shared helper for callers that only have the GGUF model at hand.
pub fn kv_cache_for_gguf(gguf: &GgufFile, max_seq: usize, dtype: KvCacheDtype) -> Result<KvCache, CoreError> {
    let cfg = ModelConfig::from_gguf(gguf)?;
    KvCache::for_config(&cfg, max_seq, dtype)
}

// ---------------------------------------------------------------------------
// Qwen4 hybrid per-layer sequence state (Q11, opt-in `qwen4` feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "qwen4")]
use crate::config::Qwen4Config;
#[cfg(feature = "qwen4")]
use crate::qwen4_shapes;
#[cfg(feature = "qwen4")]
use rustllm_kernels::gdn::GdnBlockState;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_ple::PleState;
#[cfg(feature = "qwen4")]
use rustllm_kernels::qwen4_qsa::QsaBlockState;

/// Persistent state for one Qwen4 decoder layer: Gated DeltaNet recurrent +
/// convolution state for linear layers, or QSA KV + indexer state for
/// full-attention layers. MoE and hyper-connection layers hold no persistent
/// sequence state beyond activations/scratch.
#[cfg(feature = "qwen4")]
pub enum Qwen4LayerState {
    Linear(GdnBlockState),
    Full(QsaBlockState),
}

#[cfg(feature = "qwen4")]
impl Qwen4LayerState {
    pub fn is_linear(&self) -> bool {
        matches!(self, Self::Linear(_))
    }

    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }

    pub fn state_bytes(&self) -> usize {
        match self {
            Self::Linear(s) => s.state_bytes(),
            Self::Full(s) => s.state_bytes(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Linear(s) => s.reset(),
            Self::Full(s) => s.reset(),
        }
    }
}

/// Complete per-layer Qwen4 sequence state for one independent session:
/// 30 linear-state slots, 10 full-attention KV/index slots and PLE state per
/// PLE layer (pinned Qwen4-35B-A3B layout). Allocate once and reset/reuse in
/// place; there are no per-token allocations in the state manager.
#[cfg(feature = "qwen4")]
pub struct Qwen4HybridState {
    max_seq: usize,
    position: usize,
    layer_states: Vec<Qwen4LayerState>,
    /// GGUF layer indices of PLE layers, parallel to `ple_states`.
    ple_layers: Vec<u32>,
    ple_states: Vec<PleState>,
}

#[cfg(feature = "qwen4")]
impl Qwen4HybridState {
    /// Allocate all per-layer state for `max_seq` positions. `max_seq` must be
    /// in `1..=config.n_ctx_train`.
    pub fn new(config: &Qwen4Config, max_seq: usize) -> Result<Self, CoreError> {
        qwen4_shapes::validate_runtime_config(config, max_seq)?;
        let gdn_shape = qwen4_shapes::gdn_shape(config);
        let qsa_cfg = qwen4_shapes::qsa_config(config, max_seq);
        let ple_shape = qwen4_shapes::ple_shape(config);
        let mut layer_states = Vec::with_capacity(config.n_layers);
        for &recurrent in &config.recurrent_layers {
            if recurrent {
                layer_states.push(Qwen4LayerState::Linear(GdnBlockState::new(gdn_shape)));
            } else {
                layer_states.push(Qwen4LayerState::Full(QsaBlockState::new(qsa_cfg)));
            }
        }
        let mut ple_layers = Vec::with_capacity(config.ple_layers.len());
        let mut ple_states = Vec::with_capacity(config.ple_layers.len());
        for &layer in &config.ple_layers {
            ple_layers.push(layer as u32);
            ple_states.push(PleState::new_shape(ple_shape));
        }
        Ok(Self {
            max_seq,
            position: 0,
            layer_states,
            ple_layers,
            ple_states,
        })
    }

    /// Exact persistent state payload bytes (kernel state payloads only; the
    /// small manager container allocations are included in `allocation_bytes`).
    pub fn payload_bytes(config: &Qwen4Config, max_seq: usize) -> Result<usize, CoreError> {
        qwen4_shapes::validate_runtime_config(config, max_seq)?;
        let gdn_shape = qwen4_shapes::gdn_shape(config);
        let qsa_cfg = qwen4_shapes::qsa_config(config, max_seq);
        let ple_shape = qwen4_shapes::ple_shape(config);
        let linear = config.recurrent_layers.iter().filter(|&&r| r).count();
        let full = config.n_layers - linear;
        let mut total = linear
            .checked_mul(GdnBlockState::allocation_bytes(gdn_shape))
            .ok_or_else(|| CoreError::Config("qwen4: linear state size overflow".into()))?;
        total = total
            .checked_add(
                full.checked_mul(QsaBlockState::allocation_bytes(qsa_cfg))
                    .ok_or_else(|| CoreError::Config("qwen4: full state size overflow".into()))?,
            )
            .ok_or_else(|| CoreError::Config("qwen4: state size overflow".into()))?;
        total = total
            .checked_add(
                config
                    .ple_layers
                    .len()
                    .checked_mul(PleState::allocation_bytes_shape(ple_shape))
                    .ok_or_else(|| CoreError::Config("qwen4: PLE state size overflow".into()))?,
            )
            .ok_or_else(|| CoreError::Config("qwen4: state size overflow".into()))?;
        Ok(total)
    }

    /// Exact heap bytes allocated by [`Qwen4HybridState::new`], including the
    /// small `Vec` containers that own layer/PLE state descriptors.
    pub fn allocation_bytes(config: &Qwen4Config, max_seq: usize) -> Result<usize, CoreError> {
        let payload = Self::payload_bytes(config, max_seq)?;
        let containers = config
            .n_layers
            .checked_mul(core::mem::size_of::<Qwen4LayerState>())
            .and_then(|v| {
                v.checked_add(
                    config
                        .ple_layers
                        .len()
                        .checked_mul(core::mem::size_of::<u32>() + core::mem::size_of::<PleState>())?,
                )
            })
            .ok_or_else(|| CoreError::Config("qwen4: state container size overflow".into()))?;
        payload
            .checked_add(containers)
            .ok_or_else(|| CoreError::Config("qwen4: state allocation size overflow".into()))
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.position
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.max_seq.saturating_sub(self.position)
    }

    pub fn layer_count(&self) -> usize {
        self.layer_states.len()
    }

    pub fn ple_layer_count(&self) -> usize {
        self.ple_states.len()
    }

    pub fn layer_state(&self, layer: usize) -> Option<&Qwen4LayerState> {
        self.layer_states.get(layer)
    }

    pub fn linear_state(&self, layer: usize) -> Option<&GdnBlockState> {
        match self.layer_states.get(layer) {
            Some(Qwen4LayerState::Linear(s)) => Some(s),
            _ => None,
        }
    }

    pub fn linear_state_mut(&mut self, layer: usize) -> Option<&mut GdnBlockState> {
        match self.layer_states.get_mut(layer) {
            Some(Qwen4LayerState::Linear(s)) => Some(s),
            _ => None,
        }
    }

    pub fn full_state(&self, layer: usize) -> Option<&QsaBlockState> {
        match self.layer_states.get(layer) {
            Some(Qwen4LayerState::Full(s)) => Some(s),
            _ => None,
        }
    }

    pub fn full_state_mut(&mut self, layer: usize) -> Option<&mut QsaBlockState> {
        match self.layer_states.get_mut(layer) {
            Some(Qwen4LayerState::Full(s)) => Some(s),
            _ => None,
        }
    }

    pub fn ple_state(&self, ple_index: usize) -> Option<&PleState> {
        self.ple_states.get(ple_index)
    }

    pub fn ple_state_mut(&mut self, ple_index: usize) -> Option<&mut PleState> {
        self.ple_states.get_mut(ple_index)
    }

    pub fn ple_layer(&self, ple_index: usize) -> Option<usize> {
        self.ple_layers.get(ple_index).map(|&l| l as usize)
    }

    /// Mutable PLE state for a decoder layer index (looks up its PLE slot).
    pub fn ple_state_for_layer_mut(&mut self, layer: usize) -> Option<&mut PleState> {
        let idx = self.ple_layers.iter().position(|&l| l as usize == layer)?;
        self.ple_states.get_mut(idx)
    }

    /// Reset position, all linear/full layer state and PLE history in place.
    pub fn reset(&mut self) {
        for layer in &mut self.layer_states {
            layer.reset();
        }
        for ple in &mut self.ple_states {
            ple.reset();
        }
        self.position = 0;
    }

    /// Actual heap bytes held by this state instance (containers + payloads).
    pub fn heap_bytes(&self) -> usize {
        let container = self.layer_states.capacity() * core::mem::size_of::<Qwen4LayerState>()
            + self.ple_layers.capacity() * core::mem::size_of::<u32>()
            + self.ple_states.capacity() * core::mem::size_of::<PleState>();
        container + self.payload_bytes_actual()
    }

    /// Actual persistent payload bytes held by this state instance.
    pub fn payload_bytes_actual(&self) -> usize {
        self.layer_states.iter().map(|s| s.state_bytes()).sum::<usize>()
            + self.ple_states.iter().map(|s| s.state_bytes()).sum::<usize>()
    }

    /// Check that all full-attention layer counters agree with the managed
    /// prompt position. Cheap O(n_layers); called at chunk boundaries.
    pub fn validate_invariants(&self) -> Result<(), CoreError> {
        for (layer, state) in self.layer_states.iter().enumerate() {
            if let Qwen4LayerState::Full(s) = state {
                if s.len() != self.position {
                    return Err(CoreError::Format(format!(
                        "qwen4: full-attention layer {layer} is at position {} but hybrid state position is {}",
                        s.len(),
                        self.position
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validate that `tokens` more positions fit and return the starting
    /// position. State advance itself is performed by the layer kernels inside
    /// the chunk; call [`Qwen4HybridState::finish_chunk`] afterwards.
    pub fn begin_chunk(&mut self, tokens: usize) -> Result<usize, CoreError> {
        if tokens == 0 {
            self.validate_invariants()?;
            return Ok(self.position);
        }
        let Some(end) = self.position.checked_add(tokens) else {
            return Err(CoreError::ContextOverflow {
                used: self.position,
                requested: tokens,
                capacity: self.max_seq,
            });
        };
        if end > self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: self.position,
                requested: tokens,
                capacity: self.max_seq,
            });
        }
        self.validate_invariants()?;
        Ok(self.position)
    }

    /// Advance the managed position after a chunk of `tokens` was processed by
    /// every layer. Verifies all full-attention kernel states advanced by the
    /// same amount (catches accidental skipped/duplicated layer calls).
    pub fn finish_chunk(&mut self, tokens: usize) -> Result<(), CoreError> {
        if tokens == 0 {
            return Ok(());
        }
        let Some(end) = self.position.checked_add(tokens) else {
            return Err(CoreError::ContextOverflow {
                used: self.position,
                requested: tokens,
                capacity: self.max_seq,
            });
        };
        if end > self.max_seq {
            return Err(CoreError::ContextOverflow {
                used: self.position,
                requested: tokens,
                capacity: self.max_seq,
            });
        }
        for (layer, state) in self.layer_states.iter().enumerate() {
            if let Qwen4LayerState::Full(s) = state {
                if s.len() != end {
                    return Err(CoreError::Format(format!(
                        "qwen4: full-attention layer {layer} position {} != expected {end}",
                        s.len()
                    )));
                }
            }
        }
        self.position = end;
        Ok(())
    }

    /// Exact rollback (including recurrent, convolution, KV/indexer and PLE
    /// history) is deliberately rejected for Qwen4 until a verified checkpoint
    /// mechanism exists. Callers must use speculation-free decode.
    pub fn truncate(&mut self, _new_len: usize) -> Result<(), CoreError> {
        Err(CoreError::Unsupported(
            "qwen4 hybrid recurrent/convolution/PLE state rollback is not implemented; truncate and speculative decoding are disabled for qwen4"
                .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_and_dequantize_f16_q8() {
        let n_layers = 2;
        let n_kv = 2;
        let hd = 64;
        let max_seq = 8;
        let k: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.37).sin() * 1.5).collect();
        let v: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.11).cos() * 0.7).collect();
        for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
            let mut cache = KvCache::new(n_layers, n_kv, hd, max_seq, dtype).unwrap();
            cache.append(1, 1, 0, &k, &v).unwrap();
            // Second position scaled.
            let k2: Vec<f32> = k.iter().map(|x| x * 0.5).collect();
            let v2: Vec<f32> = v.iter().map(|x| -x).collect();
            cache.append(1, 1, 3, &k2, &v2).unwrap();
            // GQA head isolation: appending to head 0 must not affect head 1.
            let zeros = vec![0.0f32; hd];
            cache.append(1, 0, 0, &zeros, &zeros).unwrap();

            let ctx = rustllm_kernels::ComputeContext::new(rustllm_kernels::KernelBackend::Auto, 1).unwrap();
            let mut ko = vec![0.0f32; 4 * hd];
            let mut vo = vec![0.0f32; 4 * hd];
            cache.dequantize_head(&ctx, 1, 1, 4, &mut ko, &mut vo).unwrap();
            let tol = match dtype {
                KvCacheDtype::F16 => 2e-3,
                KvCacheDtype::Q8_0 => 0.05,
            };
            for j in 0..hd {
                assert!((ko[j] - k[j]).abs() <= tol * (1.0 + k[j].abs()), "{dtype:?} k[{j}]");
                assert!((vo[j] - v[j]).abs() <= tol * (1.0 + v[j].abs()), "{dtype:?} v[{j}]");
                assert!((ko[3 * hd + j] - k2[j]).abs() <= tol * (1.0 + k2[j].abs()));
                assert!((vo[3 * hd + j] - v2[j]).abs() <= tol * (1.0 + v2[j].abs()));
            }
            // Unwritten positions 1,2 are zero.
            assert!(ko[hd..2 * hd].iter().all(|&x| x == 0.0));
            // Head 0 positions are zeros.
            cache.dequantize_head(&ctx, 1, 0, 1, &mut ko, &mut vo).unwrap();
            assert!(ko[..hd].iter().all(|&x| x == 0.0));
            // Overflow returns an error, never allocates or panics.
            assert!(cache.append(1, 1, max_seq, &k, &v).is_err());
        }
    }

    #[test]
    fn f16_dequantize_parallel_matches_serial_bitwise() {
        let hd = 128usize;
        let len = 501usize; // uneven partition across four workers
        let mut c1 = KvCache::new(1, 1, hd, 512, KvCacheDtype::F16).unwrap();
        for p in 0..len {
            let k: Vec<f32> = (0..hd)
                .map(|j| ((p * 7 + j * 3) as f32 * 0.017).sin() * 2.5)
                .collect();
            let v: Vec<f32> = (0..hd)
                .map(|j| ((p * 11 + j * 5) as f32 * 0.013).cos() * 1.25)
                .collect();
            c1.append(0, 0, p, &k, &v).unwrap();
        }
        let one = ComputeContext::new(rustllm_kernels::KernelBackend::Auto, 1).unwrap();
        let four = ComputeContext::new(rustllm_kernels::KernelBackend::Auto, 4).unwrap();
        let mut k1 = vec![0.0f32; len * hd];
        let mut v1 = vec![0.0f32; len * hd];
        let mut k4 = vec![0.0f32; len * hd];
        let mut v4 = vec![0.0f32; len * hd];
        c1.dequantize_head(&one, 0, 0, len, &mut k1, &mut v1).unwrap();
        c1.dequantize_head(&four, 0, 0, len, &mut k4, &mut v4).unwrap();
        for i in 0..len * hd {
            assert_eq!(k4[i].to_bits(), k1[i].to_bits(), "K mismatch at {i}");
            assert_eq!(v4[i].to_bits(), v1[i].to_bits(), "V mismatch at {i}");
        }
    }

    #[test]
    fn q8_0_per_channel_k_isolates_outlier_channels() {
        // Qwen2.5-style K vectors have a few huge outlier channels. With
        // per-channel scaling in 32-token groups, the outlier channel's scale
        // must not crush the remaining channels (as per-token 32-value block
        // scaling does).
        let hd = 64usize;
        let n_pos = 12usize;
        let mut k_all = vec![0.0f32; n_pos * hd];
        let mut v_all = vec![0.0f32; n_pos * hd];
        for p in 0..n_pos {
            for j in 0..hd {
                let base = ((p * 13 + j * 7) as f32 * 0.37).sin();
                let v = if j == 0 {
                    // Huge outlier on channel 0; magnitude grows later in the
                    // group to exercise rescaling of previously stored slots.
                    if p < 6 { 20.0 } else { 120.0 * if p % 2 == 0 { 1.0 } else { -1.0 } }
                } else if j == 1 {
                    -15.0
                } else {
                    base * 0.8
                };
                k_all[p * hd + j] = v;
                v_all[p * hd + j] = (base * 0.5 + (j as f32) * 0.01).sin() * 0.6;
            }
        }
        for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
            let mut cache = KvCache::new(1, 1, hd, 32, dtype).unwrap();
            for p in 0..n_pos {
                cache
                    .append(0, 0, p, &k_all[p * hd..(p + 1) * hd], &v_all[p * hd..(p + 1) * hd])
                    .unwrap();
            }
            let ctx = rustllm_kernels::ComputeContext::new(rustllm_kernels::KernelBackend::Auto, 1).unwrap();
            let mut ko = vec![0.0f32; n_pos * hd];
            let mut vo = vec![0.0f32; n_pos * hd];
            cache.dequantize_head(&ctx, 0, 0, n_pos, &mut ko, &mut vo).unwrap();
            match dtype {
                KvCacheDtype::F16 => {
                    for (a, b) in ko.iter().zip(k_all.iter()) {
                        assert!((a - b).abs() < 0.1, "f16 K error too large");
                    }
                }
                KvCacheDtype::Q8_0 => {
                    // Outlier channels can have larger absolute quantization
                    // steps, but relative error stays bounded and the small
                    // channels must remain very accurate.
                    let mut max_small_err = 0.0f32;
                    let mut max_rel = 0.0f32;
                    for p in 0..n_pos {
                        for j in 0..hd {
                            let e = (ko[p * hd + j] - k_all[p * hd + j]).abs();
                            max_rel = max_rel.max(e / (1.0 + k_all[p * hd + j].abs()));
                            if j >= 2 {
                                max_small_err = max_small_err.max(e);
                            }
                        }
                    }
                    assert!(max_small_err < 0.02, "outlier spoiled small K channels: {max_small_err}");
                    assert!(max_rel < 0.02, "per-channel K relative error too large: {max_rel}");
                }
            }
            let mut v_max_err = 0.0f32;
            for (a, b) in vo.iter().zip(v_all.iter()) {
                v_max_err = v_max_err.max((a - b).abs());
            }
            assert!(v_max_err < 0.05, "{dtype:?} V error too large: {v_max_err}");
        }
    }
    #[test]
    fn truncate_restores_exact_f16_and_q8_kv_across_groups() {
        let hd = 64usize;
        let max_seq = 96usize;
        let total = 80usize;
        let mut k_all = vec![0.0f32; total * hd];
        let mut v_all = vec![0.0f32; total * hd];
        for p in 0..total {
            for j in 0..hd {
                let base = ((p * 17 + j * 3) as f32 * 0.13).sin();
                let outlier = if j == 0 {
                    // Grow the outlier inside groups so online scale growth
                    // rescales earlier codes, then test rollback across it.
                    if p % 32 < 10 { 20.0 } else { 180.0 * if p % 2 == 0 { 1.0 } else { -1.0 } }
                } else {
                    base * 0.9
                };
                k_all[p * hd + j] = outlier;
                v_all[p * hd + j] = base * 0.7 + (j as f32) * 0.003;
            }
        }
        let ctx = rustllm_kernels::ComputeContext::new(rustllm_kernels::KernelBackend::Auto, 1).unwrap();
        for (n_keep, k_extra) in [(10usize, 4usize), (30, 5), (32, 4), (63, 5)] {
            for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
                let mut base = KvCache::new(1, 1, hd, max_seq, dtype).unwrap();
                let mut rolled = KvCache::new(1, 1, hd, max_seq, dtype).unwrap();
                for p in 0..n_keep {
                    base.append(0, 0, p, &k_all[p * hd..(p + 1) * hd], &v_all[p * hd..(p + 1) * hd]).unwrap();
                }
                for p in 0..n_keep + k_extra {
                    rolled.append(0, 0, p, &k_all[p * hd..(p + 1) * hd], &v_all[p * hd..(p + 1) * hd]).unwrap();
                }
                rolled.truncate(n_keep).unwrap();
                assert_eq!(rolled.len(), n_keep);
                // Exact state restoration (including Q8_0 K codes/scales).
                let mut kb = vec![0.0f32; n_keep * hd];
                let mut vb = vec![0.0f32; n_keep * hd];
                let mut kr = vec![0.0f32; n_keep * hd];
                let mut vr = vec![0.0f32; n_keep * hd];
                base.dequantize_head(&ctx, 0, 0, n_keep, &mut kb, &mut vb).unwrap();
                rolled.dequantize_head(&ctx, 0, 0, n_keep, &mut kr, &mut vr).unwrap();
                assert_eq!(kb, kr, "K mismatch after truncate {dtype:?} keep={n_keep}+{k_extra}");
                assert_eq!(vb, vr, "V mismatch after truncate {dtype:?} keep={n_keep}+{k_extra}");
                // Continue both caches identically and compare final state.
                for p in n_keep..total.min(n_keep + 10) {
                    let kk = &k_all[p * hd..(p + 1) * hd];
                    let vv = &v_all[p * hd..(p + 1) * hd];
                    base.append(0, 0, p, kk, vv).unwrap();
                    rolled.append(0, 0, p, kk, vv).unwrap();
                }
                let end = total.min(n_keep + 10);
                let mut kb2 = vec![0.0f32; end * hd];
                let mut vb2 = vec![0.0f32; end * hd];
                let mut kr2 = vec![0.0f32; end * hd];
                let mut vr2 = vec![0.0f32; end * hd];
                base.dequantize_head(&ctx, 0, 0, end, &mut kb2, &mut vb2).unwrap();
                rolled.dequantize_head(&ctx, 0, 0, end, &mut kr2, &mut vr2).unwrap();
                assert_eq!(kb2, kr2, "K mismatch after continuation {dtype:?} keep={n_keep}");
                assert_eq!(vb2, vr2, "V mismatch after continuation {dtype:?} keep={n_keep}");
            }
        }
    }

}
