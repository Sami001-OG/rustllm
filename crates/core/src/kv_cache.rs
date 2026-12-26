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
    store: KvStore,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize, max_seq: usize, dtype: KvCacheDtype) -> Result<Self, CoreError> {
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || max_seq == 0 {
            return Err(CoreError::Config("KV cache dimensions must be non-zero".into()));
        }
        let blocks_per_head = head_dim / QK8_0;
        if dtype == KvCacheDtype::Q8_0 && head_dim % QK8_0 != 0 {
            return Err(CoreError::Config(format!(
                "Q8_0 KV cache requires head_dim to be a multiple of 32 (got {head_dim})"
            )));
        }
        let heads = n_layers
            .checked_mul(n_kv_heads)
            .ok_or_else(|| CoreError::Config("KV cache size overflow".into()))?;
        let k_groups = max_seq.div_ceil(KV_K_GROUP);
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
                KvStore::Q8_0 {
                    k_q: crate::error::zeroed_vec(n_k, "Q8_0 KV cache K codes")?,
                    k_scale: crate::error::zeroed_vec(
                        n_scale,
                        "Q8_0 KV cache per-channel K scales",
                    )?,
                    v: crate::error::zeroed_vec(n_v, "Q8_0 KV cache V blocks")?,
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
            KvStore::Q8_0 { k_q, k_scale, v } => {
                k_q.len() * core::mem::size_of::<i8>()
                    + k_scale.len() * core::mem::size_of::<u16>()
                    + v.len() * core::mem::size_of::<BlockQ8_0>()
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
        match &mut self.store {
            KvStore::F16 { k: kb, v: vb } => {
                let base = f16_base;
                for j in 0..hd {
                    kb[base + j] = f32_to_f16(k[j]);
                    vb[base + j] = f32_to_f16(v[j]);
                }
            }
            KvStore::Q8_0 { k_q, k_scale, v: vb } => {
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
                kernels::dequantize_f16_slice(ctx, &k[base..base + need], &mut k_out[..need]);
                kernels::dequantize_f16_slice(ctx, &v[base..base + need], &mut v_out[..need]);
            }
            KvStore::Q8_0 { k_q, k_scale, v } => {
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
}
