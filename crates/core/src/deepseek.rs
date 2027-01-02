//! DeepSeek-V4.1-Flash-1214 safetensors loader, config and tiny model
//! (opt-in `deepseek` feature; default builds unchanged).
//!
//! Scope is deliberately the tiny-random validation stage: zero-copy
//! mmap-backed safetensors tensor views (single shard or the official
//! `model.safetensors.index.json` weight map), FP8/FP4/BF16/F32 weight
//! matvecs through `rustllm_kernels::deepseek`, and a single-sequence
//! per-token forward implementing the pinned inference semantics
//! (hyper-connection Sinkhorn blocks, latent sliding-window + compressed
//! sparse attention with two-level indexing, sqrtsoftplus MoE with FP4
//! routed experts, Engram hash injection). The real 475 GiB checkpoint
//! is not loadable/executable under local constraints (see
//! `docs/deepseek/FEASIBILITY.md`); nothing here downloads weights.
//!
//! Engram derivations are implemented in [`engram`]: the per-layer hash
//! multipliers are derived exactly from config (`engram_layer_ids`,
//! `engram_max_ngram_size`, `engram_compressed_vocab_size`) with a port of
//! NumPy's PCG64 `default_rng(10007 * layer)` stream (checked byte-for-byte
//! against NumPy vectors), and the compressed-token map builder implements
//! the pinned normalizer pipeline with a documented std-only subset (no full
//! Unicode NFKC/NFD tables; `tokenizer.json` is not loadable by rustllm yet).
//! A model with Engram layers therefore needs a compressed-token map from
//! [`engram::build_compressed_token_map`] passed to
//! [`DeepSeekModel::from_checkpoint_with_token_map`]; a legacy
//! `engram_token_map.weight` (I64) tensor is still honoured when present.

use crate::error::CoreError;
use rustllm_kernels::deepseek as k;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub mod engram;

type Res<T> = Result<T, CoreError>;

fn cfg_err(msg: impl Into<String>) -> CoreError {
    CoreError::Config(msg.into())
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Text-model configuration mirroring `config.json` `text_config` /
/// `inference/config.json` of the pinned checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub moe_intermediate: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub route_scale: f32,
    pub gate_temp: f32,
    pub norm_topk_prob: bool,
    pub swiglu_limit: f32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub original_seq_len: f32,
    pub compress_rope_theta: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub candidate_source_layer: i32,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u32,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: u32,
}

impl DeepSeekConfig {
    fn get<'a>(v: &'a Value, key: &str) -> Res<&'a Value> {
        v.get(key)
            .ok_or_else(|| cfg_err(format!("deepseek config missing `{key}`")))
    }
    fn get_usize(v: &Value, key: &str) -> Res<usize> {
        let x = Self::get(v, key)?;
        x.as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| cfg_err(format!("deepseek config `{key}` is not an unsigned integer")))
    }
    fn get_list(v: &Value, key: &str) -> Res<Vec<usize>> {
        let x = Self::get(v, key)?;
        let arr = x
            .as_array()
            .ok_or_else(|| cfg_err(format!("deepseek config `{key}` is not an array")))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(
                item.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| cfg_err(format!("deepseek config `{key}` entry is not an integer")))?,
            );
        }
        Ok(out)
    }

    /// Parse the pinned `inference/config.json` shape (flat keys). A
    /// `text_config` object (HF `config.json`) is unwrapped when present.
    pub fn from_json_str(text: &str) -> Res<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| cfg_err(format!("deepseek config JSON: {e}")))?;
        let v = root.get("text_config").unwrap_or(&root);
        let opt_usize = |key: &str, default: usize| -> Res<usize> {
            match v.get(key) {
                Some(x) => x.as_u64().map(|n| n as usize).ok_or_else(|| {
                    cfg_err(format!("deepseek config `{key}` is not an unsigned integer"))
                }),
                None => Ok(default),
            }
        };
        let opt_f32 = |key: &str, default: f32| -> Res<f32> {
            match v.get(key) {
                Some(x) => x
                    .as_f64()
                    .map(|n| n as f32)
                    .ok_or_else(|| cfg_err(format!("deepseek config `{key}` is not a number"))),
                None => Ok(default),
            }
        };
        let num_layers = Self::get_usize(
            v,
            if v.get("num_hidden_layers").is_some() {
                "num_hidden_layers"
            } else {
                "n_layers"
            },
        )?;
        let compress_ratios = if v.get("compress_ratios").is_some() {
            Self::get_list(v, "compress_ratios")?
        } else {
            vec![0; num_layers]
        };
        let kv_source = if v.get("kv_source_layers").is_some() {
            Self::get_list(v, "kv_source_layers")?
        } else if v.get("kv_source_layer_ids").is_some() {
            Self::get_list(v, "kv_source_layer_ids")?
        } else {
            Vec::new()
        };
        let index_source = if v.get("index_source_layers").is_some() {
            Self::get_list(v, "index_source_layers")?
        } else if v.get("index_source_layer_ids").is_some() {
            Self::get_list(v, "index_source_layer_ids")?
        } else {
            Vec::new()
        };
        let engram_layers = if v.get("engram_layer_ids").is_some() {
            Self::get_list(v, "engram_layer_ids")?
        } else {
            Vec::new()
        };
        let engram_num = if v.get("engram_num_embeddings").is_some() {
            v.get("engram_num_embeddings")
                .unwrap()
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64()).collect::<Vec<_>>())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let rope = v.get("rope_scaling");
        let cfg = Self {
            vocab_size: Self::get_usize(v, "vocab_size")?,
            hidden_size: {
                let h = opt_usize("hidden_size", 0)?;
                if h == 0 {
                    opt_usize("dim", 0)?
                } else {
                    h
                }
            },
            num_layers,
            num_heads: opt_usize("num_attention_heads", opt_usize("n_heads", 0)?)?,
            num_kv_heads: opt_usize("num_key_value_heads", 1)?,
            head_dim: Self::get_usize(v, "head_dim")?,
            rope_head_dim: {
                let r = opt_usize("qk_rope_head_dim", 0)?;
                if r == 0 {
                    opt_usize("rope_head_dim", 0)?
                } else {
                    r
                }
            },
            q_lora_rank: Self::get_usize(v, "q_lora_rank")?,
            o_lora_rank: opt_usize("o_lora_rank", 0)?,
            o_groups: opt_usize("o_groups", 1)?,
            moe_intermediate: {
                let m = opt_usize("moe_intermediate_size", 0)?;
                if m == 0 {
                    opt_usize("moe_inter_dim", 0)?
                } else {
                    m
                }
            },
            num_experts: {
                let n = opt_usize("n_routed_experts", 0)?;
                if n == 0 {
                    opt_usize("num_experts", 0)?
                } else {
                    n
                }
            },
            num_experts_per_tok: {
                let n = opt_usize("num_experts_per_tok", 0)?;
                if n == 0 {
                    opt_usize("n_activated_experts", 0)?
                } else {
                    n
                }
            },
            n_shared_experts: opt_usize("n_shared_experts", 1)?,
            route_scale: {
                let r = opt_f32("routed_scaling_factor", 0.0)?;
                if r == 0.0 {
                    opt_f32("route_scale", 1.0)?
                } else {
                    r
                }
            },
            gate_temp: opt_f32("gate_temp", 1.0)?,
            norm_topk_prob: v.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(true),
            swiglu_limit: opt_f32("swiglu_limit", 0.0)?,
            rms_eps: {
                let e = opt_f32("rms_norm_eps", 0.0)?;
                if e == 0.0 {
                    opt_f32("norm_eps", 1e-20)?
                } else {
                    e
                }
            },
            rope_theta: opt_f32("rope_theta", 10000.0)?,
            rope_factor: rope
                .and_then(|r| r.get("factor"))
                .and_then(|x| x.as_f64())
                .map(|n| n as f32)
                .unwrap_or(16.0),
            rope_beta_fast: rope
                .and_then(|r| r.get("beta_fast"))
                .and_then(|x| x.as_f64())
                .map(|n| n as f32)
                .unwrap_or(32.0),
            rope_beta_slow: rope
                .and_then(|r| r.get("beta_slow"))
                .and_then(|x| x.as_f64())
                .map(|n| n as f32)
                .unwrap_or(1.0),
            original_seq_len: {
                let o = opt_f32("original_seq_len", 0.0)?;
                if o == 0.0 {
                    rope
                        .and_then(|r| r.get("original_max_position_embeddings"))
                        .and_then(|x| x.as_f64())
                        .map(|n| n as f32)
                        .unwrap_or(0.0)
                } else {
                    o
                }
            },
            compress_rope_theta: opt_f32("compress_rope_theta", 160000.0)?,
            sliding_window: opt_usize("sliding_window", opt_usize("window_size", 128)?)?,
            compress_ratios,
            kv_source_layers: kv_source,
            index_source_layers: index_source,
            candidate_source_layer: v
                .get("candidate_source_layer")
                .and_then(|x| x.as_i64())
                .or_else(|| v.get("candidate_source_layer_id").and_then(|x| x.as_i64()))
                .unwrap_or(-1) as i32,
            candidate_topk_blocks: opt_usize("candidate_topk_blocks", 0)?,
            candidate_block_size: opt_usize("candidate_block_size", 0)?,
            index_n_heads: opt_usize("index_n_heads", 0)?,
            index_head_dim: opt_usize("index_head_dim", 0)?,
            index_topk: opt_usize("index_topk", 0)?,
            hc_mult: opt_usize("hc_mult", 4)?,
            hc_sinkhorn_iters: opt_usize("hc_sinkhorn_iters", 20)?,
            hc_eps: opt_f32("hc_eps", 1e-6)?,
            engram_layer_ids: engram_layers,
            engram_num_embeddings: engram_num,
            engram_max_ngram_size: opt_usize("engram_max_ngram_size", 1)?,
            engram_vocab_size: opt_usize("engram_vocab_size", 0)? as u32,
            engram_n_heads: opt_usize("engram_n_heads", 0)?,
            engram_head_dim: opt_usize("engram_head_dim", 0)?,
            engram_pad_token_id: opt_usize(
                "engram_pad_token_id",
                opt_usize("engram_pad_id", 2)?,
            )? as u32,
            engram_compressed_vocab_size: u32::try_from(opt_usize(
                "engram_compressed_vocab_size",
                0,
            )?)
            .map_err(|_| cfg_err("deepseek config `engram_compressed_vocab_size` is too large"))?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Res<()> {
        let bad = |m: &str| cfg_err(format!("deepseek config: {m}"));
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_layers == 0 {
            return Err(bad("vocab/hidden/layers must be positive"));
        }
        if self.head_dim == 0 || self.rope_head_dim == 0 || self.rope_head_dim > self.head_dim {
            return Err(bad("rope_head_dim must fit head_dim"));
        }
        if self.num_heads == 0 || !self.num_heads.is_multiple_of(self.o_groups.max(1)) {
            return Err(bad("num_heads must be divisible by o_groups"));
        }
        if self.compress_ratios.len() != self.num_layers {
            return Err(bad("compress_ratios length must equal num_layers"));
        }
        if self.num_experts == 0 || self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            return Err(bad("expert counts invalid"));
        }
        if self.hc_mult == 0 {
            return Err(bad("hc_mult must be positive"));
        }
        if !self.engram_layer_ids.is_empty()
            && (self.engram_num_embeddings.len() != self.engram_layer_ids.len()
                || self.engram_max_ngram_size < 2
                || self.engram_n_heads == 0
                || self.engram_head_dim == 0
                || self.engram_compressed_vocab_size == 0)
        {
            return Err(bad("engram geometry incomplete"));
        }
        Ok(())
    }

    /// Engram layouts derived from config (primes/offsets), or empty.
    pub fn engram_layouts(&self) -> Vec<k::EngramLayout> {
        if self.engram_layer_ids.is_empty() {
            return Vec::new();
        }
        k::EngramLayout::build(
            self.engram_layer_ids.len(),
            self.engram_max_ngram_size,
            self.engram_n_heads,
            self.engram_head_dim,
            self.engram_vocab_size,
        )
    }

    /// Engram hash multipliers derived exactly from config (NumPy PCG64
    /// port) as `[num_engram_layers * engram_max_ngram_size]`, or empty.
    pub fn engram_hash_multipliers(&self) -> Res<Vec<i64>> {
        if self.engram_layer_ids.is_empty() {
            return Ok(Vec::new());
        }
        engram::engram_hash_multipliers(
            &self.engram_layer_ids,
            self.engram_max_ngram_size,
            self.engram_compressed_vocab_size as u64,
        )
        .map_err(cfg_err)
    }
}

// ---------------------------------------------------------------------------
// Safetensors loading (mmap, zero-copy views)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
    F16,
    I64,
    I32,
    I8,
    U8,
    F8E4M3,
    F8E8M0,
    Bool,
}

impl DType {
    pub fn parse(s: &str) -> Res<Self> {
        Ok(match s {
            "F32" => Self::F32,
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E8M0" => Self::F8E8M0,
            "BOOL" => Self::Bool,
            other => return Err(cfg_err(format!("unsupported safetensors dtype `{other}`"))),
        })
    }
    pub fn elem_bytes(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::I64 => 8,
            _ => 1,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E8M0 => "F8_E8M0",
            Self::Bool => "BOOL",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }
    pub fn byte_len(&self) -> usize {
        self.end - self.start
    }
}

/// One mmap-backed safetensors shard.
pub struct SafetensorsShard {
    path: PathBuf,
    map: memmap2::Mmap,
    tensors: HashMap<String, TensorInfo>,
    header_len: usize,
}

impl SafetensorsShard {
    pub fn open(path: impl AsRef<Path>) -> Res<Self> {
        let path = path.as_ref().to_path_buf();
        let file = std::fs::File::open(&path)
            .map_err(CoreError::Io)?;
        // SAFETY: the file is treated as read-only model data; callers only
        // ever receive shared byte slices.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(CoreError::Io)?;
        Self::from_bytes(path, map)
    }

    fn from_bytes(path: PathBuf, map: memmap2::Mmap) -> Res<Self> {
        if map.len() < 8 {
            return Err(cfg_err("safetensors file shorter than 8-byte header length"));
        }
        let header_len = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        if header_len == 0 || 8 + header_len > map.len() {
            return Err(cfg_err(format!(
                "safetensors header length {header_len} out of range for {} bytes",
                map.len()
            )));
        }
        let header_json = std::str::from_utf8(&map[8..8 + header_len])
            .map_err(|_| cfg_err("safetensors header is not UTF-8"))?;
        let header: Value = serde_json::from_str(header_json)
            .map_err(|e| cfg_err(format!("safetensors header JSON: {e}")))?;
        let obj = header
            .as_object()
            .ok_or_else(|| cfg_err("safetensors header is not a JSON object"))?;
        let mut tensors = HashMap::new();
        for (name, info) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype_s = info
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| cfg_err(format!("tensor `{name}` missing dtype")))?;
            let dtype = DType::parse(dtype_s)?;
            let shape_arr = info
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| cfg_err(format!("tensor `{name}` missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(
                    d.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| cfg_err(format!("tensor `{name}` shape entry not an integer")))?,
                );
            }
            let offsets = info
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| cfg_err(format!("tensor `{name}` missing data_offsets")))?;
            if offsets.len() != 2 {
                return Err(cfg_err(format!("tensor `{name}` data_offsets must have 2 entries")));
            }
            let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
            let end = offsets[1].as_u64().unwrap_or(u64::MAX) as usize;
            let payload_len = shape.iter().product::<usize>().max(1) * dtype.elem_bytes();
            if end < start || end - start != payload_len {
                return Err(cfg_err(format!(
                    "tensor `{name}` byte span {}..{end} != shape product {payload_len}",
                    start
                )));
            }
            if 8 + header_len + end > map.len() {
                return Err(cfg_err(format!(
                    "tensor `{name}` span {start}..{end} exceeds file payload"
                )));
            }
            tensors.insert(name.clone(), TensorInfo { dtype, shape, start, end });
        }
        Ok(Self { path, map, tensors, header_len })
    }

    pub fn tensor(&self, name: &str) -> Res<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| cfg_err(format!("tensor `{name}` not found in {}", self.path.display())))
    }

    /// Zero-copy payload bytes of `name`.
    pub fn tensor_bytes(&self, name: &str) -> Res<&[u8]> {
        let t = self.tensor(name)?;
        let base = 8 + self.header_len;
        Ok(&self.map[base + t.start..base + t.end])
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A checkpoint directory: either a single `*.safetensors` shard or the
/// official index (`model.safetensors.index.json` + shards).
pub struct SafetensorsCheckpoint {
    shards: Vec<SafetensorsShard>,
    weight_map: HashMap<String, usize>,
}

impl SafetensorsCheckpoint {
    pub fn open_dir(dir: impl AsRef<Path>) -> Res<Self> {
        let dir = dir.as_ref();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path).map_err(CoreError::Io)?;
            let root: Value = serde_json::from_str(&text)
                .map_err(|e| cfg_err(format!("safetensors index JSON: {e}")))?;
            let wm = root
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| cfg_err("safetensors index missing `weight_map` object"))?;
            let mut shard_files: Vec<String> = Vec::new();
            let mut weight_map: HashMap<String, usize> = HashMap::new();
            for (tensor, shard_name) in wm {
                let shard_name = shard_name
                    .as_str()
                    .ok_or_else(|| cfg_err("safetensors index shard name is not a string"))?;
                let idx = match shard_files.iter().position(|s| s == shard_name) {
                    Some(i) => i,
                    None => {
                        shard_files.push(shard_name.to_string());
                        shard_files.len() - 1
                    }
                };
                weight_map.insert(tensor.clone(), idx);
            }
            let mut shards = Vec::with_capacity(shard_files.len());
            for f in &shard_files {
                shards.push(SafetensorsShard::open(dir.join(f))?);
            }
            // validate index/header agreement for referenced tensors lazily
            // is unnecessary: header spans already validated on open.
            return Ok(Self { shards, weight_map });
        }
        // single shard: pick the only .safetensors file (deterministic name)
        let mut found: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(CoreError::Io)? {
            let entry = entry.map_err(CoreError::Io)?;
            let p = entry.path();
            if p.extension().map(|e| e == "safetensors").unwrap_or(false) {
                found.push(p);
            }
        }
        found.sort();
        if found.len() != 1 {
            return Err(cfg_err(format!(
                "expected exactly one safetensors shard in {} (and no index), found {}",
                dir.display(),
                found.len()
            )));
        }
        let shard = SafetensorsShard::open(&found[0])?;
        let mut weight_map = HashMap::new();
        for name in shard.tensors.keys() {
            weight_map.insert(name.clone(), 0usize);
        }
        Ok(Self { shards: vec![shard], weight_map })
    }

    pub fn shard_of(&self, name: &str) -> Res<usize> {
        self.weight_map
            .get(name)
            .copied()
            .ok_or_else(|| cfg_err(format!("tensor `{name}` not in safetensors index")))
    }

    pub fn tensor_info(&self, name: &str) -> Res<&TensorInfo> {
        let s = self.shard_of(name)?;
        self.shards[s].tensor(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Res<&[u8]> {
        let s = self.shard_of(name)?;
        self.shards[s].tensor_bytes(name)
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

// ---------------------------------------------------------------------------
// Typed weight views + matvec dispatch
// ---------------------------------------------------------------------------

/// A linear weight in one of the checkpoint dtypes.
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    F32(&'a [f32]),
    BF16(&'a [u8]),
    Fp8Block { weight: &'a [u8], scales: &'a [u8] },
    Fp4Packed { packed: &'a [u8], scales: &'a [u8] },
}

impl<'a> LinearWeight<'a> {
    pub fn matvec(&self, x: &[f32], y: &mut [f32], rows: usize, cols: usize) -> Res<()> {
        let r = match self {
            Self::F32(w) => k::f32_matvec(w, rows, cols, x, y),
            Self::BF16(b) => k::bf16_matvec(b, rows, cols, x, y),
            Self::Fp8Block { weight, scales } => k::fp8_block_matvec(weight, scales, rows, cols, x, y),
            Self::Fp4Packed { packed, scales } => k::fp4_matvec(packed, scales, rows, cols, x, y),
        };
        r.map_err(CoreError::Kernel)
    }
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::F32(_) => "F32",
            Self::BF16(_) => "BF16",
            Self::Fp8Block { .. } => "F8_E4M3",
            Self::Fp4Packed { .. } => "I8(FP4)",
        }
    }
}

fn f32_slice<'a>(bytes: &'a [u8], name: &str) -> Res<&'a [f32]> {
    if !bytes.len().is_multiple_of(4) {
        return Err(cfg_err(format!("tensor `{name}` byte length not multiple of 4")));
    }
    bytemuck::try_cast_slice(bytes)
        .map_err(|_| cfg_err(format!("tensor `{name}` is not F32-aligned")))
}

/// Borrowed F32 view when the payload is 4-aligned, owned decode otherwise
/// (safetensors payloads are not alignment-guaranteed).
pub enum F32View<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl<'a> std::ops::Deref for F32View<'a> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn f32_view<'a>(bytes: &'a [u8], name: &str) -> Res<F32View<'a>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(cfg_err(format!("tensor `{name}` byte length not multiple of 4")));
    }
    if (bytes.as_ptr() as usize).is_multiple_of(4) {
        match bytemuck::try_cast_slice::<u8, f32>(bytes) {
            Ok(s) => return Ok(F32View::Borrowed(s)),
            Err(_) => { /* fall through to owned decode */ }
        }
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(F32View::Owned(out))
}

fn i64_vec(bytes: &[u8], name: &str) -> Res<Vec<i64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(cfg_err(format!("tensor `{name}` byte length not multiple of 8")));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn bf16_slice_f32(bytes: &[u8], name: &str) -> Res<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(cfg_err(format!("tensor `{name}` odd BF16 byte length")));
    }
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push(k::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
    }
    Ok(out)
}

/// Resolve a `[rows, cols]` linear weight by tensor `name` (without and
/// with a sibling `.scale` tensor for FP8/FP4).
fn linear_weight<'a>(ckpt: &'a SafetensorsCheckpoint, name: &str, rows: usize, cols: usize) -> Res<LinearWeight<'a>> {
    let info = ckpt.tensor_info(name)?;
    if info.shape != [rows, cols] && !(info.dtype == DType::I8 && info.shape == [rows, cols / 2]) {
        return Err(cfg_err(format!(
            "tensor `{name}` shape {:?} != expected [{rows}, {cols}] ({})",
            info.shape,
            info.dtype.name()
        )));
    }
    let bytes = ckpt.tensor_bytes(name)?;
    Ok(match info.dtype {
        DType::F32 => LinearWeight::F32(f32_slice(bytes, name)?),
        DType::BF16 => LinearWeight::BF16(bytes),
        DType::F8E4M3 => {
            let scale_name = name.replace(".weight", ".scale");
            let s_info = ckpt.tensor_info(&scale_name)?;
            if s_info.dtype != DType::F8E8M0 {
                return Err(cfg_err(format!("tensor `{scale_name}` must be F8_E8M0 scales")));
            }
            let expect = [rows / 32, cols / 32];
            if s_info.shape != expect {
                return Err(cfg_err(format!(
                    "tensor `{scale_name}` shape {:?} != expected {expect:?}",
                    s_info.shape
                )));
            }
            LinearWeight::Fp8Block { weight: bytes, scales: ckpt.tensor_bytes(&scale_name)? }
        }
        DType::I8 => {
            let scale_name = name.replace(".weight", ".scale");
            let s_info = ckpt.tensor_info(&scale_name)?;
            if s_info.dtype != DType::F8E8M0 {
                return Err(cfg_err(format!("tensor `{scale_name}` must be F8_E8M0 scales")));
            }
            if s_info.shape != [rows, cols / 32] {
                return Err(cfg_err(format!(
                    "tensor `{scale_name}` shape {:?} != expected [{rows}, {}]",
                    s_info.shape,
                    cols / 32
                )));
            }
            LinearWeight::Fp4Packed { packed: bytes, scales: ckpt.tensor_bytes(&scale_name)? }
        }
        other => {
            return Err(cfg_err(format!(
                "tensor `{name}` dtype {} is not a supported linear weight dtype",
                other.name()
            )))
        }
    })
}

fn vec_weight_f32(ckpt: &SafetensorsCheckpoint, name: &str, len: usize) -> Res<Vec<f32>> {
    let info = ckpt.tensor_info(name)?;
    if info.numel() != len {
        return Err(cfg_err(format!(
            "tensor `{name}` numel {} != {len} (shape {:?})",
            info.numel(),
            info.shape
        )));
    }
    let bytes = ckpt.tensor_bytes(name)?;
    match info.dtype {
        DType::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(cfg_err(format!("tensor `{name}` byte length not multiple of 4")));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        DType::BF16 => bf16_slice_f32(bytes, name),
        other => Err(cfg_err(format!("tensor `{name}` dtype {} not F32/BF16 vector", other.name()))),
    }
}

// ---------------------------------------------------------------------------
// Tiny model
// ---------------------------------------------------------------------------

pub struct LayerWeights<'a> {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub hc_attn_fn: F32View<'a>,
    pub hc_attn_base: F32View<'a>,
    pub hc_attn_scale: [f32; 3],
    pub hc_ffn_fn: F32View<'a>,
    pub hc_ffn_base: F32View<'a>,
    pub hc_ffn_scale: [f32; 3],
    pub attn_sink: F32View<'a>,
    pub wq_a: LinearWeight<'a>,
    pub q_norm: Vec<f32>,
    pub wq_b: LinearWeight<'a>,
    pub wkv: LinearWeight<'a>,
    pub kv_norm: Vec<f32>,
    pub wo_a: LinearWeight<'a>,
    pub wo_b: LinearWeight<'a>,
    // compressor (kv-source layers with ratio > 1)
    pub comp_wkv: Option<LinearWeight<'a>>,
    pub comp_wgate: Option<LinearWeight<'a>>,
    pub comp_norm: Option<Vec<f32>>,
    // indexer (index-source layers)
    pub idx_wq_b: Option<LinearWeight<'a>>,
    pub idx_wk: Option<LinearWeight<'a>>,
    pub idx_k_norm: Option<Vec<f32>>,
    pub idx_weights_proj: Option<LinearWeight<'a>>,
    // engram (engram layers)
    pub engram_embed: Option<&'a [u8]>,
    pub engram_embed_scales: Option<&'a [u8]>,
    pub engram_wkv: Option<LinearWeight<'a>>,
    pub engram_q_weight: Option<Vec<f32>>,
    pub engram_k_weight: Option<Vec<f32>>,
    // MoE
    pub gate_weight: Vec<f32>,
    pub gate_bias: Vec<f32>,
    pub shared_w1: LinearWeight<'a>,
    pub shared_w3: LinearWeight<'a>,
    pub shared_w2: LinearWeight<'a>,
    pub expert_w1: Vec<LinearWeight<'a>>,
    pub expert_w3: Vec<LinearWeight<'a>>,
    pub expert_w2: Vec<LinearWeight<'a>>,
}

/// Validated borrowed weights for the tiny model.
pub struct DeepSeekModel<'a> {
    cfg: DeepSeekConfig,
    embed: LinearWeight<'a>,
    final_norm: Vec<f32>,
    head: LinearWeight<'a>,
    layers: Vec<LayerWeights<'a>>,
    engram_token_map: Vec<i64>,
    engram_multipliers: Vec<i64>,
    engram_pad_id: i64,
    layouts: Vec<k::EngramLayout>,
}

fn scale3(ckpt: &SafetensorsCheckpoint, name: &str) -> Res<[f32; 3]> {
    let v = vec_weight_f32(ckpt, name, 3)?;
    Ok([v[0], v[1], v[2]])
}

impl<'a> DeepSeekModel<'a> {
    /// Build from a checkpoint with Engram inputs derived from config. Models
    /// with Engram layers need a compressed-token map: if the checkpoint has
    /// no legacy `engram_token_map.weight` tensor, use
    /// [`DeepSeekModel::from_checkpoint_with_token_map`].
    pub fn from_checkpoint(ckpt: &'a SafetensorsCheckpoint, cfg: DeepSeekConfig) -> Res<Self> {
        Self::from_checkpoint_with_token_map(ckpt, cfg, None)
    }

    /// Build from a checkpoint, deriving the Engram hash multipliers from
    /// config and using `token_map` (from
    /// [`engram::build_compressed_token_map`], length = config `vocab_size`)
    /// when supplied instead of a legacy `engram_token_map.weight` tensor.
    pub fn from_checkpoint_with_token_map(
        ckpt: &'a SafetensorsCheckpoint,
        cfg: DeepSeekConfig,
        token_map: Option<&[i64]>,
    ) -> Res<Self> {
        cfg.validate()?;
        let dim = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let embed = linear_weight(ckpt, "embed.weight", vocab, dim)?;
        let final_norm = vec_weight_f32(ckpt, "norm.weight", dim)?;
        let head = linear_weight(ckpt, "head.weight", vocab, dim)?;
        let layouts = cfg.engram_layouts();
        for (li, layout) in layouts.iter().enumerate() {
            let expect = cfg.engram_num_embeddings[li];
            if layout.num_embeddings() != expect {
                return Err(cfg_err(format!(
                    "engram layer {} layout rows {} != config num_embeddings {expect}",
                    cfg.engram_layer_ids[li],
                    layout.num_embeddings()
                )));
            }
        }
        // engram inputs: multipliers are derived exactly from config; the
        // compressed-token map comes from the caller or a legacy tensor.
        let (engram_token_map, engram_multipliers, engram_pad_id) = if cfg.engram_layer_ids.is_empty() {
            (Vec::new(), Vec::new(), 0i64)
        } else {
            let multipliers = cfg.engram_hash_multipliers()?;
            let expected_mult = cfg.engram_layer_ids.len() * cfg.engram_max_ngram_size;
            if multipliers.len() != expected_mult {
                return Err(cfg_err(format!(
                    "derived engram multipliers length {} != {expected_mult}",
                    multipliers.len()
                )));
            }
            let token_map = match token_map {
                Some(map) => map.to_vec(),
                None => {
                    let tm_info = ckpt.tensor_info("engram_token_map.weight").map_err(|_| {
                        cfg_err(
                            "engram token map missing: derive it with deepseek::engram::build_compressed_token_map and pass it to DeepSeekModel::from_checkpoint_with_token_map",
                        )
                    })?;
                    if tm_info.dtype != DType::I64 {
                        return Err(cfg_err("engram_token_map.weight must be I64"));
                    }
                    let tm_bytes = ckpt.tensor_bytes("engram_token_map.weight")?;
                    i64_vec(tm_bytes, "engram_token_map.weight")?
                }
            };
            if token_map.len() != vocab {
                return Err(cfg_err(format!(
                    "engram_token_map length {} != vocab {vocab}",
                    token_map.len()
                )));
            }
            let compressed_vocab = cfg.engram_compressed_vocab_size as i64;
            for (i, &v) in token_map.iter().enumerate() {
                if v < 0 || v >= compressed_vocab {
                    return Err(cfg_err(format!(
                        "engram_token_map[{i}] = {v} outside 0..{compressed_vocab}"
                    )));
                }
            }
            if cfg.engram_pad_token_id as usize >= token_map.len() {
                return Err(cfg_err(format!(
                    "engram_pad_token_id {} outside vocab {}",
                    cfg.engram_pad_token_id, vocab
                )));
            }
            let pad = token_map[cfg.engram_pad_token_id as usize];
            (token_map, multipliers, pad)
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("layers.{l}");
            let is_kv_source = cfg.kv_source_layers.contains(&l);
            let is_index_source = cfg.index_source_layers.contains(&l);
            let ratio = cfg.compress_ratios[l];
            let (comp_wkv, comp_wgate, comp_norm) = if is_kv_source && ratio > 1 {
                (
                    Some(linear_weight(ckpt, &format!("{p}.attn.compressor.wkv.weight"), cfg.head_dim, dim)?),
                    Some(linear_weight(ckpt, &format!("{p}.attn.compressor.wgate.weight"), cfg.head_dim, dim)?),
                    Some(vec_weight_f32(ckpt, &format!("{p}.attn.compressor.norm.weight"), cfg.head_dim)?),
                )
            } else if is_kv_source && ratio == 1 {
                // ratio-1 compressor is a plain BF16 projection + norm.
                (
                    Some(linear_weight(ckpt, &format!("{p}.attn.compressor.wkv.weight"), cfg.head_dim, dim)?),
                    None,
                    Some(vec_weight_f32(ckpt, &format!("{p}.attn.compressor.norm.weight"), cfg.head_dim)?),
                )
            } else {
                (None, None, None)
            };
            let (idx_wq_b, idx_wk, idx_k_norm, idx_weights_proj) = if is_index_source {
                (
                    Some(linear_weight(ckpt, &format!("{p}.attn.indexer.wq_b.weight"), cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)?),
                    Some(linear_weight(ckpt, &format!("{p}.attn.indexer.wk.weight"), cfg.index_head_dim, cfg.head_dim)?),
                    Some(vec_weight_f32(ckpt, &format!("{p}.attn.indexer.k_norm.weight"), cfg.index_head_dim)?),
                    Some(linear_weight(ckpt, &format!("{p}.attn.indexer.weights_proj.weight"), cfg.index_n_heads, dim)?),
                )
            } else {
                (None, None, None, None)
            };
            let engram_idx = cfg.engram_layer_ids.iter().position(|&x| x == l);
            let (eng_embed, eng_scales, eng_wkv, eng_qw, eng_kw) = match engram_idx {
                Some(ei) => {
                    let rows = cfg.engram_num_embeddings[ei] as usize;
                    let hd = cfg.engram_head_dim;
                    let e_info = ckpt.tensor_info(&format!("{p}.engram.embed.weight"))?;
                    if e_info.dtype != DType::F8E4M3 || e_info.shape != [rows, hd] {
                        return Err(cfg_err(format!(
                            "engram embed tensor shape {:?} dtype {} != [{rows}, {hd}] F8_E4M3",
                            e_info.shape,
                            e_info.dtype.name()
                        )));
                    }
                    let s_info = ckpt.tensor_info(&format!("{p}.engram.embed.scale"))?;
                    if s_info.dtype != DType::F8E8M0 || s_info.shape != [rows, hd / 32] {
                        return Err(cfg_err("engram embed scale shape/dtype mismatch"));
                    }
                    let n_hash_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
                    (
                        Some(ckpt.tensor_bytes(&format!("{p}.engram.embed.weight"))?),
                        Some(ckpt.tensor_bytes(&format!("{p}.engram.embed.scale"))?),
                        Some(linear_weight(ckpt, &format!("{p}.engram.wkv.weight"), dim * (cfg.hc_mult + 1), n_hash_cols * hd)?),
                        Some(vec_weight_f32(ckpt, &format!("{p}.engram.q_weight"), dim * cfg.hc_mult)?),
                        Some(vec_weight_f32(ckpt, &format!("{p}.engram.k_weight"), dim * cfg.hc_mult)?),
                    )
                }
                None => (None, None, None, None, None),
            };
            let mut expert_w1 = Vec::with_capacity(cfg.num_experts);
            let mut expert_w3 = Vec::with_capacity(cfg.num_experts);
            let mut expert_w2 = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                expert_w1.push(linear_weight(ckpt, &format!("{p}.ffn.experts.{e}.w1.weight"), cfg.moe_intermediate, dim)?);
                expert_w3.push(linear_weight(ckpt, &format!("{p}.ffn.experts.{e}.w3.weight"), cfg.moe_intermediate, dim)?);
                expert_w2.push(linear_weight(ckpt, &format!("{p}.ffn.experts.{e}.w2.weight"), dim, cfg.moe_intermediate)?);
            }
            layers.push(LayerWeights {
                attn_norm: vec_weight_f32(ckpt, &format!("{p}.attn_norm.weight"), dim)?,
                ffn_norm: vec_weight_f32(ckpt, &format!("{p}.ffn_norm.weight"), dim)?,
                hc_attn_fn: f32_view(ckpt.tensor_bytes(&format!("{p}.hc_attn_fn"))?, &format!("{p}.hc_attn_fn"))?,
                hc_attn_base: f32_view(ckpt.tensor_bytes(&format!("{p}.hc_attn_base"))?, &format!("{p}.hc_attn_base"))?,
                hc_attn_scale: scale3(ckpt, &format!("{p}.hc_attn_scale"))?,
                hc_ffn_fn: f32_view(ckpt.tensor_bytes(&format!("{p}.hc_ffn_fn"))?, &format!("{p}.hc_ffn_fn"))?,
                hc_ffn_base: f32_view(ckpt.tensor_bytes(&format!("{p}.hc_ffn_base"))?, &format!("{p}.hc_ffn_base"))?,
                hc_ffn_scale: scale3(ckpt, &format!("{p}.hc_ffn_scale"))?,
                attn_sink: f32_view(ckpt.tensor_bytes(&format!("{p}.attn.attn_sink"))?, &format!("{p}.attn.attn_sink"))?,
                wq_a: linear_weight(ckpt, &format!("{p}.attn.wq_a.weight"), cfg.q_lora_rank, dim)?,
                q_norm: vec_weight_f32(ckpt, &format!("{p}.attn.q_norm.weight"), cfg.q_lora_rank)?,
                wq_b: linear_weight(ckpt, &format!("{p}.attn.wq_b.weight"), cfg.num_heads * cfg.head_dim, cfg.q_lora_rank)?,
                wkv: linear_weight(ckpt, &format!("{p}.attn.wkv.weight"), cfg.head_dim, dim)?,
                kv_norm: vec_weight_f32(ckpt, &format!("{p}.attn.kv_norm.weight"), cfg.head_dim)?,
                wo_a: linear_weight(ckpt, &format!("{p}.attn.wo_a.weight"), cfg.o_groups * cfg.o_lora_rank, cfg.num_heads * cfg.head_dim / cfg.o_groups)?,
                wo_b: linear_weight(ckpt, &format!("{p}.attn.wo_b.weight"), dim, cfg.o_groups * cfg.o_lora_rank)?,
                comp_wkv,
                comp_wgate,
                comp_norm,
                idx_wq_b,
                idx_wk,
                idx_k_norm,
                idx_weights_proj,
                engram_embed: eng_embed,
                engram_embed_scales: eng_scales,
                engram_wkv: eng_wkv,
                engram_q_weight: eng_qw,
                engram_k_weight: eng_kw,
                gate_weight: vec_weight_f32(ckpt, &format!("{p}.ffn.gate.weight"), cfg.num_experts * dim)?,
                gate_bias: vec_weight_f32(ckpt, &format!("{p}.ffn.gate.bias"), cfg.num_experts)?,
                shared_w1: linear_weight(ckpt, &format!("{p}.ffn.shared_experts.w1.weight"), cfg.moe_intermediate * cfg.n_shared_experts, dim)?,
                shared_w3: linear_weight(ckpt, &format!("{p}.ffn.shared_experts.w3.weight"), cfg.moe_intermediate * cfg.n_shared_experts, dim)?,
                shared_w2: linear_weight(ckpt, &format!("{p}.ffn.shared_experts.w2.weight"), dim, cfg.moe_intermediate * cfg.n_shared_experts)?,
                expert_w1,
                expert_w3,
                expert_w2,
            });
        }
        Ok(Self {
            cfg,
            embed,
            final_norm,
            head,
            layers,
            engram_token_map,
            engram_multipliers,
            engram_pad_id,
            layouts,
        })
    }

    pub fn config(&self) -> &DeepSeekConfig {
        &self.cfg
    }

    /// Derived Engram inputs carried by this checkpoint (see module docs).
    pub fn engram_token_map(&self) -> &[i64] {
        &self.engram_token_map
    }

    pub fn engram_multipliers(&self) -> &[i64] {
        &self.engram_multipliers
    }

    pub fn engram_layouts(&self) -> &[k::EngramLayout] {
        &self.layouts
    }

    pub fn new_scratch(&self) -> DeepSeekScratch {
        DeepSeekScratch::new(&self.cfg)
    }

    pub fn new_state(&self, max_seq: usize) -> Res<DeepSeekState> {
        Ok(DeepSeekState::new(&self.cfg, max_seq))
    }
}

/// Per-layer cache state for the sequential tiny forward.
pub struct LayerState {
    /// Window KV history `[tokens, head_dim]` (post-RoPE, post act-quant).
    pub window_kv: Vec<f32>,
    /// Compressor partial-group kv slots `[ratio, head_dim]`.
    pub comp_kv_state: Vec<f32>,
    /// Compressor partial-group score slots `[ratio, head_dim]`.
    pub comp_score_state: Vec<f32>,
}

impl LayerState {
    fn new(cfg: &DeepSeekConfig, l: usize) -> Self {
        let ratio = cfg.compress_ratios[l];
        Self {
            window_kv: Vec::new(),
            comp_kv_state: if ratio > 1 { vec![0.0; ratio * cfg.head_dim] } else { Vec::new() },
            comp_score_state: if ratio > 1 {
                vec![f32::NEG_INFINITY; ratio * cfg.head_dim]
            } else {
                Vec::new()
            },
        }
    }
}

/// Single-sequence state shared across chunks (split prefill supported).
pub struct DeepSeekState {
    pub len: usize,
    pub max_seq: usize,
    layers: Vec<LayerState>,
    /// Compressed KV shared cache `[groups, head_dim]` (post-RoPE/quant).
    pub compress_kv: Vec<f32>,
    /// Indexer key cache `[groups, index_head_dim]`.
    pub index_k: Vec<f32>,
    /// Engram compressed-token history (oldest first).
    pub engram_history: Vec<Vec<i64>>,
    /// Scratch published by the index-source layer for the current token.
    pub shared_topk: Vec<i32>,
    pub shared_candidates: Vec<bool>,
}

impl DeepSeekState {
    pub fn new(cfg: &DeepSeekConfig, max_seq: usize) -> Self {
        Self {
            len: 0,
            max_seq,
            layers: (0..cfg.num_layers).map(|l| LayerState::new(cfg, l)).collect(),
            compress_kv: Vec::new(),
            index_k: Vec::new(),
            engram_history: vec![Vec::new(); cfg.engram_layer_ids.len()],
            shared_topk: Vec::new(),
            shared_candidates: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        for l in &mut self.layers {
            l.window_kv.clear();
            l.comp_kv_state.fill(0.0);
            l.comp_score_state.fill(f32::NEG_INFINITY);
        }
        self.compress_kv.clear();
        self.index_k.clear();
        for h in &mut self.engram_history {
            h.clear();
        }
        self.shared_topk.clear();
        self.shared_candidates.clear();
    }
}

pub struct DeepSeekScratch {
    h: Vec<f32>,
    residual: Vec<f32>,
    post_out: Vec<f32>,
    xin: Vec<f32>,
    buf_a: Vec<f32>,
    mix: Vec<f32>,
    pre_mix: Vec<f32>,
    attn_pre: Vec<f32>,
    indices: Vec<u32>,
    weights: Vec<f32>,
    router_scores: Vec<f32>,
    hash_ids: Vec<u64>,
    eng_in: Vec<f32>,
}

impl DeepSeekScratch {
    fn new(cfg: &DeepSeekConfig) -> Self {
        let hc = cfg.hc_mult;
        let dim = cfg.hidden_size;
        let maxd = dim.max(cfg.head_dim).max(cfg.num_heads * cfg.head_dim).max(cfg.q_lora_rank);
        Self {
            h: vec![0.0; hc * dim],
            residual: vec![0.0; hc * dim],
            post_out: vec![0.0; hc * dim],
            xin: vec![0.0; maxd.max(dim * (hc + 1))],
            buf_a: vec![0.0; maxd.max(cfg.moe_intermediate * cfg.n_shared_experts).max(dim * (hc + 1))],
            mix: vec![0.0; (2 + hc) * hc],
            pre_mix: vec![0.0; hc],
            attn_pre: vec![0.0; hc],
            indices: vec![0; cfg.num_experts_per_tok],
            weights: vec![0.0; cfg.num_experts_per_tok],
            router_scores: vec![0.0; cfg.num_experts],
            hash_ids: vec![0; (cfg.engram_max_ngram_size.saturating_sub(1)) * cfg.engram_n_heads.max(1)],
            eng_in: vec![0.0; (cfg.engram_max_ngram_size.saturating_sub(1)) * cfg.engram_n_heads.max(1) * cfg.engram_head_dim.max(1)],
        }
    }
}

impl<'a> DeepSeekModel<'a> {
    fn matvec(w: &LinearWeight, x: &[f32], y: &mut [f32], rows: usize, cols: usize) -> Res<()> {
        w.matvec(x, y, rows, cols).map_err(|e| CoreError::Kernel(e.to_string()))
    }

    fn hc_mixes(
        &self,
        h: &[f32],
        fn_w: &[f32],
        scale: &[f32; 3],
        base: &[f32],
        sc: &mut DeepSeekScratch,
        pre: &mut [f32],
        post: &mut [f32],
        comb: &mut [f32],
    ) -> Res<()> {
        let cfg = &self.cfg;
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        // normalized projection: mixes = linear(x_flat, fn) * rsqrt(mean(x^2)+eps)
        let mut ss = 0.0f32;
        for &v in h {
            ss += v * v;
        }
        let rsqrt = (ss / hc_dim as f32 + cfg.rms_eps).sqrt().recip();
        let mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult;
        let mut proj = vec![0.0f32; mix_hc];
        k::f32_matvec(fn_w, mix_hc, hc_dim, h, &mut proj).map_err(CoreError::Kernel)?;
        for i in 0..mix_hc {
            sc.mix[i] = proj[i] * rsqrt;
        }
        k::hc_split_sinkhorn(
            &sc.mix[..mix_hc],
            scale,
            base,
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
            pre,
            post,
            comb,
        );
        Ok(())
    }

    /// Run one token; appends KV/state and writes `[vocab]` logits.
    pub fn forward_token(
        &self,
        state: &mut DeepSeekState,
        token: u32,
        logits_out: &mut [f32],
        sc: &mut DeepSeekScratch,
    ) -> Res<()> {
        let cfg = &self.cfg;
        if token as usize >= cfg.vocab_size {
            return Err(CoreError::InvalidToken { token, vocab: cfg.vocab_size });
        }
        if logits_out.len() != cfg.vocab_size {
            return Err(cfg_err("logits length != vocab_size"));
        }
        if state.len >= state.max_seq {
            return Err(CoreError::ContextOverflow {
                used: state.len,
                requested: 1,
                capacity: state.max_seq,
            });
        }
        let pos = state.len;
        let dim = cfg.hidden_size;
        let hc = cfg.hc_mult;
        // embedding expanded to hc copies
        let mut emb = vec![0.0f32; dim];
        // embed weight is [vocab, dim]: slice its row via a temporary view
        {
            // Direct row extraction per dtype:
            match self.embed {
                LinearWeight::F32(w) => {
                    emb.copy_from_slice(&w[token as usize * dim..(token as usize + 1) * dim]);
                }
                LinearWeight::BF16(b) => {
                    for c in 0..dim {
                        let off = (token as usize * dim + c) * 2;
                        emb[c] = k::bf16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]));
                    }
                }
                LinearWeight::Fp8Block { weight, scales } => {
                    // dequantize just this row (32x32 block rows may span scratch rows)
                    let mut row_out = vec![0.0f32; dim];
                    let sb = dim / 32;
                    let rb = token as usize / 32;
                    for cb in 0..sb {
                        let s = k::e8m0_to_f32(scales[rb * sb + cb]);
                        for c in 0..32 {
                            row_out[cb * 32 + c] =
                                k::e4m3fn_to_f32(weight[token as usize * dim + cb * 32 + c]) * s;
                        }
                    }
                    emb = row_out;
                }
                LinearWeight::Fp4Packed { packed, scales } => {
                    let mut row_out = vec![0.0f32; dim];
                    for kb in 0..dim / 32 {
                        let s = k::e8m0_to_f32(scales[token as usize * (dim / 32) + kb]);
                        for j in 0..16 {
                            let byte = packed[token as usize * (dim / 2) + kb * 16 + j];
                            row_out[kb * 32 + 2 * j] = k::FP4_TABLE[(byte & 0x0f) as usize] * s;
                            row_out[kb * 32 + 2 * j + 1] = k::FP4_TABLE[(byte >> 4) as usize] * s;
                        }
                    }
                    emb = row_out;
                }
            }
        }
        for s in 0..hc {
            sc.h[s * dim..(s + 1) * dim].copy_from_slice(&emb);
        }
        // engram compressed history push (shared by all engram layers)
        let compressed = if cfg.engram_layer_ids.is_empty() {
            0
        } else {
            self.engram_token_map[token as usize]
        };
        // per-layer pre_mix starts as identity (stream 0) for every token,
        // matching Transformer.forward creating it per call.
        sc.pre_mix[0] = 1.0;
        for i in 1..hc {
            sc.pre_mix[i] = 0.0;
        }

        for l in 0..cfg.num_layers {
            let lw = &self.layers[l];
            // Engram injection before the block
            if let Some(ei) = cfg.engram_layer_ids.iter().position(|&x| x == l) {
                let layout = &self.layouts[ei];
                let hist = &mut state.engram_history[ei];
                hist.push(compressed);
                let mult_off = ei * cfg.engram_max_ngram_size;
                k::engram_hash_ids(
                    hist,
                    &self.engram_multipliers[mult_off..mult_off + cfg.engram_max_ngram_size],
                    layout,
                    self.engram_pad_id,
                    &mut sc.hash_ids[..layout.n_hash_cols()],
                );
                // lookup rows -> flattened embeddings
                let rows = cfg.engram_num_embeddings[ei] as usize;
                let hd = cfg.engram_head_dim;
                let embed_bytes = lw.engram_embed.expect("engram embed");
                let embed_scales = lw.engram_embed_scales.expect("engram scales");
                for (col, &row) in sc.hash_ids[..layout.n_hash_cols()].iter().enumerate() {
                    assert!((row as usize) < rows, "engram hash row {row} out of range");
                    let base = row as usize * hd;
                    let sb = hd / 32;
                    let sbase = row as usize * sb;
                    for cb in 0..sb {
                        let s = k::e8m0_to_f32(embed_scales[sbase + cb]);
                        for c in 0..32 {
                            sc.eng_in[col * hd + cb * 32 + c] =
                                k::e4m3fn_to_f32(embed_bytes[base + cb * 32 + c]) * s;
                        }
                    }
                }
                let ncol = layout.n_hash_cols();
                let wkv_out = &mut sc.buf_a[..dim * (hc + 1)];
                Self::matvec(
                    lw.engram_wkv.as_ref().unwrap(),
                    &sc.eng_in[..ncol * hd],
                    wkv_out,
                    dim * (hc + 1),
                    ncol * hd,
                )?;
                let (key, value) = wkv_out.split_at(hc * dim);
                let value = value.to_vec();
                let qw = lw.engram_q_weight.as_ref().unwrap();
                let kw = lw.engram_k_weight.as_ref().unwrap();
                let weight: Vec<f32> = qw.iter().zip(kw.iter()).map(|(a, b)| a * b).collect();
                let mut key_owned = key.to_vec();
                k::engram_gate_in_place(&mut sc.h[..hc * dim], &key_owned, &value, &weight, hc, dim, cfg.rms_eps);
                let _ = &mut key_owned;
            }

            // --- attention sub-block ---
            sc.residual[..hc * dim].copy_from_slice(&sc.h[..hc * dim]);
            let mut attn_pre2 = vec![0.0f32; hc];
            let mut attn_post2 = vec![0.0f32; hc];
            let mut attn_comb2 = vec![0.0f32; hc * hc];
            let h_snapshot: Vec<f32> = sc.residual[..hc * dim].to_vec();
            self.hc_mixes(
                &h_snapshot,
                &lw.hc_attn_fn,
                &lw.hc_attn_scale,
                &lw.hc_attn_base,
                sc,
                &mut attn_pre2,
                &mut attn_post2,
                &mut attn_comb2,
            )?;
            sc.attn_pre[..hc].copy_from_slice(&attn_pre2);
            k::hc_pre(&sc.residual[..hc * dim], &sc.pre_mix[..hc], dim, &mut sc.xin[..dim]);
            let xin = sc.xin[..dim].to_vec();
            let mut xin_norm = vec![0.0f32; dim];
            k::rms_norm(&xin, &lw.attn_norm, cfg.rms_eps, &mut xin_norm);
            let attn_out = self.attention(l, lw, state, &xin_norm, pos, sc)?;
            k::hc_post(&attn_out, &sc.residual[..hc * dim], &attn_post2, &attn_comb2, dim, &mut sc.post_out[..hc * dim]);
            sc.h[..hc * dim].copy_from_slice(&sc.post_out[..hc * dim]);

            // --- FFN sub-block ---
            sc.residual[..hc * dim].copy_from_slice(&sc.h[..hc * dim]);
            let mut ffn_pre = vec![0.0f32; hc];
            let mut ffn_post = vec![0.0f32; hc];
            let mut ffn_comb = vec![0.0f32; hc * hc];
            let h_snapshot: Vec<f32> = sc.residual[..hc * dim].to_vec();
            self.hc_mixes(
                &h_snapshot,
                &lw.hc_ffn_fn,
                &lw.hc_ffn_scale,
                &lw.hc_ffn_base,
                sc,
                &mut ffn_pre,
                &mut ffn_post,
                &mut ffn_comb,
            )?;
            k::hc_pre(&sc.residual[..hc * dim], &sc.attn_pre[..hc], dim, &mut sc.xin[..dim]);
            let xin2 = sc.xin[..dim].to_vec();
            let mut xin2_norm = vec![0.0f32; dim];
            k::rms_norm(&xin2, &lw.ffn_norm, cfg.rms_eps, &mut xin2_norm);
            let moe_out = self.moe(lw, &xin2_norm, sc)?;
            k::hc_post(&moe_out, &sc.residual[..hc * dim], &ffn_post, &ffn_comb, dim, &mut sc.post_out[..hc * dim]);
            sc.h[..hc * dim].copy_from_slice(&sc.post_out[..hc * dim]);
            sc.pre_mix[..hc].copy_from_slice(&ffn_pre);
        }
        // final collapse + norm + head
        k::hc_pre(&sc.h[..hc * dim], &sc.pre_mix[..hc], dim, &mut sc.xin[..dim]);
        let fin = sc.xin[..dim].to_vec();
        let mut fin_norm = vec![0.0f32; dim];
        k::rms_norm(&fin, &self.final_norm, cfg.rms_eps, &mut fin_norm);
        Self::matvec(&self.head, &fin_norm, logits_out, cfg.vocab_size, dim)?;
        state.len += 1;
        Ok(())
    }

    fn attention(
        &self,
        l: usize,
        lw: &LayerWeights,
        state: &mut DeepSeekState,
        x: &[f32],
        pos: usize,
        sc: &mut DeepSeekScratch,
    ) -> Res<Vec<f32>> {
        let cfg = &self.cfg;
        let dim = cfg.hidden_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_heads;
        let ratio = cfg.compress_ratios[l];
        let (theta, original) = if ratio > 0 {
            (cfg.compress_rope_theta, cfg.original_seq_len)
        } else {
            (cfg.rope_theta, 0.0)
        };
        // qr = q_norm(wq_a(x))
        let mut qr_raw = vec![0.0f32; cfg.q_lora_rank];
        Self::matvec(&lw.wq_a, x, &mut qr_raw, cfg.q_lora_rank, dim)?;
        let mut qr = vec![0.0f32; cfg.q_lora_rank];
        k::rms_norm(&qr_raw, &lw.q_norm, cfg.rms_eps, &mut qr);
        // q per head
        let mut q = vec![0.0f32; nh * hd];
        Self::matvec(&lw.wq_b, &qr, &mut q, nh * hd, cfg.q_lora_rank)?;
        for h in 0..nh {
            k::rope_last(&mut q[h * hd..(h + 1) * hd], cfg.rope_head_dim, pos, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
        }
        // window kv latent
        let mut kv_lat = vec![0.0f32; hd];
        Self::matvec(&lw.wkv, x, &mut kv_lat, hd, dim)?;
        let mut kv_normed = vec![0.0f32; hd];
        k::rms_norm(&kv_lat, &lw.kv_norm, cfg.rms_eps, &mut kv_normed);
        k::rope_last(&mut kv_normed, cfg.rope_head_dim, pos, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
        k::act_quant_fp8_dequant(&mut kv_normed);
        state.layers[l].window_kv.extend_from_slice(&kv_normed);

        // compressed KV + indexer
        let mut compress_idxs: Vec<i32> = Vec::new();
        if ratio > 0 {
            let is_kv_source = cfg.kv_source_layers.contains(&l);
            let is_index_source = cfg.index_source_layers.contains(&l);
            let mut latent: Option<Vec<f32>> = None;
            if is_kv_source {
                latent = self.compressor(l, lw, state, x, pos, sc)?;
                // indexer owns-k append happens inside indexer step below
                // (needs pre-RoPE latent), so keep a clone pre-rope.
            }
            let latent_pre_rope = latent.clone();
            if is_index_source {
                compress_idxs = self.indexer(l, lw, state, x, &qr, latent_pre_rope.as_deref(), pos, sc)?;
                state.shared_topk = compress_idxs.clone();
            } else {
                compress_idxs = state.shared_topk.clone();
            }
            if let Some(mut lat) = latent {
                let group_first = pos + 1 - ratio;
                k::rope_last(&mut lat, cfg.rope_head_dim, group_first, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
                k::act_quant_fp4_dequant_e4m3(&mut lat, 16);
                state.compress_kv.extend_from_slice(&lat);
            }
        }

        // sparse attention per head over window values + compressed values
        let win_start = pos.saturating_sub(cfg.sliding_window - 1);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut o = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut m = f32::NEG_INFINITY;
            let mut sum = 0.0f32;
            let mut acc = vec![0.0f32; hd];
            let visit = |kv_row: &[f32], acc: &mut Vec<f32>, m: &mut f32, sum: &mut f32| {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * kv_row[d];
                }
                let s = dot * scale;
                if s > *m {
                    let alpha = if *m == f32::NEG_INFINITY { 0.0 } else { (*m - s).exp() };
                    for a in acc.iter_mut() {
                        *a *= alpha;
                    }
                    *sum *= alpha;
                    *m = s;
                }
                let w = (s - *m).exp();
                *sum += w;
                for d in 0..hd {
                    acc[d] += w * kv_row[d];
                }
            };
            for p in win_start..=pos {
                let row = &state.layers[l].window_kv[p * hd..(p + 1) * hd];
                let row = row.to_vec();
                visit(&row, &mut acc, &mut m, &mut sum);
            }
            for &ci in &compress_idxs {
                if ci < 0 {
                    continue;
                }
                let base = ci as usize * hd;
                if base + hd > state.compress_kv.len() {
                    continue;
                }
                let row = state.compress_kv[base..base + hd].to_vec();
                visit(&row, &mut acc, &mut m, &mut sum);
            }
            if m.is_finite() {
                let sink_w = (lw.attn_sink[h] - m).exp();
                let denom = sum + sink_w;
                if denom > 0.0 {
                    for d in 0..hd {
                        o[h * hd + d] = acc[d] / denom;
                    }
                }
            }
        }
        // inverse rope on output tail
        for h in 0..nh {
            k::rope_last_inverse(&mut o[h * hd..(h + 1) * hd], cfg.rope_head_dim, pos, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
        }
        // grouped wo_a
        let per_group_in = nh * hd / cfg.o_groups;
        let hpg = nh / cfg.o_groups;
        let mut grouped = vec![0.0f32; cfg.o_groups * cfg.o_lora_rank];
        for g in 0..cfg.o_groups {
            let mut gin = o[g * hpg * hd..(g + 1) * hpg * hd].to_vec();
            k::act_quant_fp8_dequant(&mut gin);
            // wo_a rows for group g: out rows are [groups*o_lora, per_group_in];
            // row (g*o_lora + r) operates on group g inputs only.
            let w = lw.wo_a;
            match w {
                LinearWeight::F32(_) | LinearWeight::BF16(_) | LinearWeight::Fp8Block { .. } => {
                    // generic per-group matvec via a row-sliced view is not
                    // available for block formats; use dequantized rows.
                    let full = self.dequant_rows(&w, cfg.o_groups * cfg.o_lora_rank, per_group_in, g * cfg.o_lora_rank, (g + 1) * cfg.o_lora_rank)?;
                    k::f32_matvec(&full, cfg.o_lora_rank, per_group_in, &gin, &mut grouped[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]).map_err(CoreError::Kernel)?;
                }
                LinearWeight::Fp4Packed { .. } => {
                    let full = self.dequant_rows(&w, cfg.o_groups * cfg.o_lora_rank, per_group_in, g * cfg.o_lora_rank, (g + 1) * cfg.o_lora_rank)?;
                    k::f32_matvec(&full, cfg.o_lora_rank, per_group_in, &gin, &mut grouped[g * cfg.o_lora_rank..(g + 1) * cfg.o_lora_rank]).map_err(CoreError::Kernel)?;
                }
            }
        }
        let mut out = vec![0.0f32; dim];
        Self::matvec(&lw.wo_b, &grouped, &mut out, dim, cfg.o_groups * cfg.o_lora_rank)?;
        Ok(out)
    }

    fn dequant_rows(&self, w: &LinearWeight, rows: usize, cols: usize, r0: usize, r1: usize) -> Res<Vec<f32>> {
        // Tiny-model helper: dequantize a row range via one-hot matvec rows
        // only for F32/BF16; for block formats build from block dequant of
        // the containing 32-row block is unnecessary since matvec per row
        // via unit vectors is O(cols) each and dims are tiny in tests, but
        // real dims would be wasteful. Use direct per-format row extraction.
        let mut out = vec![0.0f32; (r1 - r0) * cols];
        match w {
            LinearWeight::F32(f) => {
                out.copy_from_slice(&f[r0 * cols..r1 * cols]);
            }
            LinearWeight::BF16(b) => {
                for r in r0..r1 {
                    for c in 0..cols {
                        let off = (r * cols + c) * 2;
                        out[(r - r0) * cols + c] = k::bf16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]));
                    }
                }
            }
            LinearWeight::Fp8Block { weight, scales } => {
                let sb = cols / 32;
                for r in r0..r1 {
                    let rb = r / 32;
                    for cb in 0..sb {
                        let s = k::e8m0_to_f32(scales[rb * sb + cb]);
                        for c in 0..32 {
                            out[(r - r0) * cols + cb * 32 + c] =
                                k::e4m3fn_to_f32(weight[r * cols + cb * 32 + c]) * s;
                        }
                    }
                }
            }
            LinearWeight::Fp4Packed { packed, scales } => {
                let kb_total = cols / 32;
                for r in r0..r1 {
                    for kb in 0..kb_total {
                        let s = k::e8m0_to_f32(scales[r * kb_total + kb]);
                        for j in 0..16 {
                            let byte = packed[r * (cols / 2) + kb * 16 + j];
                            out[(r - r0) * cols + kb * 32 + 2 * j] = k::FP4_TABLE[(byte & 0x0f) as usize] * s;
                            out[(r - r0) * cols + kb * 32 + 2 * j + 1] = k::FP4_TABLE[(byte >> 4) as usize] * s;
                        }
                    }
                }
            }
        }
        let _ = rows;
        Ok(out)
    }

    fn compressor(
        &self,
        l: usize,
        lw: &LayerWeights,
        state: &mut DeepSeekState,
        x: &[f32],
        pos: usize,
        _sc: &mut DeepSeekScratch,
    ) -> Res<Option<Vec<f32>>> {
        let cfg = &self.cfg;
        let dim = cfg.hidden_size;
        let hd = cfg.head_dim;
        let ratio = cfg.compress_ratios[l];
        let wkv = lw.comp_wkv.as_ref().expect("compressor wkv");
        if ratio == 1 {
            let mut kv = vec![0.0f32; hd];
            Self::matvec(wkv, x, &mut kv, hd, dim)?;
            let mut normed = vec![0.0f32; hd];
            k::rms_norm(&kv, lw.comp_norm.as_ref().unwrap(), cfg.rms_eps, &mut normed);
            return Ok(Some(normed));
        }
        let mut kv = vec![0.0f32; hd];
        Self::matvec(wkv, x, &mut kv, hd, dim)?;
        let mut score = vec![0.0f32; hd];
        Self::matvec(lw.comp_wgate.as_ref().unwrap(), x, &mut score, hd, dim)?;
        let slot = pos % ratio;
        let st = &mut state.layers[l];
        st.comp_kv_state[slot * hd..(slot + 1) * hd].copy_from_slice(&kv);
        st.comp_score_state[slot * hd..(slot + 1) * hd].copy_from_slice(&score);
        if !(pos + 1).is_multiple_of(ratio) {
            return Ok(None);
        }
        let mut pooled = vec![0.0f32; hd];
        k::compressor_pool(
            &st.comp_kv_state.clone(),
            &st.comp_score_state.clone(),
            ratio,
            hd,
            &mut pooled,
        );
        // Reference returns norm(wkv pooled)? Compressor.forward applies
        // self.norm after pooling (see tail of forward).
        let mut normed = vec![0.0f32; hd];
        k::rms_norm(&pooled, lw.comp_norm.as_ref().unwrap(), cfg.rms_eps, &mut normed);
        Ok(Some(normed))
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer(
        &self,
        l: usize,
        lw: &LayerWeights,
        state: &mut DeepSeekState,
        x: &[f32],
        qr: &[f32],
        latent: Option<&[f32]>,
        pos: usize,
        _sc: &mut DeepSeekScratch,
    ) -> Res<Vec<i32>> {
        let cfg = &self.cfg;
        let ratio = cfg.compress_ratios[l];
        let theta = cfg.compress_rope_theta;
        let original = cfg.original_seq_len;
        let is_kv_source = cfg.kv_source_layers.contains(&l);
        // append index key when a group latent is available and we own k
        if is_kv_source {
            if let Some(lat) = latent {
                let group_first = pos + 1 - ratio;
                let mut kk = vec![0.0f32; cfg.index_head_dim];
                Self::matvec(lw.idx_wk.as_ref().unwrap(), lat, &mut kk, cfg.index_head_dim, cfg.head_dim)?;
                let mut kn = vec![0.0f32; cfg.index_head_dim];
                k::rms_norm(&kk, lw.idx_k_norm.as_ref().unwrap(), cfg.rms_eps, &mut kn);
                k::rope_last(&mut kn, cfg.rope_head_dim.min(cfg.index_head_dim), group_first, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
                k::act_quant_fp4_dequant_e8m0(&mut kn);
                state.index_k.extend_from_slice(&kn);
            }
        }
        let visible = ((pos + 1) / ratio).min(state.index_k.len() / cfg.index_head_dim.max(1));
        if visible == 0 {
            return Ok(Vec::new());
        }
        // indexer queries
        let mut iq = vec![0.0f32; cfg.index_n_heads * cfg.index_head_dim];
        Self::matvec(lw.idx_wq_b.as_ref().unwrap(), qr, &mut iq, cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank)?;
        for h in 0..cfg.index_n_heads {
            k::rope_last(&mut iq[h * cfg.index_head_dim..(h + 1) * cfg.index_head_dim], cfg.rope_head_dim.min(cfg.index_head_dim), pos, theta, original, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);
        }
        k::act_quant_fp4_dequant_e8m0(&mut iq);
        // weights
        let mut wrow = vec![0.0f32; cfg.index_n_heads];
        Self::matvec(lw.idx_weights_proj.as_ref().unwrap(), x, &mut wrow, cfg.index_n_heads, cfg.hidden_size)?;
        let wscale = (cfg.index_head_dim as f32).sqrt().recip() * (cfg.index_n_heads as f32).sqrt().recip();
        for w in wrow.iter_mut() {
            *w *= wscale;
        }
        let npos_total = state.index_k.len() / cfg.index_head_dim;
        let mut scores = vec![f32::NEG_INFINITY; npos_total];
        if visible > 0 {
            let mut sc = vec![0.0f32; visible];
            k::indexer_scores(&iq, &state.index_k[..visible * cfg.index_head_dim], &wrow, cfg.index_n_heads, cfg.index_head_dim, &mut sc);
            scores[..visible].copy_from_slice(&sc);
        }
        let is_candidate_source = cfg.candidate_source_layer == l as i32;
        let uses_candidates = cfg.candidate_source_layer >= 0 && (cfg.candidate_source_layer as usize) < l;
        if is_candidate_source && cfg.candidate_block_size > 0 {
            let mut mask = vec![false; npos_total];
            k::select_candidate_blocks(&scores, visible, cfg.candidate_topk_blocks, cfg.candidate_block_size, &mut mask);
            state.shared_candidates = mask;
        } else if uses_candidates {
            for i in 0..scores.len() {
                if !state.shared_candidates.get(i).copied().unwrap_or(false) {
                    scores[i] = f32::NEG_INFINITY;
                }
            }
        }
        let mut out = vec![-1i32; cfg.index_topk];
        k::indexer_topk(&scores, visible, cfg.index_topk, &mut out);
        Ok(out)
    }

    fn moe(&self, lw: &LayerWeights, x: &[f32], sc: &mut DeepSeekScratch) -> Res<Vec<f32>> {
        let cfg = &self.cfg;
        let dim = cfg.hidden_size;
        let inter = cfg.moe_intermediate;
        k::sqrtsoftplus_gate(
            x,
            &lw.gate_weight,
            &lw.gate_bias,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.gate_temp,
            cfg.norm_topk_prob,
            cfg.route_scale,
            &mut sc.indices,
            &mut sc.weights,
            &mut sc.router_scores,
        );
        let mut out = vec![0.0f32; dim];
        // shared expert(s): storage is [inter*n_shared, dim] etc.
        let sinter = inter * cfg.n_shared_experts.max(1);
        let mut sgate = vec![0.0f32; sinter];
        let mut sup = vec![0.0f32; sinter];
        Self::matvec(&lw.shared_w1, x, &mut sgate, sinter, dim)?;
        Self::matvec(&lw.shared_w3, x, &mut sup, sinter, dim)?;
        for i in 0..sinter {
            sgate[i] = k::swiglu_clamped(sgate[i], sup[i], cfg.swiglu_limit);
        }
        Self::matvec(&lw.shared_w2, &sgate, &mut out, dim, sinter)?;
        // routed experts (weight applied between silu*up and down, per Expert.forward)
        for slot in 0..cfg.num_experts_per_tok {
            let e = sc.indices[slot] as usize;
            let w = sc.weights[slot];
            let mut g = vec![0.0f32; inter];
            let mut u = vec![0.0f32; inter];
            Self::matvec(&lw.expert_w1[e], x, &mut g, inter, dim)?;
            Self::matvec(&lw.expert_w3[e], x, &mut u, inter, dim)?;
            for i in 0..inter {
                g[i] = k::swiglu_clamped(g[i], u[i], cfg.swiglu_limit) * w;
            }
            let mut eo = vec![0.0f32; dim];
            Self::matvec(&lw.expert_w2[e], &g, &mut eo, dim, inter)?;
            for i in 0..dim {
                out[i] += eo[i];
            }
        }
        Ok(out)
    }

    /// Convenience: fresh scratch per call is avoided by callers via
    /// [`Self::forward_token`]; this wrapper runs a whole token chunk
    /// sequentially and returns last-position logits.
    pub fn forward_chunk(&self, state: &mut DeepSeekState, tokens: &[u32], logits_out: &mut [f32]) -> Res<()> {
        let mut sc = DeepSeekScratch::new(&self.cfg);
        for &tok in tokens {
            self.forward_token(state, tok, logits_out, &mut sc)?;
        }
        Ok(())
    }
}
