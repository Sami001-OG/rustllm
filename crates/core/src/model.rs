use crate::config::ModelConfig;
use crate::error::{CoreError, GgufError};
use crate::gguf::{AlignmentPolicy, GgufFile, TensorView};
use crate::packfile::{eligible_jobs, try_map_pack_file, MappedPackFile};
use rustllm_kernels::packed::{pack_tensor, PackedTensorData};
use rustllm_kernels::MatWeight;
use std::collections::HashMap;
use std::path::Path;

/// Borrowed references to all weights of one transformer block.
pub struct LayerWeights<'m> {
    pub attn_norm: &'m [f32],
    pub ffn_norm: &'m [f32],
    pub attn_q: MatWeight<'m>,
    pub attn_k: MatWeight<'m>,
    pub attn_v: MatWeight<'m>,
    pub attn_output: MatWeight<'m>,
    pub ffn_gate: MatWeight<'m>,
    pub ffn_up: MatWeight<'m>,
    pub ffn_down: MatWeight<'m>,
}

/// Borrowed, validated weight handles for the whole model. Building this
/// structure performs no weight copies; `MatWeight` only points into the mmap.
pub struct ModelWeights<'m> {
    pub token_embd: TensorView<'m>,
    pub token_embd_mat: MatWeight<'m>,
    pub output_norm: &'m [f32],
    pub output: MatWeight<'m>,
    pub output_is_tied: bool,
    pub layers: Vec<LayerWeights<'m>>,
}

/// Weight-repacking policy at model load time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RepackMode {
    /// Repack supported projection tensors (currently Q4_K) into cache-optimal
    /// 4-row interleaved blocks; decode uses the packed kernels while prefill
    /// and F32-dequant reference mode keep using the zero-copy GGUF rows.
    #[default]
    Auto,
    /// Keep every tensor as a zero-copy GGUF view (no extra memory).
    Off,
}

/// A loaded GGUF model: memory map + validated hyper-parameters.
enum PackedStore {
    None,
    Memory(HashMap<String, PackedTensorData>),
    /// Offline `.rustllm-pack` sidecar mapped read-only (no duplicate
    /// resident weight buffers; raw GGUF weight pages are never touched for
    /// packed tensors).
    Mapped(MappedPackFile),
}

pub struct Model {
    gguf: GgufFile,
    config: ModelConfig,
    packed: PackedStore,
    repacked_bytes: usize,
}

impl Model {
    /// Memory-map a GGUF v3 model and extract its configuration.
    ///
    /// `AlignmentPolicy::Gguf` accepts standard GGUF alignment (32 bytes by
    /// default) while recording whether weights are 64-byte cache-line aligned;
    /// `AlignmentPolicy::Require64` rejects files whose tensor data section or
    /// tensor offsets are not 64-byte aligned.
    pub fn load(path: impl AsRef<Path>, policy: AlignmentPolicy) -> Result<Self, CoreError> {
        Self::load_with_repack(path, policy, RepackMode::Auto)
    }

    /// Memory-map a GGUF model with an explicit weight-repacking policy.
    pub fn load_with_repack(
        path: impl AsRef<Path>,
        policy: AlignmentPolicy,
        repack: RepackMode,
    ) -> Result<Self, CoreError> {
        let path = path.as_ref();
        let gguf = GgufFile::open(path, policy)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        let mut packed = PackedStore::None;
        let mut repacked_bytes = 0usize;
        if repack != RepackMode::Off {
            // Prefer a valid offline sidecar next to the model: it is mapped
            // read-only, avoiding resident duplicate packed buffers and load
            // time. Fall back to in-memory repacking when absent/stale.
            let sidecar = crate::packfile::default_pack_path(path);
            match try_map_pack_file(&sidecar, path, &gguf) {
                Ok(Some(mapped)) => {
                    repacked_bytes = mapped.packed_bytes;
                    packed = PackedStore::Mapped(mapped);
                }
                _ => {
                    let jobs = eligible_jobs(&gguf);
                    let mut map: HashMap<String, PackedTensorData> = HashMap::new();
                    for (name, ty, rows, cols) in jobs {
                        let data = gguf
                            .tensor(&name)
                            .ok_or_else(|| CoreError::Config(format!("missing tensor `{name}`")))?
                            .data();
                        let packed_data =
                            pack_tensor(ty, data, rows, cols).map_err(CoreError::Kernel)?;
                        repacked_bytes += packed_data.byte_len();
                        map.insert(name, packed_data);
                    }
                    if !map.is_empty() {
                        packed = PackedStore::Memory(map);
                    }
                }
            }
        }
        let model = Self {
            gguf,
            config,
            packed,
            repacked_bytes,
        };
        // Validate all weight tensors eagerly so configuration errors surface
        // at load time rather than inside the first forward pass.
        let _ = model.weights()?;
        Ok(model)
    }

    /// Total bytes of in-memory repacked weight buffers (0 when disabled or
    /// when the model has no supported tensors).
    pub fn repacked_bytes(&self) -> usize {
        self.repacked_bytes
    }

    #[inline]
    fn packed_bytes<'a>(&'a self, name: &str) -> Option<&'a [u8]> {
        match &self.packed {
            PackedStore::None => None,
            PackedStore::Memory(map) => map.get(name).map(|p| p.as_bytes()),
            PackedStore::Mapped(mapped) => mapped.get(name),
        }
    }

    /// Whether packed weights came from an mmap'd offline sidecar.
    pub fn using_pack_sidecar(&self) -> bool {
        matches!(self.packed, PackedStore::Mapped(_))
    }

    /// Ask the OS to drop resident sidecar pages before a prefill switches back
    /// to raw GGUF matrix rows (keeps peak RSS bounded in sidecar mode).
    pub(crate) fn release_sidecar_pages(&self) {
        if let PackedStore::Mapped(mapped) = &self.packed {
            mapped.drop_resident_pages();
        }
    }

    /// After prefill finishes, drop resident raw GGUF pages for tensors that
    /// decode reads from the packed sidecar, so the two copies are not
    /// simultaneously resident.
    pub(crate) fn release_raw_packed_pages(&self) {
        if let PackedStore::Mapped(mapped) = &self.packed {
            for name in mapped.names() {
                let _ = self.gguf.advise_tensor_dontneed(name);
            }
        }
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn file_path_metadata(&self) -> Result<&str, GgufError> {
        self.gguf.get_str("general.name")
    }

    /// Resolve and validate all weight tensors as zero-copy views (with
    /// optional packed Q4_K handles attached when repacking is enabled).
    pub fn weights<'a>(&'a self) -> Result<ModelWeights<'a>, CoreError> {
        let gguf = &self.gguf;
        let cfg = &self.config;

        let token_embd = required_tensor(gguf, "token_embd.weight")?;
        let token_embd_mat = make_mat(
            token_embd,
            cfg.n_vocab,
            cfg.n_embd,
            "token_embd.weight",
            self.packed_bytes("token_embd.weight"),
        )?;
        if !token_embd.ty().supports_dequant() {
            return Err(CoreError::Unsupported(format!(
                "token_embd.weight type {} cannot be dequantized for embedding lookup",
                token_embd.ty().name()
            )));
        }
        let output_norm = norm_weight(gguf, "output_norm.weight", cfg.n_embd)?;
        let (output, output_is_tied) = match gguf.tensor("output.weight") {
            Some(view) => (
                make_mat(
                    view,
                    cfg.n_vocab,
                    cfg.n_embd,
                    "output.weight",
                    self.packed_bytes("output.weight"),
                )?,
                false,
            ),
            None => (token_embd_mat, true),
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            let attn_norm = norm_weight(gguf, &p("attn_norm.weight"), cfg.n_embd)?;
            let ffn_norm = norm_weight(gguf, &p("ffn_norm.weight"), cfg.n_embd)?;
            let attn_q_name = p("attn_q.weight");
            let attn_k_name = p("attn_k.weight");
            let attn_v_name = p("attn_v.weight");
            let attn_o_name = p("attn_output.weight");
            let gate_name = p("ffn_gate.weight");
            let up_name = p("ffn_up.weight");
            let down_name = p("ffn_down.weight");
            let attn_q = projection(gguf, &attn_q_name, cfg.q_dim, cfg.n_embd, &p("attn_q.bias"), self.packed_bytes(&attn_q_name))?;
            let attn_k = projection(gguf, &attn_k_name, cfg.kv_dim, cfg.n_embd, &p("attn_k.bias"), self.packed_bytes(&attn_k_name))?;
            let attn_v = projection(gguf, &attn_v_name, cfg.kv_dim, cfg.n_embd, &p("attn_v.bias"), self.packed_bytes(&attn_v_name))?;
            let attn_output = projection(gguf, &attn_o_name, cfg.n_embd, cfg.q_dim, &p("attn_output.bias"), self.packed_bytes(&attn_o_name))?;
            let ffn_gate = projection(gguf, &gate_name, cfg.n_ffn, cfg.n_embd, &p("ffn_gate.bias"), self.packed_bytes(&gate_name))?;
            let ffn_up = projection(gguf, &up_name, cfg.n_ffn, cfg.n_embd, &p("ffn_up.bias"), self.packed_bytes(&up_name))?;
            let ffn_down = projection(gguf, &down_name, cfg.n_embd, cfg.n_ffn, &p("ffn_down.bias"), self.packed_bytes(&down_name))?;
            layers.push(LayerWeights {
                attn_norm,
                ffn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        Ok(ModelWeights {
            token_embd,
            token_embd_mat,
            output_norm,
            output,
            output_is_tied,
            layers,
        })
    }
}

fn required_tensor<'a>(gguf: &'a GgufFile, name: &str) -> Result<TensorView<'a>, CoreError> {
    gguf.tensor(name)
        .ok_or_else(|| CoreError::Config(format!("required tensor `{name}` is missing")))
}

fn norm_weight<'a>(gguf: &'a GgufFile, name: &str, n_embd: usize) -> Result<&'a [f32], CoreError> {
    let view = required_tensor(gguf, name)?;
    if view.dims() != [n_embd as u64] {
        return Err(CoreError::Config(format!(
            "tensor `{name}` has dims {:?}, expected [{n_embd}]",
            view.dims()
        )));
    }
    if view.ty() != rustllm_kernels::TensorType::F32 {
        return Err(CoreError::Unsupported(format!(
            "norm tensor `{name}` has type {}, expected F32",
            view.ty().name()
        )));
    }
    Ok(view.as_f32()?)
}

fn make_mat<'a>(
    view: TensorView<'a>,
    rows: usize,
    cols: usize,
    what: &str,
    packed: Option<&'a [u8]>,
) -> Result<MatWeight<'a>, CoreError> {
    if view.dims().len() != 2 || view.dims()[0] as usize != cols || view.dims()[1] as usize != rows {
        return Err(CoreError::Config(format!(
            "tensor `{what}` has dims {:?}, expected [{cols}, {rows}] (ne0, ne1)",
            view.dims()
        )));
    }
    if !view.ty().supports_matvec() {
        return Err(CoreError::Unsupported(format!(
            "tensor `{what}` uses {}, which has no matvec kernel",
            view.ty().name()
        )));
    }
    MatWeight::new(view.ty(), view.data(), rows, cols)
        .and_then(|m| m.with_packed(packed))
        .map_err(CoreError::Kernel)
}

fn projection<'a>(
    gguf: &'a GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    bias_name: &str,
    packed: Option<&'a [u8]>,
) -> Result<MatWeight<'a>, CoreError> {
    let view = required_tensor(gguf, name)?;
    let mat = make_mat(view, rows, cols, name, packed)?;
    let bias = match gguf.tensor(bias_name) {
        Some(bv) => {
            if bv.dims() != [rows as u64] {
                return Err(CoreError::Config(format!(
                    "bias tensor `{bias_name}` has dims {:?}, expected [{rows}]",
                    bv.dims()
                )));
            }
            if bv.ty() != rustllm_kernels::TensorType::F32 {
                return Err(CoreError::Unsupported(format!(
                    "bias tensor `{bias_name}` has type {}, expected F32",
                    bv.ty().name()
                )));
            }
            Some(bv.as_f32()?)
        }
        None => None,
    };
    mat.with_bias(bias).map_err(CoreError::Config)
}
