//! Shared tiny Qwen4 hybrid fixture/harness for Q11 state/memory tests.
//! It exercises the real Gated DeltaNet, PLE and QSA block kernels through the
//! production `Qwen4RuntimeState` containers; no full-model logits are claimed.

use rustllm_core::{Qwen4Config, Qwen4RuntimeState};
use rustllm_kernels::gdn::{gdn_block_forward, GdnBlockWeights};
use rustllm_kernels::qwen4_ple::{
    qwen4_ple_forward, PleBlockWeights, PleConfig, PleRowSource,
};
use rustllm_kernels::qwen4_qsa::{qsa_block_forward, QsaBlockWeights};

pub fn tiny_config() -> Qwen4Config {
    Qwen4Config {
        n_layers: 2,
        n_embd: 8,
        n_ctx_train: 16,
        n_vocab: 32,
        head_count: 2,
        head_count_kv: 1,
        head_dim: 4,
        q_dim: 8,
        kv_dim: 4,
        rope_dim: 2,
        rope_sections: vec![1, 0, 0, 0],
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        full_attention_interval: 2,
        recurrent_layers: vec![true, false],
        compress_ratios: vec![0, 2],
        indexer_compress_ratio: 2,
        expert_count: 2,
        expert_used_count: 1,
        expert_ff_exp: 4,
        expert_ff_shexp: 4,
        linear_key_heads: 1,
        linear_value_heads: 2,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        linear_conv_kernel: 3,
        key_dim: 2,
        value_dim: 4,
        conv_dim: 8,
        ssm_inner_size: 4,
        ssm_group_count: 1,
        ssm_time_step_rank: 2,
        ssm_state_size: 2,
        hc_count: 2,
        hc_lowrank: 3,
        hc_dim: 16,
        indexer_heads: 1,
        indexer_head_dim: 2,
        indexer_top_k: 2,
        indexer_kv_heads: 1,
        ple_layers: vec![0],
        ngram_size: 3,
        heads_per_ngram: 2,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_image_token_id: 2,
        ple_head_dim: 2,
        ple_embed_dim: 8,
        ple_offsets: vec![0, 5, 11, 18],
        ple_vocab_sizes: vec![5, 6, 7, 8],
        ple_multipliers: vec![3, 5, 7],
        ple_padded_rows: 512,
        file_type: 15,
    }
}

pub fn real_config() -> Qwen4Config {
    let recurrent_layers = (0..40).map(|i| (i % 4) != 3).collect::<Vec<_>>();
    let compress_ratios = (0..40).map(|i| if i % 4 == 3 { 4 } else { 0 }).collect::<Vec<_>>();
    Qwen4Config {
        n_layers: 40,
        n_embd: 2048,
        n_ctx_train: 1_048_576,
        n_vocab: 248_320,
        head_count: 16,
        head_count_kv: 2,
        head_dim: 256,
        q_dim: 4096,
        kv_dim: 512,
        rope_dim: 64,
        rope_sections: vec![11, 11, 10, 0],
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
        full_attention_interval: 4,
        recurrent_layers,
        compress_ratios,
        indexer_compress_ratio: 4,
        expert_count: 256,
        expert_used_count: 8,
        expert_ff_exp: 512,
        expert_ff_shexp: 512,
        linear_key_heads: 16,
        linear_value_heads: 32,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel: 4,
        key_dim: 2048,
        value_dim: 4096,
        conv_dim: 8192,
        ssm_inner_size: 4096,
        ssm_group_count: 16,
        ssm_time_step_rank: 32,
        ssm_state_size: 128,
        hc_count: 4,
        hc_lowrank: 256,
        hc_dim: 8192,
        indexer_heads: 4,
        indexer_head_dim: 128,
        indexer_top_k: 2048,
        indexer_kv_heads: 1,
        ple_layers: vec![1],
        ngram_size: 3,
        heads_per_ngram: 8,
        ple_conv_kernel: 4,
        ple_eos_token_id: 248_044,
        ple_image_token_id: 248_056,
        ple_head_dim: 128,
        ple_embed_dim: 2048,
        ple_offsets: vec![
            0,
            10_000_019,
            20_000_098,
            30_000_201,
            40_000_322,
            50_000_461,
            60_000_602,
            70_000_771,
            80_000_960,
            90_001_183,
            100_001_412,
            110_001_659,
            120_001_912,
            130_002_173,
            140_002_444,
            150_002_747,
        ],
        ple_vocab_sizes: vec![
            10_000_019,
            10_000_079,
            10_000_103,
            10_000_121,
            10_000_139,
            10_000_141,
            10_000_169,
            10_000_189,
            10_000_223,
            10_000_229,
            10_000_247,
            10_000_253,
            10_000_261,
            10_000_271,
            10_000_303,
            10_000_339,
        ],
        ple_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        ple_padded_rows: 160_003_584,
        file_type: 15,
    }
}

fn fill(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.17)
        .collect()
}

pub struct MemoryTable {
    pub rows: usize,
    pub head_dim: usize,
    pub data: Vec<f32>,
}

impl PleRowSource for MemoryTable {
    fn row_count(&self) -> usize {
        self.rows
    }
    fn head_dim(&self) -> usize {
        self.head_dim
    }
    fn read_row(&self, row: u64, dst: &mut [f32]) -> bool {
        if dst.len() != self.head_dim || row as usize >= self.rows {
            return false;
        }
        let off = row as usize * self.head_dim;
        dst.copy_from_slice(&self.data[off..off + self.head_dim]);
        true
    }
}

pub struct TinyModel {
    pub cfg: Qwen4Config,
    pub ple_cfg: PleConfig,
    pub table: MemoryTable,
    gdn_in_proj_qkv: Vec<f32>,
    gdn_in_proj_z: Vec<f32>,
    gdn_in_proj_b: Vec<f32>,
    gdn_in_proj_a: Vec<f32>,
    gdn_conv1d: Vec<f32>,
    gdn_dt_bias: Vec<f32>,
    gdn_a_log: Vec<f32>,
    gdn_norm_weight: Vec<f32>,
    gdn_out_proj: Vec<f32>,
    qsa_q_proj: Vec<f32>,
    qsa_k_proj: Vec<f32>,
    qsa_v_proj: Vec<f32>,
    qsa_o_proj: Vec<f32>,
    qsa_q_norm: Vec<f32>,
    qsa_k_norm: Vec<f32>,
    qsa_indexer_q_proj: Vec<f32>,
    qsa_indexer_k_proj: Vec<f32>,
    qsa_indexer_q_norm: Vec<f32>,
    qsa_indexer_k_norm: Vec<f32>,
    ple_key_proj: Vec<f32>,
    ple_value_proj: Vec<f32>,
    ple_norm_key: Vec<f32>,
    ple_norm_query: Vec<f32>,
    ple_norm_conv: Vec<f32>,
    ple_conv1d: Vec<f32>,
}

impl TinyModel {
    pub fn new() -> Self {
        let cfg = tiny_config();
        let h = cfg.n_embd;
        let hc_dim = cfg.hc_dim;
        let value_total = cfg.linear_value_heads * cfg.linear_value_head_dim;
        let conv_dim = cfg.conv_dim;
        let vh = cfg.linear_value_heads;
        let vd = cfg.linear_value_head_dim;
        let q_proj_rows = 2 * cfg.head_count * cfg.head_dim;
        let kv_rows = cfg.head_count_kv * cfg.head_dim;
        let q_rows = cfg.head_count * cfg.head_dim;
        let idx_q_rows = cfg.indexer_heads * cfg.indexer_head_dim;
        let idx_k_rows = cfg.indexer_kv_heads * cfg.indexer_head_dim;
        let ple_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let table_rows = cfg.ple_vocab_sizes.iter().sum::<u64>() as usize;
        let table_elems = table_rows * cfg.ple_head_dim;
        let ple_cfg = PleConfig {
            hidden_size: cfg.n_embd,
            hc_count: cfg.hc_count,
            ple_embed_dim: cfg.ple_embed_dim,
            conv_kernel: cfg.ple_conv_kernel,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_token_id: cfg.ple_eos_token_id as u32,
            rms_eps: cfg.rms_eps,
            layer_multipliers: cfg.ple_multipliers.clone(),
            head_offsets: cfg.ple_offsets.clone(),
            head_vocab_sizes: cfg.ple_vocab_sizes.clone(),
        };
        ple_cfg.validate();
        assert_eq!(ple_cfg.ngram_heads(), ple_heads);
        Self {
            ple_cfg,
            table: MemoryTable {
                rows: table_rows,
                head_dim: cfg.ple_head_dim,
                data: fill(table_elems, 0.91),
            },
            gdn_in_proj_qkv: fill(conv_dim * h, 0.11),
            gdn_in_proj_z: fill(value_total * h, 0.21),
            gdn_in_proj_b: fill(vh * h, 0.31),
            gdn_in_proj_a: fill(vh * h, 0.41),
            gdn_conv1d: fill(conv_dim * cfg.linear_conv_kernel, 0.51),
            gdn_dt_bias: fill(vh, 0.61),
            gdn_a_log: fill(vh, 0.71),
            gdn_norm_weight: fill(vd, 0.81),
            gdn_out_proj: fill(h * value_total, 0.91),
            qsa_q_proj: fill(q_proj_rows * h, 1.01),
            qsa_k_proj: fill(kv_rows * h, 1.11),
            qsa_v_proj: fill(kv_rows * h, 1.21),
            qsa_o_proj: fill(h * q_rows, 1.31),
            qsa_q_norm: fill(cfg.head_dim, 1.41),
            qsa_k_norm: fill(cfg.head_dim, 1.51),
            qsa_indexer_q_proj: fill(idx_q_rows * h, 1.61),
            qsa_indexer_k_proj: fill(idx_k_rows * h, 1.615),
            qsa_indexer_q_norm: fill(cfg.indexer_head_dim, 1.71),
            qsa_indexer_k_norm: fill(cfg.indexer_head_dim, 1.81),
            ple_key_proj: fill(hc_dim * cfg.ple_embed_dim, 1.91),
            ple_value_proj: fill(h * cfg.ple_embed_dim, 2.01),
            ple_norm_key: fill(hc_dim, 2.11),
            ple_norm_query: fill(hc_dim, 2.21),
            ple_norm_conv: fill(hc_dim, 2.31),
            ple_conv1d: fill(hc_dim * cfg.ple_conv_kernel, 2.41),
            cfg,
        }
    }

    /// Run one chunk through linear-layer GDN -> PLE(layer 0) -> full-layer
    /// QSA using the runtime's shared workspaces. Output tokens are written at
    /// their absolute positions in `outputs [max_seq, hidden]`. Performs no
    /// heap allocation.
    pub fn run_chunk(
        &self,
        runtime: &mut Qwen4RuntimeState,
        tokens: &[u32],
        work_a: &mut [f32],
        work_b: &mut [f32],
        work_hyper: &mut [f32],
        outputs: &mut [f32],
    ) {
        let n = tokens.len();
        let h = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim;
        assert!(work_a.len() >= n * h);
        assert!(work_b.len() >= n * h);
        assert!(work_hyper.len() >= n * hc_dim);
        let start = runtime.begin_chunk(n).unwrap();
        assert!(outputs.len() >= (start + n) * h);
        for t in 0..n {
            let tok = tokens[t] as f32;
            for i in 0..h {
                work_a[t * h + i] = ((tok * 0.13 + i as f32 * 0.07).sin()) * 0.2;
            }
        }
        let gdn_weights = GdnBlockWeights {
            in_proj_qkv: (&self.gdn_in_proj_qkv[..]).into(),
            in_proj_z: (&self.gdn_in_proj_z[..]).into(),
            in_proj_b: (&self.gdn_in_proj_b[..]).into(),
            in_proj_a: (&self.gdn_in_proj_a[..]).into(),
            conv1d: &self.gdn_conv1d,
            dt_bias: &self.gdn_dt_bias,
            a_log: &self.gdn_a_log,
            norm_weight: &self.gdn_norm_weight,
            out_proj: (&self.gdn_out_proj[..]).into(),
        };
        let qsa_weights = QsaBlockWeights {
            q_proj: (&self.qsa_q_proj[..]).into(),
            k_proj: (&self.qsa_k_proj[..]).into(),
            v_proj: (&self.qsa_v_proj[..]).into(),
            o_proj: (&self.qsa_o_proj[..]).into(),
            q_norm: &self.qsa_q_norm,
            k_norm: &self.qsa_k_norm,
            indexer_q_proj: (&self.qsa_indexer_q_proj[..]).into(),
            indexer_k_proj: (&self.qsa_indexer_k_proj[..]).into(),
            indexer_q_norm: &self.qsa_indexer_q_norm,
            indexer_k_norm: &self.qsa_indexer_k_norm,
        };
        let ple_weights = PleBlockWeights {
            key_proj: (&self.ple_key_proj[..]).into(),
            value_proj: (&self.ple_value_proj[..]).into(),
            norm_key: &self.ple_norm_key,
            norm_query: &self.ple_norm_query,
            norm_conv: &self.ple_norm_conv,
            conv1d: (&self.ple_conv1d[..]).into(),
        };
        let Qwen4RuntimeState { sequence, scratch } = runtime;
        let _ = gdn_block_forward(
            sequence.linear_state_mut(0).unwrap(),
            &mut scratch.gdn,
            &gdn_weights,
            &work_a[..n * h],
            &mut work_b[..n * h],
        );
        for t in 0..n {
            for s in 0..hc {
                let off = (t * hc + s) * h;
                work_hyper[off..off + h].copy_from_slice(&work_b[t * h..(t + 1) * h]);
            }
        }
        let _ = qwen4_ple_forward(
            &self.ple_cfg,
            &ple_weights,
            &mut scratch.ple,
            sequence.ple_state_for_layer_mut(0).unwrap(),
            &self.table,
            &work_hyper[..n * hc_dim],
            tokens,
            &mut scratch.ple_out[..n * hc_dim],
        );
        for t in 0..n {
            for i in 0..h {
                let mut p = 0.0f32;
                for s in 0..hc {
                    p += scratch.ple_out[(t * hc + s) * h + i];
                }
                work_a[t * h + i] = work_b[t * h + i] + p * (0.01 / hc as f32);
            }
        }
        let _ = qsa_block_forward(
            sequence.full_state_mut(1).unwrap(),
            &mut scratch.qsa,
            &qsa_weights,
            &work_a[..n * h],
            &mut outputs[start * h..(start + n) * h],
        );
        runtime.finish_chunk(n).unwrap();
    }
}
