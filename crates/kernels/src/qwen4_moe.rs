//! Qwen4 routed + shared MoE block (feature `qwen4-moe`).
//!
//! Implements the exact Qwen4 `Qwen4MoeTextSparseMoeBlock` semantics from the
//! pinned Transformers source at `312d00aad03056da5ae56c1302b5db594b92e711`:
//! router logits -> float32 softmax -> top-k (deterministic descending, lower
//! expert id on ties) -> optional top-k renormalization -> weighted routed
//! expert SwiGLU outputs -> shared expert SwiGLU output gated by
//! `sigmoid(shared_expert_gate(x))` -> sum.
//!
//! Routed expert weights are accessed only for the selected expert ids through
//! [`Qwen4MoeExpertSource`], so implementations can stream/cache expert weights
//! and never need to load or scan all routed experts just to route. This is a
//! standalone block kernel; engine integration remains Q11/I01.

use crate::qwen4_linear::Qwen4LinearWeight;
use crate::{ComputeContext, KernelBackend, QuantScratch};

/// Configuration for one Qwen4 MoE block. Real Qwen4-35B-A3B:
/// hidden 2048, 256 routed experts, top-8, routed intermediate 512, shared
/// intermediate 512, `norm_topk_prob = true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4MoeConfig {
    pub hidden_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub norm_topk_prob: bool,
}

impl Qwen4MoeConfig {
    pub fn validate(self) {
        assert!(self.hidden_size > 0, "hidden_size must be positive");
        assert!(self.num_experts > 0, "num_experts must be positive");
        assert!(self.top_k > 0, "top_k must be positive");
        assert!(self.top_k <= self.num_experts, "top_k must be <= num_experts");
        assert!(self.moe_intermediate > 0, "moe_intermediate must be positive");
        assert!(self.shared_intermediate > 0, "shared_intermediate must be positive");
    }
}

/// Router and shared-expert weights, FP32, output-major `[out, in]` rows
/// (matching the Q03 fixture and GGUF memory order):
/// * `router`: `[num_experts, hidden_size]` (`ffn_gate_inp.weight`);
/// * `shared_gate`: `[shared_intermediate, hidden_size]` (`ffn_gate_shexp.weight`);
/// * `shared_up`: `[shared_intermediate, hidden_size]` (`ffn_up_shexp.weight`);
/// * `shared_down`: `[hidden_size, shared_intermediate]` (`ffn_down_shexp.weight`);
/// * `shared_gate_inp`: `[hidden_size]` (`ffn_gate_inp_shexp.weight`).
#[derive(Clone, Copy)]
pub struct Qwen4MoeWeights<'a> {
    pub router: Qwen4LinearWeight<'a>,
    pub shared_gate: Qwen4LinearWeight<'a>,
    pub shared_up: Qwen4LinearWeight<'a>,
    pub shared_down: Qwen4LinearWeight<'a>,
    pub shared_gate_inp: &'a [f32],
}

/// On-demand routed expert provider. `expert_ffn` computes one selected
/// expert's SwiGLU FFN:
/// `out = down( silu(gate(x)) * up(x) )` using `gate_scratch`/`up_scratch`
/// (length `moe_intermediate`) and writing `out` (length `hidden_size`).
/// Returns false on failure. Implementations must not require all experts to
/// be loaded for routing and should fetch only the requested expert.
pub trait Qwen4MoeExpertSource {
    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool;

    /// Validate that this source matches `config` before model execution.
    /// Dense sources check exact lengths; custom streaming sources override
    /// this when they can validate their backing tensors.
    fn validate(&self, _config: Qwen4MoeConfig) -> bool {
        true
    }
}

/// Direct FP32 expert weights for tests/small models (all expert weights live
/// in memory; only the selected expert slice is touched per call).
pub struct DenseExpertWeights<'a> {
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

impl<'a> DenseExpertWeights<'a> {
    pub fn validate(&self, config: Qwen4MoeConfig) -> bool {
        let inter = config.moe_intermediate;
        let h = config.hidden_size;
        let e = config.num_experts;
        self.gate.len() == e * inter * h
            && self.up.len() == e * inter * h
            && self.down.len() == e * h * inter
    }
}

impl Qwen4MoeExpertSource for DenseExpertWeights<'_> {
    fn validate(&self, config: Qwen4MoeConfig) -> bool {
        DenseExpertWeights::validate(self, config)
    }

    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let inter = gate_scratch.len().min(up_scratch.len());
        let h = x.len();
        if inter == 0 || out.len() != h || expert.checked_mul(inter * h).is_none() {
            return false;
        }
        let gate_w = &self.gate[expert * inter * h..(expert + 1) * inter * h];
        let up_w = &self.up[expert * inter * h..(expert + 1) * inter * h];
        let down_w = &self.down[expert * h * inter..(expert + 1) * h * inter];
        for o in 0..inter {
            let wg = &gate_w[o * h..(o + 1) * h];
            let wu = &up_w[o * h..(o + 1) * h];
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for i in 0..h {
                g += wg[i] * x[i];
                u += wu[i] * x[i];
            }
            gate_scratch[o] = g;
            up_scratch[o] = u;
        }
        for o in 0..inter {
            let g = gate_scratch[o];
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                e / (1.0 + e)
            };
            gate_scratch[o] = g * sig * up_scratch[o];
        }
        for o in 0..h {
            let wd = &down_w[o * inter..(o + 1) * inter];
            let mut acc = 0.0f32;
            for i in 0..inter {
                acc += wd[i] * gate_scratch[i];
            }
            out[o] = acc;
        }
        true
    }
}

/// Fused stacked expert weights matching the GGUF/HF `experts.gate_up_proj`
/// `[E, 2*inter, H]` (gate rows then up rows per expert) and `experts.down_proj`
/// `[E, H, inter]` memory layout. Only the requested expert slice is touched.
pub struct StackedExpertWeights<'a> {
    pub gate_up: &'a [f32],
    pub down: &'a [f32],
}

impl<'a> StackedExpertWeights<'a> {
    pub fn validate(&self, config: Qwen4MoeConfig) -> bool {
        config.validate();
        let h = config.hidden_size;
        let inter = config.moe_intermediate;
        let e = config.num_experts;
        self.gate_up.len() == e * 2 * inter * h && self.down.len() == e * h * inter
    }

    pub fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let h = x.len();
        let inter = gate_scratch.len().min(up_scratch.len());
        if inter == 0 || out.len() != h {
            return false;
        }
        let Some(per_gate_up) = inter.checked_mul(h).and_then(|v| v.checked_mul(2)) else {
            return false;
        };
        let Some(per_down) = h.checked_mul(inter) else {
            return false;
        };
        let Some(gu_start) = expert.checked_mul(per_gate_up) else {
            return false;
        };
        let Some(dn_start) = expert.checked_mul(per_down) else {
            return false;
        };
        let Some(gate_w) = self.gate_up.get(gu_start..gu_start + inter * h) else {
            return false;
        };
        let Some(up_w) = self.gate_up.get(gu_start + inter * h..gu_start + per_gate_up) else {
            return false;
        };
        let Some(down_w) = self.down.get(dn_start..dn_start + per_down) else {
            return false;
        };
        for o in 0..inter {
            let wg = &gate_w[o * h..(o + 1) * h];
            let wu = &up_w[o * h..(o + 1) * h];
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for i in 0..h {
                g += wg[i] * x[i];
                u += wu[i] * x[i];
            }
            gate_scratch[o] = g;
            up_scratch[o] = u;
        }
        for o in 0..inter {
            let g = gate_scratch[o];
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                e / (1.0 + e)
            };
            gate_scratch[o] = g * sig * up_scratch[o];
        }
        for o in 0..h {
            let wd = &down_w[o * inter..(o + 1) * inter];
            let mut acc = 0.0f32;
            for i in 0..inter {
                acc += wd[i] * gate_scratch[i];
            }
            out[o] = acc;
        }
        true
    }
}

impl Qwen4MoeExpertSource for StackedExpertWeights<'_> {
    fn validate(&self, config: Qwen4MoeConfig) -> bool {
        StackedExpertWeights::validate(self, config)
    }

    fn expert_ffn(
        &self,
        expert: usize,
        x: &[f32],
        gate_scratch: &mut [f32],
        up_scratch: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        StackedExpertWeights::expert_ffn(self, expert, x, gate_scratch, up_scratch, out)
    }
}

/// Preallocated scratch for a Qwen4 MoE block; no token-sized allocations in
/// forward after construction.
pub struct Qwen4MoeWorkspace {
    config: Qwen4MoeConfig,
    max_tokens: usize,
    logits: Vec<f32>,
    probs: Vec<f32>,
    selected: Vec<u32>,
    routing_weights: Vec<f32>,
    expert_output: Vec<f32>,
    shared_output: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_gated_output: Vec<f32>,
    expert_scratch: Vec<f32>,
    gate_scratch: Vec<f32>,
    up_scratch: Vec<f32>,
    ctx: ComputeContext,
    quant: QuantScratch,
}

impl Qwen4MoeWorkspace {
    pub fn new(config: Qwen4MoeConfig, max_tokens: usize) -> Self {
        config.validate();
        let t = max_tokens.max(1);
        let e = config.num_experts;
        let h = config.hidden_size;
        let scratch = config.moe_intermediate.max(config.shared_intermediate);
        let ctx = ComputeContext::new(KernelBackend::Auto, 1)
            .expect("single-threaded MoE compute context");
        let quant = QuantScratch::new(h.max(config.shared_intermediate), 1);
        Self {
            config,
            max_tokens,
            logits: vec![0.0; t * e],
            probs: vec![0.0; t * e],
            selected: vec![0; t * config.top_k],
            routing_weights: vec![0.0; t * config.top_k],
            expert_output: vec![0.0; t * h],
            shared_output: vec![0.0; t * h],
            shared_gate: vec![0.0; t],
            shared_gated_output: vec![0.0; t * h],
            expert_scratch: vec![0.0; h],
            gate_scratch: vec![0.0; scratch],
            up_scratch: vec![0.0; scratch],
            ctx,
            quant,
        }
    }

    pub fn config(&self) -> Qwen4MoeConfig {
        self.config
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn allocation_bytes(config: Qwen4MoeConfig, max_tokens: usize) -> usize {
        config.validate();
        let t = max_tokens.max(1);
        let e = config.num_experts;
        let h = config.hidden_size;
        let scratch = config.moe_intermediate.max(config.shared_intermediate);
        let elems = t * e
            + t * e
            + t * config.top_k
            + t * config.top_k
            + 3 * t * h
            + t
            + h
            + 2 * scratch;
        elems * core::mem::size_of::<f32>()
            + QuantScratch::bytes_for(h.max(config.shared_intermediate), 1)
    }

    pub fn scratch_bytes(&self) -> usize {
        (self.logits.len()
            + self.probs.len()
            + self.selected.len()
            + self.routing_weights.len()
            + self.expert_output.len()
            + self.shared_output.len()
            + self.shared_gate.len()
            + self.shared_gated_output.len()
            + self.expert_scratch.len()
            + self.gate_scratch.len()
            + self.up_scratch.len())
            * core::mem::size_of::<f32>()
            + self.quant.bytes()
    }
}

/// Borrowed stage outputs of a Qwen4 MoE forward. All arrays are `[T, ...]`
/// row-major with the shapes in the field names.
pub struct Qwen4MoeStages<'a> {
    pub router_logits: &'a [f32],
    pub router_probs: &'a [f32],
    pub selected_experts: &'a [u32],
    pub routing_weights: &'a [f32],
    pub expert_output: &'a [f32],
    pub shared_output: &'a [f32],
    pub shared_gate: &'a [f32],
    pub shared_gated_output: &'a [f32],
    pub output: &'a [f32],
}

#[inline]
fn moe_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn moe_linear(
    src: &[f32],
    weight: &Qwen4LinearWeight<'_>,
    rows_out: usize,
    cols: usize,
    dst: &mut [f32],
    ctx: &ComputeContext,
    scratch: &mut QuantScratch,
) {
    assert_eq!(src.len(), cols, "MoE linear input length");
    assert!(weight.is_shape(rows_out, cols), "MoE linear weight shape");
    assert_eq!(dst.len(), rows_out, "MoE linear output length");
    weight
        .matvec(ctx, src, dst, scratch)
        .expect("MoE linear matvec failed");
}

/// Run one Qwen4 MoE block over `[T, hidden_size]` token activations.
///
/// Router logits are stored before softmax in `router_logits`; `router_probs`
/// is float32 softmax; selected experts are deterministic descending by
/// probability with lower expert id on exact ties; selected weights are
/// renormalized only when `norm_topk_prob` is true. Shared MLP output is
/// multiplied by `sigmoid(shared_expert_gate(x))`. Routed expert inputs are
/// requested only for selected experts via `experts`. No heap allocation.
pub fn qwen4_moe_forward<'a>(
    config: Qwen4MoeConfig,
    weights: &Qwen4MoeWeights<'_>,
    experts: &dyn Qwen4MoeExpertSource,
    workspace: &'a mut Qwen4MoeWorkspace,
    hidden: &[f32],
    out: &'a mut [f32],
) -> Qwen4MoeStages<'a> {
    config.validate();
    assert_eq!(config, workspace.config, "MoE workspace/config mismatch");
    let h = config.hidden_size;
    let e_n = config.num_experts;
    let k = config.top_k;
    let inter = config.moe_intermediate;
    let sinter = config.shared_intermediate;
    let tokens = hidden.len() / h;
    assert_eq!(hidden.len(), tokens * h, "hidden must be [T, hidden_size]");
    assert_eq!(out.len(), tokens * h, "out must be [T, hidden_size]");
    assert!(tokens <= workspace.max_tokens, "tokens exceed workspace capacity");
    assert!(weights.router.is_shape(e_n, h), "router weight shape");
    assert!(weights.shared_gate.is_shape(sinter, h), "shared_gate shape");
    assert!(weights.shared_up.is_shape(sinter, h), "shared_up shape");
    assert!(weights.shared_down.is_shape(h, sinter), "shared_down shape");
    assert_eq!(weights.shared_gate_inp.len(), h, "shared_gate_inp length");

    if tokens == 0 {
        return Qwen4MoeStages {
            router_logits: &workspace.logits[..0],
            router_probs: &workspace.probs[..0],
            selected_experts: &workspace.selected[..0],
            routing_weights: &workspace.routing_weights[..0],
            expert_output: &workspace.expert_output[..0],
            shared_output: &workspace.shared_output[..0],
            shared_gate: &workspace.shared_gate[..0],
            shared_gated_output: &workspace.shared_gated_output[..0],
            output: &out[..0],
        };
    }

    for t in 0..tokens {
        let x = &hidden[t * h..(t + 1) * h];
        // 1. Router logits and float32 softmax probabilities.
        {
            let logits = &mut workspace.logits[t * e_n..(t + 1) * e_n];
            moe_linear(
                x,
                &weights.router,
                e_n,
                h,
                logits,
                &workspace.ctx,
                &mut workspace.quant,
            );
        }
        let logits_snapshot_max = {
            let logits = &workspace.logits[t * e_n..(t + 1) * e_n];
            let mut max = f32::NEG_INFINITY;
            for &v in logits {
                if v > max {
                    max = v;
                }
            }
            max
        };
        {
            let logits = &workspace.logits[t * e_n..(t + 1) * e_n];
            let probs = &mut workspace.probs[t * e_n..(t + 1) * e_n];
            let mut sum = 0.0f32;
            for i in 0..e_n {
                let p = (logits[i] - logits_snapshot_max).exp();
                probs[i] = p;
                sum += p;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 / e_n as f32 };
            for p in probs.iter_mut() {
                *p *= inv;
            }
        }
        // 2. Deterministic top-k (descending probability, lower expert id on ties).
        {
            let probs = &workspace.probs[t * e_n..(t + 1) * e_n];
            let sel = &mut workspace.selected[t * k..(t + 1) * k];
            let wts = &mut workspace.routing_weights[t * k..(t + 1) * k];
            for slot in 0..k {
                let mut best_e = 0usize;
                let mut best_p = f32::NEG_INFINITY;
                let mut found = false;
                for e in 0..e_n {
                    if sel[..slot].contains(&(e as u32)) {
                        continue;
                    }
                    let p = probs[e];
                    if !found || p > best_p {
                        found = true;
                        best_p = p;
                        best_e = e;
                    }
                }
                sel[slot] = best_e as u32;
                wts[slot] = best_p;
            }
            if config.norm_topk_prob {
                let sum: f32 = wts.iter().sum();
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for w in wts.iter_mut() {
                        *w *= inv;
                    }
                }
            }
        }
        // 3. Shared expert SwiGLU + sigmoid shared gate.
        {
            let gate = &mut workspace.gate_scratch[..sinter];
            let up = &mut workspace.up_scratch[..sinter];
            moe_linear(
                x,
                &weights.shared_gate,
                sinter,
                h,
                gate,
                &workspace.ctx,
                &mut workspace.quant,
            );
            moe_linear(
                x,
                &weights.shared_up,
                sinter,
                h,
                up,
                &workspace.ctx,
                &mut workspace.quant,
            );
            for i in 0..sinter {
                let g = gate[i];
                let sig = moe_sigmoid(g);
                gate[i] = g * sig * up[i];
            }
            let sout = &mut workspace.shared_output[t * h..(t + 1) * h];
            moe_linear(
                gate,
                &weights.shared_down,
                h,
                sinter,
                sout,
                &workspace.ctx,
                &mut workspace.quant,
            );
            let mut glogit = 0.0f32;
            for i in 0..h {
                glogit += x[i] * weights.shared_gate_inp[i];
            }
            let alpha = moe_sigmoid(glogit);
            workspace.shared_gate[t] = alpha;
            let sg = &mut workspace.shared_gated_output[t * h..(t + 1) * h];
            for i in 0..h {
                sg[i] = alpha * sout[i];
            }
        }
        // 4. Routed experts: only selected expert ids are requested/computed.
        {
            let sel = &workspace.selected[t * k..(t + 1) * k];
            let wts = &workspace.routing_weights[t * k..(t + 1) * k];
            let eout = &mut workspace.expert_output[t * h..(t + 1) * h];
            for v in eout.iter_mut() {
                *v = 0.0;
            }
            for slot in 0..k {
                let expert = sel[slot] as usize;
                let ok = experts.expert_ffn(
                    expert,
                    x,
                    &mut workspace.gate_scratch[..inter],
                    &mut workspace.up_scratch[..inter],
                    &mut workspace.expert_scratch,
                );
                assert!(ok, "MoE expert {expert} FFN failed");
                let w = wts[slot];
                for i in 0..h {
                    eout[i] += w * workspace.expert_scratch[i];
                }
            }
        }
        // 5. Final output = routed weighted sum + gated shared expert.
        let ot = &mut out[t * h..(t + 1) * h];
        for i in 0..h {
            ot[i] = workspace.expert_output[t * h + i] + workspace.shared_gated_output[t * h + i];
        }
    }

    Qwen4MoeStages {
        router_logits: &workspace.logits[..tokens * e_n],
        router_probs: &workspace.probs[..tokens * e_n],
        selected_experts: &workspace.selected[..tokens * k],
        routing_weights: &workspace.routing_weights[..tokens * k],
        expert_output: &workspace.expert_output[..tokens * h],
        shared_output: &workspace.shared_output[..tokens * h],
        shared_gate: &workspace.shared_gate[..tokens],
        shared_gated_output: &workspace.shared_gated_output[..tokens * h],
        output: &out[..tokens * h],
    }
}
