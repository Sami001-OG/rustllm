//! Standalone FP32 Gated DeltaNet state primitive (feature `gdn`).
//!
//! Scope: synthetic-tensor recurrent and chunked-prefill parity only. This
//! module is not wired into the engine, model loader, or tokenizer, and makes
//! no end-to-end model claim.
//!
//! Equations were taken from the official Qwen/Qwen4-35B-A3B model card/config
//! and the Hugging Face `transformers` `qwen4_moe` modeling source
//! (`torch_recurrent_gated_delta_rule` / `torch_chunk_gated_delta_rule`,
//! transformers main commit `312d00aad03056da5ae56c1302b5db594b92e711`).
//!
//! Qwen4 calls both kernels with `use_qk_l2norm_in_kernel=True`. For every
//! token, before the recurrence, using FP32:
//!
//! ```text
//! l2norm(x) = x * rsqrt(sum(x * x) + 1e-6)
//! q_t = l2norm(q_t) * D_k^-0.5
//! k_t = l2norm(k_t)
//! ```
//!
//! Grouped value attention maps value head `hv` to key head
//! `hv / (H_v / H_k)` (`repeat_interleave` of query/key heads). The caller
//! supplies `beta = sigmoid(b)` in `(0, 1)` and log-space decay
//! `g = -exp(A_log) * softplus(a + dt_bias) <= 0`, both shaped `[T, H_v]`.
//!
//! With recurrent state `S` shaped `[H_v, D_k, D_v]` (row-major, FP32), the
//! exact token-by-token update is:
//!
//! ```text
//! S      <- exp(g_t) * S
//! delta  = beta_t * (v_t - k_t^T S)
//! S      <- S + k_t outer delta
//! o_t    = q_t^T S
//! ```
//!
//! The official reference casts all recurrence inputs to FP32, keeps the
//! returned recurrent state in FP32, and casts only outputs back to the input
//! dtype. This module therefore operates entirely on `f32`.

use crate::qwen4_linear::Qwen4LinearWeight;
use crate::{ComputeContext, KernelBackend, QuantScratch};

/// Shape parameters of the Gated DeltaNet recurrence.
///
/// Qwen4-35B-A3B's linear-attention config gives `num_k_heads = 16`,
/// `num_v_heads = 32`, `key_dim = 128`, `value_dim = 128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnShape {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

impl GdnShape {
    /// Consecutive value heads sharing one key head (`num_v_heads / num_k_heads`).
    pub fn group_size(self) -> usize {
        self.validate();
        self.num_v_heads / self.num_k_heads
    }

    /// Number of FP32 elements in the recurrent state `[H_v, D_k, D_v]`.
    pub fn state_len(self) -> usize {
        self.validate();
        self.num_v_heads * self.key_dim * self.value_dim
    }

    fn validate(self) {
        assert!(self.num_k_heads > 0, "num_k_heads must be positive");
        assert!(self.num_v_heads > 0, "num_v_heads must be positive");
        assert!(
            self.num_v_heads.is_multiple_of(self.num_k_heads),
            "num_v_heads must be a multiple of num_k_heads"
        );
        assert!(self.key_dim > 0, "key_dim must be positive");
        assert!(self.value_dim > 0, "value_dim must be positive");
    }
}

/// Recurrent state `[H_v, D_k, D_v]` stored row-major in FP32.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnState {
    shape: GdnShape,
    data: Vec<f32>,
}

impl GdnState {
    /// Allocate a zeroed FP32 recurrent state.
    pub fn zeros(shape: GdnShape) -> Self {
        Self {
            shape,
            data: vec![0.0; shape.state_len()],
        }
    }

    /// Wrap existing row-major `[H_v, D_k, D_v]` FP32 state data.
    pub fn from_vec(shape: GdnShape, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), shape.state_len(), "state length");
        Self { shape, data }
    }

    pub fn shape(&self) -> GdnShape {
        self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Zero the recurrent state in place.
    pub fn reset(&mut self) {
        self.data.fill(0.0);
    }

    /// Advance the state by one token and write `[H_v, D_v]` output.
    ///
    /// `q`/`k` are raw `[H_k, D_k]`, `v` is `[H_v, D_v]`, `g` and `beta` are
    /// `[H_v]`, and `out` is `[H_v, D_v]`. Query/key L2 normalization and
    /// query scaling by `D_k^-0.5` are applied internally.
    pub fn step(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
        out: &mut [f32],
    ) {
        let shape = self.shape;
        shape.validate();
        let qk = shape.num_k_heads * shape.key_dim;
        let vd = shape.num_v_heads * shape.value_dim;
        assert_eq!(q.len(), qk, "q length");
        assert_eq!(k.len(), qk, "k length");
        assert_eq!(v.len(), vd, "v length");
        assert_eq!(g.len(), shape.num_v_heads, "g length");
        assert_eq!(beta.len(), shape.num_v_heads, "beta length");
        assert_eq!(out.len(), vd, "out length");
        let mut qn = vec![0.0; shape.key_dim];
        let mut kn = vec![0.0; shape.key_dim];
        let mut delta = vec![0.0; shape.value_dim];
        step_impl(
            &mut self.data,
            shape,
            q,
            k,
            v,
            g,
            beta,
            out,
            &mut qn,
            &mut kn,
            &mut delta,
        );
    }
}

fn validate_sequence(
    shape: GdnShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    out: &[f32],
) -> usize {
    shape.validate();
    let qk = shape.num_k_heads * shape.key_dim;
    let vd = shape.num_v_heads * shape.value_dim;
    assert_eq!(q.len() % qk, 0, "q length must be a multiple of H_k * D_k");
    let seq = q.len() / qk;
    assert_eq!(k.len(), seq * qk, "k length");
    assert_eq!(v.len(), seq * vd, "v length");
    assert_eq!(g.len(), seq * shape.num_v_heads, "g length");
    assert_eq!(beta.len(), seq * shape.num_v_heads, "beta length");
    assert_eq!(out.len(), seq * vd, "out length");
    seq
}

fn l2norm_scaled(src: &[f32], dst: &mut [f32], post_scale: f32) {
    let mut sum = 0.0f32;
    for &x in src {
        sum += x * x;
    }
    let scale = (sum + 1e-6f32).sqrt().recip() * post_scale;
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = x * scale;
    }
}

fn step_impl(
    state: &mut [f32],
    shape: GdnShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    out: &mut [f32],
    qn: &mut [f32],
    kn: &mut [f32],
    delta: &mut [f32],
) {
    let hk_n = shape.num_k_heads;
    let hv_n = shape.num_v_heads;
    let dk = shape.key_dim;
    let dv = shape.value_dim;
    let group = hv_n / hk_n;
    let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();

    for hv in 0..hv_n {
        let hk = hv / group;
        l2norm_scaled(&q[hk * dk..(hk + 1) * dk], qn, inv_sqrt_dk);
        l2norm_scaled(&k[hk * dk..(hk + 1) * dk], kn, 1.0);

        let s = &mut state[hv * dk * dv..(hv + 1) * dk * dv];
        let decay = g[hv].exp();
        for x in s.iter_mut() {
            *x *= decay;
        }

        for dv_i in 0..dv {
            let mut mem = 0.0f32;
            for dk_i in 0..dk {
                mem += s[dk_i * dv + dv_i] * kn[dk_i];
            }
            delta[dv_i] = (v[hv * dv + dv_i] - mem) * beta[hv];
        }
        for dk_i in 0..dk {
            let kd = kn[dk_i];
            for dv_i in 0..dv {
                s[dk_i * dv + dv_i] += kd * delta[dv_i];
            }
        }
        for dv_i in 0..dv {
            let mut acc = 0.0f32;
            for dk_i in 0..dk {
                acc += s[dk_i * dv + dv_i] * qn[dk_i];
            }
            out[hv * dv + dv_i] = acc;
        }
    }
}

/// Process all tokens with the official token-by-token recurrence, updating
/// `state` in place and writing `[T, H_v, D_v]` output.
///
/// Inputs are row-major: `q`/`k` `[T, H_k, D_k]`, `v` `[T, H_v, D_v]`,
/// `g`/`beta` `[T, H_v]`, and `out` `[T, H_v, D_v]`.
pub fn gdn_forward_recurrent(
    state: &mut GdnState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let shape = state.shape;
    let seq = validate_sequence(shape, q, k, v, g, beta, out);
    if seq == 0 {
        return;
    }
    let qk = shape.num_k_heads * shape.key_dim;
    let vd = shape.num_v_heads * shape.value_dim;
    let hv_n = shape.num_v_heads;
    let mut qn = vec![0.0; shape.key_dim];
    let mut kn = vec![0.0; shape.key_dim];
    let mut delta = vec![0.0; shape.value_dim];
    for t in 0..seq {
        step_impl(
            &mut state.data,
            shape,
            &q[t * qk..(t + 1) * qk],
            &k[t * qk..(t + 1) * qk],
            &v[t * vd..(t + 1) * vd],
            &g[t * hv_n..(t + 1) * hv_n],
            &beta[t * hv_n..(t + 1) * hv_n],
            &mut out[t * vd..(t + 1) * vd],
            &mut qn,
            &mut kn,
            &mut delta,
        );
    }
}

/// Process all tokens with the official chunked UT-transform reference,
/// updating `state` in place and writing `[T, H_v, D_v]` output.
///
/// The last partial chunk is zero-padded internally exactly like the official
/// chunk kernel. `chunk_size` must be positive. This is a sequential scan over
/// chunks and returns the same mathematical result as [`gdn_forward_recurrent`]
/// up to FP32 rounding.
pub fn gdn_forward_chunk(
    state: &mut GdnState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    chunk_size: usize,
    out: &mut [f32],
) {
    let shape = state.shape;
    let seq = validate_sequence(shape, q, k, v, g, beta, out);
    assert!(chunk_size > 0, "chunk_size must be positive");
    if seq == 0 {
        return;
    }

    let hk_n = shape.num_k_heads;
    let hv_n = shape.num_v_heads;
    let dk = shape.key_dim;
    let dv = shape.value_dim;
    let group = hv_n / hk_n;
    let c = chunk_size;
    let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();

    let mut qn = vec![0.0; c * dk];
    let mut kn = vec![0.0; c * dk];
    let mut kcd = vec![0.0; c * dk];
    let mut qdec = vec![0.0; c * dk];
    let mut kdec = vec![0.0; c * dk];
    let mut vn = vec![0.0; c * dv];
    let mut cum = vec![0.0; c];
    let mut ut = vec![0.0; c * c];
    let mut intra = vec![0.0; c * c];

    for hv in 0..hv_n {
        let hk = hv / group;
        let s = &mut state.data[hv * dk * dv..(hv + 1) * dk * dv];

        let mut t0 = 0usize;
        while t0 < seq {
            let valid = c.min(seq - t0);
            qn.fill(0.0);
            kn.fill(0.0);
            kcd.fill(0.0);
            qdec.fill(0.0);
            kdec.fill(0.0);
            vn.fill(0.0);
            cum.fill(0.0);
            ut.fill(0.0);
            intra.fill(0.0);

            let mut acc = 0.0f32;
            for i in 0..valid {
                let t = t0 + i;
                acc += g[t * hv_n + hv];
                cum[i] = acc;
                let b = beta[t * hv_n + hv];
                let k_off = (t * hk_n + hk) * dk;
                l2norm_scaled(
                    &q[k_off..k_off + dk],
                    &mut qn[i * dk..(i + 1) * dk],
                    inv_sqrt_dk,
                );
                l2norm_scaled(&k[k_off..k_off + dk], &mut kn[i * dk..(i + 1) * dk], 1.0);
                for d in 0..dv {
                    vn[i * dv + d] = v[(t * hv_n + hv) * dv + d] * b;
                }
            }
            let cum_last = cum[valid - 1];

            // Strictly lower UT system and causal intra-chunk attention.
            for i in 0..valid {
                let t = t0 + i;
                let b = beta[t * hv_n + hv];
                let exp_cum = cum[i].exp();
                for j in 0..i {
                    let decay = (cum[i] - cum[j]).exp();
                    let mut dot = 0.0f32;
                    for d in 0..dk {
                        dot += kn[i * dk + d] * kn[j * dk + d];
                    }
                    ut[i * c + j] = dot * b * decay;
                }
                for j in 0..=i {
                    let decay = (cum[i] - cum[j]).exp();
                    let mut dot = 0.0f32;
                    for d in 0..dk {
                        dot += qn[i * dk + d] * kn[j * dk + d];
                    }
                    intra[i * c + j] = dot * decay;
                }
                let exp_remaining = (cum_last - cum[i]).exp();
                for d in 0..dk {
                    kcd[i * dk + d] = kn[i * dk + d] * b * exp_cum;
                    qdec[i * dk + d] = qn[i * dk + d] * exp_cum;
                    kdec[i * dk + d] = kn[i * dk + d] * exp_remaining;
                }
            }

            // Forward substitution for new_values (stored in vn) and k_cumdecay.
            for i in 0..valid {
                for j in 0..i {
                    let a = ut[i * c + j];
                    for d in 0..dv {
                        vn[i * dv + d] -= a * vn[j * dv + d];
                    }
                    for d in 0..dk {
                        kcd[i * dk + d] -= a * kcd[j * dk + d];
                    }
                }
            }

            // v_new = new_values - k_cumdecay @ S.
            for i in 0..valid {
                for dv_i in 0..dv {
                    let mut mem = 0.0f32;
                    for dk_i in 0..dk {
                        mem += kcd[i * dk + dk_i] * s[dk_i * dv + dv_i];
                    }
                    vn[i * dv + dv_i] -= mem;
                }
            }

            // Output: q_decayed @ S + intra_chunk_attn @ v_new.
            for i in 0..valid {
                let orow = &mut out[((t0 + i) * hv_n + hv) * dv..((t0 + i) * hv_n + hv + 1) * dv];
                for dv_i in 0..dv {
                    let mut acc_o = 0.0f32;
                    for dk_i in 0..dk {
                        acc_o += qdec[i * dk + dk_i] * s[dk_i * dv + dv_i];
                    }
                    orow[dv_i] = acc_o;
                }
                for j in 0..=i {
                    let a = intra[i * c + j];
                    for dv_i in 0..dv {
                        orow[dv_i] += a * vn[j * dv + dv_i];
                    }
                }
            }

            // S = chunk_decay * S + key_decayed^T @ v_new.
            let chunk_decay = cum_last.exp();
            for x in s.iter_mut() {
                *x *= chunk_decay;
            }
            for i in 0..valid {
                for dk_i in 0..dk {
                    let kd = kdec[i * dk + dk_i];
                    for dv_i in 0..dv {
                        s[dk_i * dv + dv_i] += kd * vn[i * dv + dv_i];
                    }
                }
            }

            t0 += c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Inputs {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        g: Vec<f32>,
        beta: Vec<f32>,
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform(state: &mut u64, lo: f32, hi: f32) -> f32 {
        let bits = (next_u64(state) >> 40) as u32;
        let u = bits as f32 / 16_777_216.0f32;
        lo + (hi - lo) * u
    }

    fn synthetic_inputs(shape: GdnShape, seq: usize, seed: u64) -> Inputs {
        let mut rng = seed;
        let qk = shape.num_k_heads * shape.key_dim;
        let vd = shape.num_v_heads * shape.value_dim;
        let hv = shape.num_v_heads;
        Inputs {
            q: (0..seq * qk)
                .map(|_| uniform(&mut rng, -1.0, 1.0))
                .collect(),
            k: (0..seq * qk)
                .map(|_| uniform(&mut rng, -1.0, 1.0))
                .collect(),
            v: (0..seq * vd)
                .map(|_| uniform(&mut rng, -1.0, 1.0))
                .collect(),
            // Log-space decay <= 0, as produced by -exp(A_log) * softplus(...).
            g: (0..seq * hv)
                .map(|_| -uniform(&mut rng, 0.005, 0.25))
                .collect(),
            // Pre-sigmoided beta in (0, 1).
            beta: (0..seq * hv)
                .map(|_| {
                    let x = uniform(&mut rng, -2.0, 2.0);
                    1.0 / (1.0 + (-x).exp())
                })
                .collect(),
        }
    }

    fn synthetic_state(shape: GdnShape, seed: u64) -> GdnState {
        let mut rng = seed;
        let data = (0..shape.state_len())
            .map(|_| uniform(&mut rng, -0.25, 0.25))
            .collect();
        GdnState::from_vec(shape, data)
    }

    /// Direct scalar transcription of `torch_recurrent_gated_delta_rule`.
    fn reference_recurrent(
        shape: GdnShape,
        initial: &[f32],
        input: &Inputs,
        seq: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let hk_n = shape.num_k_heads;
        let hv_n = shape.num_v_heads;
        let dk = shape.key_dim;
        let dv = shape.value_dim;
        let group = hv_n / hk_n;
        let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();
        let mut state = initial.to_vec();
        let mut out = vec![0.0f32; seq * hv_n * dv];

        for t in 0..seq {
            for hv in 0..hv_n {
                let hk = hv / group;
                let q_src = &input.q[(t * hk_n + hk) * dk..(t * hk_n + hk + 1) * dk];
                let k_src = &input.k[(t * hk_n + hk) * dk..(t * hk_n + hk + 1) * dk];
                let q_sum: f32 = q_src.iter().map(|x| x * x).sum();
                let k_sum: f32 = k_src.iter().map(|x| x * x).sum();
                let q_scale = (q_sum + 1e-6).sqrt().recip() * inv_sqrt_dk;
                let k_scale = (k_sum + 1e-6).sqrt().recip();
                let qn: Vec<f32> = q_src.iter().map(|x| x * q_scale).collect();
                let kn: Vec<f32> = k_src.iter().map(|x| x * k_scale).collect();

                let base = hv * dk * dv;
                let alpha = input.g[t * hv_n + hv].exp();
                for x in &mut state[base..base + dk * dv] {
                    *x *= alpha;
                }

                let mut kv_mem = vec![0.0f32; dv];
                for dv_i in 0..dv {
                    let mut sum = 0.0f32;
                    for dk_i in 0..dk {
                        sum += state[base + dk_i * dv + dv_i] * kn[dk_i];
                    }
                    kv_mem[dv_i] = sum;
                }
                let beta = input.beta[t * hv_n + hv];
                let mut delta = vec![0.0f32; dv];
                for dv_i in 0..dv {
                    delta[dv_i] = (input.v[(t * hv_n + hv) * dv + dv_i] - kv_mem[dv_i]) * beta;
                }
                for dk_i in 0..dk {
                    for dv_i in 0..dv {
                        state[base + dk_i * dv + dv_i] += kn[dk_i] * delta[dv_i];
                    }
                }
                for dv_i in 0..dv {
                    let mut sum = 0.0f32;
                    for dk_i in 0..dk {
                        sum += state[base + dk_i * dv + dv_i] * qn[dk_i];
                    }
                    out[(t * hv_n + hv) * dv + dv_i] = sum;
                }
            }
        }
        (out, state)
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let diff = (g - w).abs();
            let tol = atol + rtol * g.abs().max(w.abs());
            assert!(
                diff <= tol,
                "{label}[{i}]: got {g:e}, want {w:e}, diff {diff:e} > tol {tol:e}"
            );
        }
    }

    #[test]
    fn gdn_state_layout_and_empty_sequence() {
        let shape = GdnShape {
            num_k_heads: 16,
            num_v_heads: 32,
            key_dim: 128,
            value_dim: 128,
        };
        assert_eq!(shape.group_size(), 2);
        assert_eq!(shape.state_len(), 32 * 128 * 128);

        let mut state = GdnState::zeros(shape);
        assert!(state.as_slice().iter().all(|&x| x == 0.0));
        state.as_mut_slice()[17] = 1.5;
        state.reset();
        assert!(state.as_slice().iter().all(|&x| x == 0.0));

        let kept = synthetic_state(shape, 0x1111_2222_3333_4444);
        let mut empty = kept.clone();
        gdn_forward_recurrent(&mut empty, &[], &[], &[], &[], &[], &mut []);
        assert_eq!(empty, kept);
        gdn_forward_chunk(&mut empty, &[], &[], &[], &[], &[], 4, &mut []);
        assert_eq!(empty, kept);
    }

    #[test]
    fn gdn_tiny_matches_scalar_reference_and_chunk() {
        let shape = GdnShape {
            num_k_heads: 2,
            num_v_heads: 4,
            key_dim: 4,
            value_dim: 3,
        };
        let seq = 9usize;
        let input = synthetic_inputs(shape, seq, 0x0bad_c0de_1234_5678);
        let initial = synthetic_state(shape, 0xfeed_face_8765_4321);
        let (ref_out, ref_state) = reference_recurrent(shape, initial.as_slice(), &input, seq);
        let qk = shape.num_k_heads * shape.key_dim;
        let vd = shape.num_v_heads * shape.value_dim;
        let hv = shape.num_v_heads;

        // Public single-token step, token by token.
        let mut stepped = initial.clone();
        let mut step_out = vec![0.0f32; seq * vd];
        for t in 0..seq {
            stepped.step(
                &input.q[t * qk..(t + 1) * qk],
                &input.k[t * qk..(t + 1) * qk],
                &input.v[t * vd..(t + 1) * vd],
                &input.g[t * hv..(t + 1) * hv],
                &input.beta[t * hv..(t + 1) * hv],
                &mut step_out[t * vd..(t + 1) * vd],
            );
        }
        assert_close("tiny step out", &step_out, &ref_out, 1e-6, 1e-6);
        assert_close(
            "tiny step state",
            stepped.as_slice(),
            &ref_state,
            1e-6,
            1e-6,
        );

        // Whole-sequence recurrent path.
        let mut recurrent = initial.clone();
        let mut rec_out = vec![0.0f32; seq * vd];
        gdn_forward_recurrent(
            &mut recurrent,
            &input.q,
            &input.k,
            &input.v,
            &input.g,
            &input.beta,
            &mut rec_out,
        );
        assert_close("tiny recurrent out", &rec_out, &ref_out, 1e-6, 1e-6);
        assert_close(
            "tiny recurrent state",
            recurrent.as_slice(),
            &ref_state,
            1e-6,
            1e-6,
        );

        // Chunked paths, including chunk_size > seq_len and uneven chunks.
        for chunk_size in [1usize, 2, 3, 4, 9, 16] {
            let mut chunked = initial.clone();
            let mut chunk_out = vec![0.0f32; seq * vd];
            gdn_forward_chunk(
                &mut chunked,
                &input.q,
                &input.k,
                &input.v,
                &input.g,
                &input.beta,
                chunk_size,
                &mut chunk_out,
            );
            let label = format!("tiny chunk={chunk_size}");
            assert_close(&format!("{label} out"), &chunk_out, &ref_out, 1e-5, 1e-5);
            assert_close(
                &format!("{label} state"),
                chunked.as_slice(),
                &ref_state,
                1e-5,
                1e-5,
            );
        }
    }

    #[test]
    fn gdn_chunk_matches_recurrent_at_qwen4_linear_dims() {
        let shape = GdnShape {
            num_k_heads: 16,
            num_v_heads: 32,
            key_dim: 128,
            value_dim: 128,
        };
        let seq = 11usize;
        let input = synthetic_inputs(shape, seq, 0x0123_4567_89ab_cdef);
        let initial = synthetic_state(shape, 0xfedc_ba98_7654_3210);
        let qk = shape.num_k_heads * shape.key_dim;
        let vd = shape.num_v_heads * shape.value_dim;
        let hv = shape.num_v_heads;

        let mut recurrent = initial.clone();
        let mut rec_out = vec![0.0f32; seq * vd];
        gdn_forward_recurrent(
            &mut recurrent,
            &input.q,
            &input.k,
            &input.v,
            &input.g,
            &input.beta,
            &mut rec_out,
        );

        // Parity across chunk sizes, including C=1 and C > T (padding path).
        for chunk_size in [1usize, 4, 7, 8, 16] {
            let mut chunked = initial.clone();
            let mut chunk_out = vec![0.0f32; seq * vd];
            gdn_forward_chunk(
                &mut chunked,
                &input.q,
                &input.k,
                &input.v,
                &input.g,
                &input.beta,
                chunk_size,
                &mut chunk_out,
            );
            let label = format!("target chunk={chunk_size}");
            assert_close(&format!("{label} out"), &chunk_out, &rec_out, 2e-5, 2e-4);
            assert_close(
                &format!("{label} state"),
                chunked.as_slice(),
                recurrent.as_slice(),
                2e-5,
                2e-4,
            );
        }

        // State hand-off across two chunked prefill calls, then one token step
        // through the valid path used for cached decode.
        let split = 5usize;
        let mut split_state = initial.clone();
        let mut split_out = vec![0.0f32; seq * vd];
        gdn_forward_chunk(
            &mut split_state,
            &input.q[..split * qk],
            &input.k[..split * qk],
            &input.v[..split * vd],
            &input.g[..split * hv],
            &input.beta[..split * hv],
            4,
            &mut split_out[..split * vd],
        );
        gdn_forward_chunk(
            &mut split_state,
            &input.q[split * qk..],
            &input.k[split * qk..],
            &input.v[split * vd..],
            &input.g[split * hv..],
            &input.beta[split * hv..],
            4,
            &mut split_out[split * vd..],
        );
        assert_close("split chunk out", &split_out, &rec_out, 2e-5, 2e-4);
        assert_close(
            "split chunk state",
            split_state.as_slice(),
            recurrent.as_slice(),
            2e-5,
            2e-4,
        );

        // Continue with a single-token step using the chunked state.
        let mut decode_state = split_state;
        let mut decode_out = vec![0.0f32; vd];
        let extra = synthetic_inputs(shape, 1, 0xa5a5_5a5a_1357_2468);
        decode_state.step(
            &extra.q,
            &extra.k,
            &extra.v,
            &extra.g,
            &extra.beta,
            &mut decode_out,
        );
        let mut ref_extra = GdnState::from_vec(shape, recurrent.as_slice().to_vec());
        let mut ref_extra_out = vec![0.0f32; vd];
        gdn_forward_recurrent(
            &mut ref_extra,
            &extra.q,
            &extra.k,
            &extra.v,
            &extra.g,
            &extra.beta,
            &mut ref_extra_out,
        );
        assert_close(
            "decode after chunk out",
            &decode_out,
            &ref_extra_out,
            1e-5,
            1e-5,
        );
        assert_close(
            "decode after chunk state",
            decode_state.as_slice(),
            ref_extra.as_slice(),
            1e-5,
            1e-5,
        );
    }
}

// ===========================================================================
// Complete single-layer Gated DeltaNet block (production preallocated path)
// ===========================================================================

/// Shape of one complete Qwen4 linear-attention block.
///
/// Real Qwen4-35B-A3B: `hidden_size=2048`, `num_k_heads=16`, `num_v_heads=32`,
/// `key_dim=128`, `value_dim=128`, `conv_kernel=4`. The per-sequence state is
/// `num_v_heads * key_dim * value_dim` FP32 recurrent values (2,097,152 bytes =
/// 2 MiB for real dimensions) plus `(conv_kernel - 1) * conv_dim` FP32
/// convolution-history values (98,304 bytes = 96 KiB for real dimensions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnBlockShape {
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
}

impl GdnBlockShape {
    pub fn validate(self) {
        assert!(self.hidden_size > 0, "hidden_size must be positive");
        assert!(self.num_k_heads > 0, "num_k_heads must be positive");
        assert!(self.num_v_heads > 0, "num_v_heads must be positive");
        assert!(
            self.num_v_heads.is_multiple_of(self.num_k_heads),
            "num_v_heads must be a multiple of num_k_heads"
        );
        assert!(self.key_dim > 0, "key_dim must be positive");
        assert!(self.value_dim > 0, "value_dim must be positive");
        assert!(self.conv_kernel >= 2, "conv_kernel must be at least 2");
    }

    pub fn group_size(self) -> usize {
        self.validate();
        self.num_v_heads / self.num_k_heads
    }

    pub fn key_total(self) -> usize {
        self.num_k_heads * self.key_dim
    }

    pub fn value_total(self) -> usize {
        self.num_v_heads * self.value_dim
    }

    /// Width of the pre-convolution q/k/v projection (`2*key_total + value_total`).
    pub fn conv_dim(self) -> usize {
        2 * self.key_total() + self.value_total()
    }

    pub fn conv_state_len(self) -> usize {
        (self.conv_kernel - 1) * self.conv_dim()
    }

    pub fn recurrent_len(self) -> usize {
        self.num_v_heads * self.key_dim * self.value_dim
    }

    pub fn gdn_shape(self) -> GdnShape {
        GdnShape {
            num_k_heads: self.num_k_heads,
            num_v_heads: self.num_v_heads,
            key_dim: self.key_dim,
            value_dim: self.value_dim,
        }
    }

    /// Total FP32 state bytes per layer per sequence (recurrent + conv history).
    pub fn state_bytes(self) -> usize {
        (self.conv_state_len() + self.recurrent_len()) * core::mem::size_of::<f32>()
    }
}

/// Read-only block weights in FP32, laid out in the Q03 fixture / HF linear
/// convention (output-major matrices: `[out_features, in_features]`).
///
/// The convolution weight is flattened `[conv_dim, conv_kernel]` row-major,
/// matching GGUF `ssm_conv1d.weight` memory order (`ne0=conv_kernel`).
#[derive(Clone, Copy)]
pub struct GdnBlockWeights<'a> {
    pub in_proj_qkv: Qwen4LinearWeight<'a>,
    pub in_proj_z: Qwen4LinearWeight<'a>,
    pub in_proj_b: Qwen4LinearWeight<'a>,
    pub in_proj_a: Qwen4LinearWeight<'a>,
    pub conv1d: &'a [f32],
    pub dt_bias: &'a [f32],
    pub a_log: &'a [f32],
    pub norm_weight: &'a [f32],
    pub out_proj: Qwen4LinearWeight<'a>,
}

/// Persistent state of one Gated DeltaNet block: FP32 recurrent state plus the
/// raw pre-convolution history used for incremental decoding.
pub struct GdnBlockState {
    shape: GdnBlockShape,
    recurrent: GdnState,
    /// `[conv_kernel - 1, conv_dim]` row-major, oldest row first.
    conv_state: Vec<f32>,
}

impl GdnBlockState {
    pub fn new(shape: GdnBlockShape) -> Self {
        shape.validate();
        let conv_len = shape.conv_state_len();
        let recurrent = GdnState::zeros(shape.gdn_shape());
        Self {
            shape,
            recurrent,
            conv_state: vec![0.0; conv_len],
        }
    }

    pub fn shape(&self) -> GdnBlockShape {
        self.shape
    }

    pub fn reset(&mut self) {
        self.recurrent.reset();
        self.conv_state.fill(0.0);
    }

    pub fn recurrent_state(&self) -> &[f32] {
        self.recurrent.as_slice()
    }

    pub fn conv_state(&self) -> &[f32] {
        &self.conv_state
    }

    pub fn state_bytes(&self) -> usize {
        (self.recurrent.as_slice().len() + self.conv_state.len()) * core::mem::size_of::<f32>()
    }

    /// Exact heap payload bytes allocated by `GdnBlockState::new(shape)`.
    pub fn allocation_bytes(shape: GdnBlockShape) -> usize {
        shape.validate();
        shape.state_bytes()
    }
}

/// Preallocated scratch for [`gdn_block_forward`]. Allocate once per maximum
/// prefill token count; incremental decode reuses the same buffers without
/// allocating.
pub struct GdnWorkspace {
    shape: GdnBlockShape,
    max_tokens: usize,
    proj_qkv: Vec<f32>,
    conv_out: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    g: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    core: Vec<f32>,
    normed: Vec<f32>,
    delta: Vec<f32>,
    ctx: ComputeContext,
    quant: QuantScratch,
}

impl GdnWorkspace {
    pub fn new(shape: GdnBlockShape, max_tokens: usize) -> Self {
        shape.validate();
        let t = max_tokens.max(1);
        let conv_dim = shape.conv_dim();
        let vtotal = shape.value_total();
        let qn_len = t * shape.num_v_heads * shape.key_dim;
        let max_cols = shape.hidden_size.max(vtotal);
        let ctx = ComputeContext::new(KernelBackend::Auto, 1)
            .expect("single-threaded GDN compute context");
        let quant = QuantScratch::new(max_cols, 1);
        Self {
            shape,
            max_tokens,
            proj_qkv: vec![0.0; t * conv_dim],
            conv_out: vec![0.0; t * conv_dim],
            z: vec![0.0; t * vtotal],
            beta: vec![0.0; t * shape.num_v_heads],
            g: vec![0.0; t * shape.num_v_heads],
            query: vec![0.0; qn_len],
            key: vec![0.0; qn_len],
            value: vec![0.0; t * vtotal],
            core: vec![0.0; t * vtotal],
            normed: vec![0.0; t * vtotal],
            delta: vec![0.0; shape.value_dim],
            ctx,
            quant,
        }
    }

    pub fn shape(&self) -> GdnBlockShape {
        self.shape
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Exact heap payload bytes allocated by `GdnWorkspace::new(shape, max_tokens)`.
    pub fn allocation_bytes(shape: GdnBlockShape, max_tokens: usize) -> usize {
        shape.validate();
        let t = max_tokens.max(1);
        let conv_dim = shape.conv_dim();
        let value_total = shape.value_total();
        let vh = shape.num_v_heads;
        let kd = shape.key_dim;
        let vd = shape.value_dim;
        let elems = t * conv_dim
            + t * conv_dim
            + t * value_total
            + 2 * t * vh
            + 2 * (t * vh * kd)
            + t * value_total
            + 2 * (t * value_total)
            + vd;
        elems * core::mem::size_of::<f32>()
            + QuantScratch::bytes_for(shape.hidden_size.max(value_total), 1)
    }

    pub fn scratch_bytes(&self) -> usize {
        let elems = self.proj_qkv.len()
            + self.conv_out.len()
            + self.z.len()
            + self.beta.len()
            + self.g.len()
            + self.query.len()
            + self.key.len()
            + self.value.len()
            + self.core.len()
            + self.normed.len()
            + self.delta.len();
        elems * core::mem::size_of::<f32>() + self.quant.bytes()
    }
}

/// Stage outputs of a block forward pass (all borrow the caller's workspace or
/// output buffer; no values are copied). Shapes use token-major row-major order:
/// `conv_output` `[T, conv_dim]`, `beta`/`g` `[T, H_v]`, `query`/`key` `[T, H_v, D_k]`,
/// `value`/`core_attn_output` `[T, H_v, D_v]`, `normed_output` `[T, H_v*D_v]`,
/// `output` `[T, hidden_size]`.
pub struct GdnBlockStages<'a> {
    pub conv_output: &'a [f32],
    pub beta: &'a [f32],
    pub g: &'a [f32],
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub core_attn_output: &'a [f32],
    pub normed_output: &'a [f32],
    pub output: &'a [f32],
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn linear_into(
    x: &[f32],
    weight: &Qwen4LinearWeight<'_>,
    out: &mut [f32],
    tokens: usize,
    rows_out: usize,
    cols: usize,
    ctx: &ComputeContext,
    scratch: &mut QuantScratch,
) {
    assert!(weight.is_shape(rows_out, cols), "linear weight shape");
    assert_eq!(x.len(), tokens * cols, "linear input length");
    assert_eq!(out.len(), tokens * rows_out, "linear output length");
    for t in 0..tokens {
        let xt = &x[t * cols..(t + 1) * cols];
        let ot = &mut out[t * rows_out..(t + 1) * rows_out];
        weight
            .matvec(ctx, xt, ot, scratch)
            .expect("GDN linear matvec failed");
    }
}

fn write_l2norm_scaled(src: &[f32], dst: &mut [f32], post_scale: f32) {
    let mut sum = 0.0f32;
    for &x in src {
        sum += x * x;
    }
    let scale = (sum + 1e-6f32).sqrt().recip() * post_scale;
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = x * scale;
    }
}

/// Run one complete Gated DeltaNet block on `tokens = hidden.len() / hidden_size`
/// tokens using the preallocated workspace and persistent state, writing
/// `[tokens, hidden_size]` to `out`.
///
/// The preprocessing order matches the pinned Transformers module and the Q03
/// `gdn` fixture: input projections → causal depthwise conv + SiLU → split
/// q/k/v → sigmoid beta / `-exp(A_log)*softplus(a+dt_bias)` decay → grouped
/// L2-normalized q/k recurrence → sigmoid-gated RMSNorm per value head → output
/// projection. No heap allocation occurs in this function.
#[allow(clippy::too_many_arguments)]
pub fn gdn_block_forward<'a>(
    state: &mut GdnBlockState,
    workspace: &'a mut GdnWorkspace,
    weights: &GdnBlockWeights<'_>,
    hidden: &[f32],
    out: &'a mut [f32],
) -> GdnBlockStages<'a> {
    let shape = state.shape;
    shape.validate();
    assert_eq!(shape, workspace.shape, "workspace/state shape mismatch");
    let h = shape.hidden_size;
    let tokens = hidden.len() / h;
    assert_eq!(hidden.len(), tokens * h, "hidden length must be a multiple of hidden_size");
    assert!(tokens <= workspace.max_tokens, "token count exceeds workspace capacity");
    assert_eq!(out.len(), tokens * h, "output length mismatch");
    let vh = shape.num_v_heads;
    let kd = shape.key_dim;
    let vd = shape.value_dim;
    let group = shape.group_size();
    let conv_kernel = shape.conv_kernel;
    let conv_dim = shape.conv_dim();
    let key_total = shape.key_total();
    let value_total = shape.value_total();
    let conv_state_len = conv_kernel - 1;

    if tokens == 0 {
        return GdnBlockStages {
            conv_output: &workspace.conv_out[..0],
            beta: &workspace.beta[..0],
            g: &workspace.g[..0],
            query: &workspace.query[..0],
            key: &workspace.key[..0],
            value: &workspace.value[..0],
            core_attn_output: &workspace.core[..0],
            normed_output: &workspace.normed[..0],
            output: &out[..0],
        };
    }

    assert!(weights.in_proj_qkv.is_shape(conv_dim, h), "in_proj_qkv shape");
    assert!(weights.in_proj_z.is_shape(value_total, h), "in_proj_z shape");
    assert!(weights.in_proj_b.is_shape(vh, h), "in_proj_b shape");
    assert!(weights.in_proj_a.is_shape(vh, h), "in_proj_a shape");
    assert_eq!(weights.conv1d.len(), conv_dim * conv_kernel, "conv1d length");
    assert_eq!(weights.dt_bias.len(), vh, "dt_bias length");
    assert_eq!(weights.a_log.len(), vh, "a_log length");
    assert_eq!(weights.norm_weight.len(), vd, "norm_weight length");
    assert!(weights.out_proj.is_shape(h, value_total), "out_proj shape");

    // 1. Input projections.
    linear_into(
        hidden,
        &weights.in_proj_qkv,
        &mut workspace.proj_qkv[..tokens * conv_dim],
        tokens,
        conv_dim,
        h,
        &workspace.ctx,
        &mut workspace.quant,
    );
    linear_into(
        hidden,
        &weights.in_proj_z,
        &mut workspace.z[..tokens * value_total],
        tokens,
        value_total,
        h,
        &workspace.ctx,
        &mut workspace.quant,
    );
    linear_into(
        hidden,
        &weights.in_proj_b,
        &mut workspace.beta[..tokens * vh],
        tokens,
        vh,
        h,
        &workspace.ctx,
        &mut workspace.quant,
    );
    linear_into(
        hidden,
        &weights.in_proj_a,
        &mut workspace.g[..tokens * vh],
        tokens,
        vh,
        h,
        &workspace.ctx,
        &mut workspace.quant,
    );
    for t in 0..tokens {
        for v in 0..vh {
            let idx = t * vh + v;
            let a_val = workspace.g[idx];
            workspace.beta[idx] = sigmoid_f32(workspace.beta[idx]);
            let z = a_val + weights.dt_bias[v];
            workspace.g[idx] = -weights.a_log[v].exp() * softplus_f32(z);
        }
    }

    // 2. Causal depthwise convolution (SiLU) over the raw qkv projection;
    //    state.conv_state keeps the last K-1 raw rows for incremental calls.
    {
        let proj = &workspace.proj_qkv[..tokens * conv_dim];
        let conv_out = &mut workspace.conv_out[..tokens * conv_dim];
        for t in 0..tokens {
            let mixed = &proj[t * conv_dim..(t + 1) * conv_dim];
            for c in 0..conv_dim {
                let wrow = &weights.conv1d[c * conv_kernel..(c + 1) * conv_kernel];
                let mut acc = 0.0f32;
                for j in 0..conv_state_len {
                    acc += wrow[j] * state.conv_state[j * conv_dim + c];
                }
                acc += wrow[conv_state_len] * mixed[c];
                conv_out[t * conv_dim + c] = acc / (1.0 + (-acc).exp());
            }
            // Shift the history one row and append this token's raw projection.
            state.conv_state.copy_within(conv_dim.., 0);
            let last = (conv_state_len - 1) * conv_dim;
            state.conv_state[last..last + conv_dim].copy_from_slice(mixed);
        }
    }

    // 3. Split q/k/v, repeat q/k across grouped value heads, and L2-normalize.
    {
        let conv_out = &workspace.conv_out[..tokens * conv_dim];
        let query = &mut workspace.query[..tokens * vh * kd];
        let key = &mut workspace.key[..tokens * vh * kd];
        let value = &mut workspace.value[..tokens * value_total];
        let inv_sqrt_dk = 1.0f32 / (kd as f32).sqrt();
        for t in 0..tokens {
            let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
            let q_all = &row[..key_total];
            let k_all = &row[key_total..2 * key_total];
            let v_all = &row[2 * key_total..];
            value[t * value_total..(t + 1) * value_total].copy_from_slice(v_all);
            for hv in 0..vh {
                let hk = hv / group;
                let q_dst = &mut query[(t * vh + hv) * kd..(t * vh + hv + 1) * kd];
                let k_dst = &mut key[(t * vh + hv) * kd..(t * vh + hv + 1) * kd];
                write_l2norm_scaled(&q_all[hk * kd..(hk + 1) * kd], q_dst, inv_sqrt_dk);
                write_l2norm_scaled(&k_all[hk * kd..(hk + 1) * kd], k_dst, 1.0);
            }
        }
    }

    // 4. Token-by-token grouped recurrence with persistent FP32 state.
    {
        let beta = &workspace.beta[..tokens * vh];
        let g = &workspace.g[..tokens * vh];
        let query = &workspace.query[..tokens * vh * kd];
        let key = &workspace.key[..tokens * vh * kd];
        let value = &workspace.value[..tokens * value_total];
        let core = &mut workspace.core[..tokens * value_total];
        let delta = &mut workspace.delta[..vd];
        let state_data = state.recurrent.as_mut_slice();
        for t in 0..tokens {
            for hv in 0..vh {
                let s_off = hv * kd * vd;
                let s = &mut state_data[s_off..s_off + kd * vd];
                let decay = g[t * vh + hv].exp();
                for x in s.iter_mut() {
                    *x *= decay;
                }
                let k_row = &key[(t * vh + hv) * kd..(t * vh + hv + 1) * kd];
                let q_row = &query[(t * vh + hv) * kd..(t * vh + hv + 1) * kd];
                let v_row = &value[(t * vh + hv) * vd..(t * vh + hv + 1) * vd];
                let beta_t = beta[t * vh + hv];
                for dv_i in 0..vd {
                    let mut mem = 0.0f32;
                    for dk_i in 0..kd {
                        mem += s[dk_i * vd + dv_i] * k_row[dk_i];
                    }
                    delta[dv_i] = (v_row[dv_i] - mem) * beta_t;
                }
                for dk_i in 0..kd {
                    let kd_val = k_row[dk_i];
                    let row = &mut s[dk_i * vd..(dk_i + 1) * vd];
                    for dv_i in 0..vd {
                        row[dv_i] += kd_val * delta[dv_i];
                    }
                }
                let out_row = &mut core[(t * vh + hv) * vd..(t * vh + hv + 1) * vd];
                for dv_i in 0..vd {
                    let mut acc = 0.0f32;
                    for dk_i in 0..kd {
                        acc += s[dk_i * vd + dv_i] * q_row[dk_i];
                    }
                    out_row[dv_i] = acc;
                }
            }
        }
    }

    // 5. Gated RMSNorm per value head (sigmoid gate) and output projection.
    {
        let core = &workspace.core[..tokens * value_total];
        let z = &workspace.z[..tokens * value_total];
        let normed = &mut workspace.normed[..tokens * value_total];
        let inv_vd = 1.0f32 / vd as f32;
        let eps = 1e-6f32;
        for row_i in 0..tokens * vh {
            let src = &core[row_i * vd..(row_i + 1) * vd];
            let gate = &z[row_i * vd..(row_i + 1) * vd];
            let dst = &mut normed[row_i * vd..(row_i + 1) * vd];
            let mut var = 0.0f32;
            for &x in src {
                var += x * x;
            }
            let inv = (var * inv_vd + eps).sqrt().recip();
            for j in 0..vd {
                dst[j] = src[j] * inv * weights.norm_weight[j] * sigmoid_f32(gate[j]);
            }
        }
    }
    {
        let normed = &workspace.normed[..tokens * value_total];
        linear_into(
            normed,
            &weights.out_proj,
            out,
            tokens,
            h,
            value_total,
            &workspace.ctx,
            &mut workspace.quant,
        );
    }

    GdnBlockStages {
        conv_output: &workspace.conv_out[..tokens * conv_dim],
        beta: &workspace.beta[..tokens * vh],
        g: &workspace.g[..tokens * vh],
        query: &workspace.query[..tokens * vh * kd],
        key: &workspace.key[..tokens * vh * kd],
        value: &workspace.value[..tokens * value_total],
        core_attn_output: &workspace.core[..tokens * value_total],
        normed_output: &workspace.normed[..tokens * value_total],
        output: &out[..tokens * h],
    }
}
