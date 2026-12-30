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
