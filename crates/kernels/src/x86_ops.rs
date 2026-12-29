//! AVX-512F and AVX2 elementwise helpers used by the automatic x86_64 backend.
//!
//! Every helper reproduces `scalar::*` / the portable fallback operation order
//! bit-for-bit: SIMD computes elementwise products in parallel, while any
//! reduction uses the scalar operand order and separate multiply/add rounding
//! (no FMA contraction). Transcendental `exp` calls use the same Rust `f32::exp`
//! as the scalar path.
#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

#[inline(always)]
unsafe fn hsum4_scalar_order(acc: __m128) -> f32 {
    let s01 = _mm_add_ss(acc, _mm_shuffle_ps::<0x55>(acc, acc));
    let s23 = _mm_add_ss(
        _mm_shuffle_ps::<0xAA>(acc, acc),
        _mm_shuffle_ps::<0xFF>(acc, acc),
    );
    _mm_cvtss_f32(_mm_add_ss(s01, s23))
}

#[inline(always)]
unsafe fn dot_sse_row(qp: *const f32, kp: *const f32, n: usize) -> f32 {
    let mut acc = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 4 <= n {
        acc = _mm_add_ps(
            acc,
            _mm_mul_ps(_mm_loadu_ps(qp.add(i)), _mm_loadu_ps(kp.add(i))),
        );
        i += 4;
    }
    let mut s = hsum4_scalar_order(acc);
    while i < n {
        s += *qp.add(i) * *kp.add(i);
        i += 1;
    }
    s
}

#[inline(always)]
unsafe fn dot_sse_slices(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    dot_sse_row(a.as_ptr(), b.as_ptr(), n)
}

#[inline(never)]
unsafe fn attention_scores(
    q: &[f32],
    k: &[f32],
    len: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let hd = q.len();
    let ap = q.as_ptr();
    let mut p = 0usize;
    while p + 8 <= len {
        let k0 = k.as_ptr().add(p * hd);
        let k1 = k.as_ptr().add((p + 1) * hd);
        let k2 = k.as_ptr().add((p + 2) * hd);
        let k3 = k.as_ptr().add((p + 3) * hd);
        let k4 = k.as_ptr().add((p + 4) * hd);
        let k5 = k.as_ptr().add((p + 5) * hd);
        let k6 = k.as_ptr().add((p + 6) * hd);
        let k7 = k.as_ptr().add((p + 7) * hd);
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm_setzero_ps(),
            _mm_setzero_ps(),
            _mm_setzero_ps(),
            _mm_setzero_ps(),
        );
        let (mut a4, mut a5, mut a6, mut a7) = (
            _mm_setzero_ps(),
            _mm_setzero_ps(),
            _mm_setzero_ps(),
            _mm_setzero_ps(),
        );
        let mut i = 0usize;
        while i + 4 <= hd {
            let qv = _mm_loadu_ps(ap.add(i));
            a0 = _mm_add_ps(a0, _mm_mul_ps(qv, _mm_loadu_ps(k0.add(i))));
            a1 = _mm_add_ps(a1, _mm_mul_ps(qv, _mm_loadu_ps(k1.add(i))));
            a2 = _mm_add_ps(a2, _mm_mul_ps(qv, _mm_loadu_ps(k2.add(i))));
            a3 = _mm_add_ps(a3, _mm_mul_ps(qv, _mm_loadu_ps(k3.add(i))));
            a4 = _mm_add_ps(a4, _mm_mul_ps(qv, _mm_loadu_ps(k4.add(i))));
            a5 = _mm_add_ps(a5, _mm_mul_ps(qv, _mm_loadu_ps(k5.add(i))));
            a6 = _mm_add_ps(a6, _mm_mul_ps(qv, _mm_loadu_ps(k6.add(i))));
            a7 = _mm_add_ps(a7, _mm_mul_ps(qv, _mm_loadu_ps(k7.add(i))));
            i += 4;
        }
        let (mut s0, mut s1, mut s2, mut s3) = (
            hsum4_scalar_order(a0),
            hsum4_scalar_order(a1),
            hsum4_scalar_order(a2),
            hsum4_scalar_order(a3),
        );
        let (mut s4, mut s5, mut s6, mut s7) = (
            hsum4_scalar_order(a4),
            hsum4_scalar_order(a5),
            hsum4_scalar_order(a6),
            hsum4_scalar_order(a7),
        );
        while i < hd {
            let qv = *ap.add(i);
            s0 += qv * *k0.add(i);
            s1 += qv * *k1.add(i);
            s2 += qv * *k2.add(i);
            s3 += qv * *k3.add(i);
            s4 += qv * *k4.add(i);
            s5 += qv * *k5.add(i);
            s6 += qv * *k6.add(i);
            s7 += qv * *k7.add(i);
            i += 1;
        }
        *scores.get_unchecked_mut(p) = s0 * scale;
        *scores.get_unchecked_mut(p + 1) = s1 * scale;
        *scores.get_unchecked_mut(p + 2) = s2 * scale;
        *scores.get_unchecked_mut(p + 3) = s3 * scale;
        *scores.get_unchecked_mut(p + 4) = s4 * scale;
        *scores.get_unchecked_mut(p + 5) = s5 * scale;
        *scores.get_unchecked_mut(p + 6) = s6 * scale;
        *scores.get_unchecked_mut(p + 7) = s7 * scale;
        p += 8;
    }
    while p < len {
        let s = dot_sse_row(ap, k.as_ptr().add(p * hd), hd);
        *scores.get_unchecked_mut(p) = s * scale;
        p += 1;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_sse_slices(a, b)
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let a = _mm512_loadu_ps(d.add(i));
        let b = _mm512_loadu_ps(s.add(i));
        _mm512_storeu_ps(d.add(i), _mm512_add_ps(a, b));
        i += 16;
    }
    while i < n {
        *d.add(i) += *s.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len().min(w.len()).min(out.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(xp.add(i));
        let sq = _mm512_mul_ps(v, v);
        let mut prod = [0.0f32; 16];
        _mm512_storeu_ps(prod.as_mut_ptr(), sq);
        for &p in &prod {
            sum += p;
        }
        i += 16;
    }
    while i < n {
        let v = *xp.add(i);
        sum += v * v;
        i += 1;
    }
    let scale = 1.0f32 / (sum / x.len() as f32 + eps).sqrt();
    let vs = _mm512_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(xp.add(i));
        let wt = _mm512_loadu_ps(wp.add(i));
        _mm512_storeu_ps(op.add(i), _mm512_mul_ps(_mm512_mul_ps(v, vs), wt));
        i += 16;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * scale * *wp.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn silu_mul(gate: &mut [f32], up: &[f32], silu_only: bool) {
    let n = gate.len().min(if silu_only { gate.len() } else { up.len() });
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let sign_mask = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(gp.add(i));
        let neg_abs = _mm512_castsi512_ps(_mm512_or_si512(
            _mm512_castps_si512(x),
            sign_mask,
        ));
        let mut z = [0.0f32; 16];
        _mm512_storeu_ps(z.as_mut_ptr(), neg_abs);
        for v in &mut z {
            *v = v.exp();
        }
        let e = _mm512_loadu_ps(z.as_ptr());
        let denom = _mm512_add_ps(one, e);
        let pos = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, zero);
        let num = _mm512_mask_blend_ps(pos, e, one);
        let sig = _mm512_div_ps(num, denom);
        let mut y = _mm512_mul_ps(x, sig);
        if !silu_only {
            y = _mm512_mul_ps(y, _mm512_loadu_ps(up_p.add(i)));
        }
        _mm512_storeu_ps(gp.add(i), y);
        i += 16;
    }
    while i < n {
        let x = *gp.add(i);
        let e = (-x.abs()).exp();
        let sig = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
        let mut y = x * sig;
        if !silu_only {
            y *= *up_p.add(i);
        }
        *gp.add(i) = y;
        i += 1;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let p = x.as_mut_ptr();
    let mut max = f32::NEG_INFINITY;
    for i in 0..n {
        let v = *p.add(i);
        if v > max {
            max = v;
        }
    }
    let vmax = _mm512_set1_ps(max);
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i + 16 <= n {
        let d = _mm512_sub_ps(_mm512_loadu_ps(p.add(i)), vmax);
        let mut diff = [0.0f32; 16];
        _mm512_storeu_ps(diff.as_mut_ptr(), d);
        for (k, v) in diff.iter().enumerate() {
            let e = (*v).exp();
            *p.add(i + k) = e;
            sum += e;
        }
        i += 16;
    }
    while i < n {
        let e = (*p.add(i) - max).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let vinv = _mm512_set1_ps(inv);
    let mut i = 0usize;
    while i + 16 <= n {
        _mm512_storeu_ps(p.add(i), _mm512_mul_ps(_mm512_loadu_ps(p.add(i)), vinv));
        i += 16;
    }
    while i < n {
        *p.add(i) *= inv;
        i += 1;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn weighted_sum(weights: &[f32], v: &[f32], out: &mut [f32], n_vec: usize, dim: usize) {
    let o = out.as_mut_ptr();
    let mut j = 0usize;
    while j + 64 <= dim {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        for t in 0..n_vec {
            let p = _mm512_set1_ps(*weights.get_unchecked(t));
            let row = v.as_ptr().add(t * dim + j);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(p, _mm512_loadu_ps(row)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(p, _mm512_loadu_ps(row.add(16))));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(p, _mm512_loadu_ps(row.add(32))));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(p, _mm512_loadu_ps(row.add(48))));
        }
        _mm512_storeu_ps(o.add(j), a0);
        _mm512_storeu_ps(o.add(j + 16), a1);
        _mm512_storeu_ps(o.add(j + 32), a2);
        _mm512_storeu_ps(o.add(j + 48), a3);
        j += 64;
    }
    while j + 16 <= dim {
        let mut acc = _mm512_setzero_ps();
        for t in 0..n_vec {
            let p = _mm512_set1_ps(*weights.get_unchecked(t));
            let vv = _mm512_loadu_ps(v.as_ptr().add(t * dim + j));
            acc = _mm512_add_ps(acc, _mm512_mul_ps(p, vv));
        }
        _mm512_storeu_ps(o.add(j), acc);
        j += 16;
    }
    while j < dim {
        let mut acc = 0.0f32;
        for t in 0..n_vec {
            acc += *weights.get_unchecked(t) * *v.get_unchecked(t * dim + j);
        }
        *o.add(j) = acc;
        j += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    dot_sse_slices(a, b)
}

#[target_feature(enable = "avx2")]
pub unsafe fn vec_add_inplace_avx2(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(d.add(i));
        let b = _mm256_loadu_ps(s.add(i));
        _mm256_storeu_ps(d.add(i), _mm256_add_ps(a, b));
        i += 8;
    }
    while i < n {
        *d.add(i) += *s.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn rmsnorm_avx2(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len().min(w.len()).min(out.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        let sq = _mm256_mul_ps(v, v);
        let mut prod = [0.0f32; 8];
        _mm256_storeu_ps(prod.as_mut_ptr(), sq);
        for &p in &prod {
            sum += p;
        }
        i += 8;
    }
    while i < n {
        let v = *xp.add(i);
        sum += v * v;
        i += 1;
    }
    let scale = 1.0f32 / (sum / x.len() as f32 + eps).sqrt();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        let wt = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_mul_ps(v, vs), wt));
        i += 8;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * scale * *wp.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32], silu_only: bool) {
    let n = gate.len().min(if silu_only { gate.len() } else { up.len() });
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let sign_mask = _mm256_set1_epi32(0x8000_0000u32 as i32);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(gp.add(i));
        let neg_abs = _mm256_castsi256_ps(_mm256_or_si256(
            _mm256_castps_si256(x),
            sign_mask,
        ));
        let mut z = [0.0f32; 8];
        _mm256_storeu_ps(z.as_mut_ptr(), neg_abs);
        for v in &mut z {
            *v = v.exp();
        }
        let e = _mm256_loadu_ps(z.as_ptr());
        let denom = _mm256_add_ps(one, e);
        let pos = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
        let num = _mm256_blendv_ps(e, one, pos);
        let sig = _mm256_div_ps(num, denom);
        let mut y = _mm256_mul_ps(x, sig);
        if !silu_only {
            y = _mm256_mul_ps(y, _mm256_loadu_ps(up_p.add(i)));
        }
        _mm256_storeu_ps(gp.add(i), y);
        i += 8;
    }
    while i < n {
        let x = *gp.add(i);
        let e = (-x.abs()).exp();
        let sig = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
        let mut y = x * sig;
        if !silu_only {
            y *= *up_p.add(i);
        }
        *gp.add(i) = y;
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn softmax_avx2(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let p = x.as_mut_ptr();
    let mut max = f32::NEG_INFINITY;
    for i in 0..n {
        let v = *p.add(i);
        if v > max {
            max = v;
        }
    }
    let vmax = _mm256_set1_ps(max);
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vmax);
        let mut diff = [0.0f32; 8];
        _mm256_storeu_ps(diff.as_mut_ptr(), d);
        for (k, v) in diff.iter().enumerate() {
            let e = (*v).exp();
            *p.add(i + k) = e;
            sum += e;
        }
        i += 8;
    }
    while i < n {
        let e = (*p.add(i) - max).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vinv));
        i += 8;
    }
    while i < n {
        *p.add(i) *= inv;
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn weighted_sum_avx2(weights: &[f32], v: &[f32], out: &mut [f32], n_vec: usize, dim: usize) {
    let o = out.as_mut_ptr();
    let mut j = 0usize;
    while j + 32 <= dim {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        for t in 0..n_vec {
            let p = _mm256_set1_ps(*weights.get_unchecked(t));
            let row = v.as_ptr().add(t * dim + j);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(p, _mm256_loadu_ps(row)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(p, _mm256_loadu_ps(row.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(p, _mm256_loadu_ps(row.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(p, _mm256_loadu_ps(row.add(24))));
        }
        _mm256_storeu_ps(o.add(j), a0);
        _mm256_storeu_ps(o.add(j + 8), a1);
        _mm256_storeu_ps(o.add(j + 16), a2);
        _mm256_storeu_ps(o.add(j + 24), a3);
        j += 32;
    }
    while j + 8 <= dim {
        let mut acc = _mm256_setzero_ps();
        for t in 0..n_vec {
            let p = _mm256_set1_ps(*weights.get_unchecked(t));
            let vv = _mm256_loadu_ps(v.as_ptr().add(t * dim + j));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(p, vv));
        }
        _mm256_storeu_ps(o.add(j), acc);
        j += 8;
    }
    while j < dim {
        let mut acc = 0.0f32;
        for t in 0..n_vec {
            acc += *weights.get_unchecked(t) * *v.get_unchecked(t * dim + j);
        }
        *o.add(j) = acc;
        j += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn cvt_store_f16x8(sp: *const u16, dp: *mut f32) {
    let v = _mm256_cvtph_ps(_mm_loadu_si128(sp.cast()));
    if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v, v)) != 0 {
        for k in 0..8 {
            *dp.add(k) = crate::quant::f16_to_f32(*sp.add(k));
        }
    } else {
        _mm256_storeu_ps(dp, v);
    }
}

#[target_feature(enable = "avx2,f16c")]
pub unsafe fn dequantize_f16(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        cvt_store_f16x8(sp.add(i), dp.add(i));
        cvt_store_f16x8(sp.add(i + 8), dp.add(i + 8));
        i += 16;
    }
    while i + 8 <= n {
        cvt_store_f16x8(sp.add(i), dp.add(i));
        i += 8;
    }
    while i < n {
        *dp.add(i) = crate::quant::f16_to_f32(*sp.add(i));
        i += 1;
    }
}

/// Fused single-query attention head with arithmetic bit-identical to the
/// scalar fallback (`dot_f32` + `softmax` + `weighted_sum`).
#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn attention_head(q: &[f32], k: &[f32], v: &[f32], len: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    let hd = q.len();
    attention_scores(q, k, len, scale, scores);
    softmax(&mut scores[..len]);
    weighted_sum(&scores[..len], &v[..len * hd], out, len, hd);
}

#[target_feature(enable = "avx2")]
pub unsafe fn attention_head_avx2(q: &[f32], k: &[f32], v: &[f32], len: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    let hd = q.len();
    attention_scores(q, k, len, scale, scores);
    softmax_avx2(&mut scores[..len]);
    weighted_sum_avx2(&scores[..len], &v[..len * hd], out, len, hd);
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
pub unsafe fn rope(layout: crate::RopeLayout, x: &mut [f32], n_heads: usize, head_dim: usize, rope_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = rope_dim / 2;
    match layout {
        crate::RopeLayout::NeoX => {
            for h in 0..n_heads {
                let base = h * head_dim;
                let xp = x.as_mut_ptr().add(base);
                let mut j = 0usize;
                while j + 16 <= half {
                    let a = _mm512_loadu_ps(xp.add(j));
                    let b = _mm512_loadu_ps(xp.add(half + j));
                    let c = _mm512_loadu_ps(cos.as_ptr().add(j));
                    let s = _mm512_loadu_ps(sin.as_ptr().add(j));
                    let o1 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
                    let o2 = _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c));
                    _mm512_storeu_ps(xp.add(j), o1);
                    _mm512_storeu_ps(xp.add(half + j), o2);
                    j += 16;
                }
                while j < half {
                    let a = *xp.add(j);
                    let b = *xp.add(half + j);
                    let (c, s) = (*cos.get_unchecked(j), *sin.get_unchecked(j));
                    *xp.add(j) = a * c - b * s;
                    *xp.add(half + j) = a * s + b * c;
                    j += 1;
                }
            }
        }
        crate::RopeLayout::Adjacent => {
            for h in 0..n_heads {
                let base = h * head_dim;
                let xp = x.as_mut_ptr().add(base);
                for j in 0..half {
                    let a = *xp.add(2 * j);
                    let b = *xp.add(2 * j + 1);
                    let (c, s) = (*cos.get_unchecked(j), *sin.get_unchecked(j));
                    *xp.add(2 * j) = a * c - b * s;
                    *xp.add(2 * j + 1) = a * s + b * c;
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn rope_avx2(layout: crate::RopeLayout, x: &mut [f32], n_heads: usize, head_dim: usize, rope_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = rope_dim / 2;
    match layout {
        crate::RopeLayout::NeoX => {
            for h in 0..n_heads {
                let base = h * head_dim;
                let xp = x.as_mut_ptr().add(base);
                let mut j = 0usize;
                while j + 8 <= half {
                    let a = _mm256_loadu_ps(xp.add(j));
                    let b = _mm256_loadu_ps(xp.add(half + j));
                    let c = _mm256_loadu_ps(cos.as_ptr().add(j));
                    let s = _mm256_loadu_ps(sin.as_ptr().add(j));
                    let o1 = _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s));
                    let o2 = _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c));
                    _mm256_storeu_ps(xp.add(j), o1);
                    _mm256_storeu_ps(xp.add(half + j), o2);
                    j += 8;
                }
                while j < half {
                    let a = *xp.add(j);
                    let b = *xp.add(half + j);
                    let (c, s) = (*cos.get_unchecked(j), *sin.get_unchecked(j));
                    *xp.add(j) = a * c - b * s;
                    *xp.add(half + j) = a * s + b * c;
                    j += 1;
                }
            }
        }
        crate::RopeLayout::Adjacent => {
            for h in 0..n_heads {
                let base = h * head_dim;
                let xp = x.as_mut_ptr().add(base);
                for j in 0..half {
                    let a = *xp.add(2 * j);
                    let b = *xp.add(2 * j + 1);
                    let (c, s) = (*cos.get_unchecked(j), *sin.get_unchecked(j));
                    *xp.add(2 * j) = a * c - b * s;
                    *xp.add(2 * j + 1) = a * s + b * c;
                }
            }
        }
    }
}
