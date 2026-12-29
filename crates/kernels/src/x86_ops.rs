//! AVX-512F elementwise helpers used by the automatic x86_64 backend.
#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
unsafe fn hsum512(v: __m512) -> f32 {
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps::<1>(v);
    let s = _mm256_add_ps(lo, hi);
    let slo = _mm256_castps256_ps128(s);
    let shi = _mm256_extractf128_ps::<1>(s);
    let s = _mm_add_ps(slo, shi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn exp512(x: __m512) -> __m512 {
    let log2e = _mm512_set1_ps(core::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm512_set1_ps(1.428_606_8e-6_f32);
    let n = _mm512_cvtps_epi32(_mm512_mul_ps(x, log2e));
    let nf = _mm512_cvtepi32_ps(n);
    let r = _mm512_fnmadd_ps(nf, ln2_hi, x);
    let r = _mm512_fnmadd_ps(nf, ln2_lo, r);
    let mut p = _mm512_set1_ps(1.0 / 720.0);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    let n = _mm512_min_epi32(_mm512_max_epi32(n, _mm512_set1_epi32(-126)), _mm512_set1_epi32(127));
    let pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(n, _mm512_set1_epi32(127)),
        23,
    ));
    _mm512_mul_ps(p, pow2)
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(ap.add(i + 16)),
            _mm512_loadu_ps(bp.add(i + 16)),
            acc1,
        );
        i += 32;
    }
    while i + 16 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
        i += 16;
    }
    let mut s = hsum512(_mm512_add_ps(acc0, acc1));
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len().min(w.len()).min(out.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(xp.add(i));
        acc = _mm512_fmadd_ps(v, v, acc);
        i += 16;
    }
    let mut sum = hsum512(acc);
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn silu_mul(gate: &mut [f32], up: &[f32], silu_only: bool) {
    let n = gate.len().min(if silu_only { gate.len() } else { up.len() });
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let one = _mm512_set1_ps(1.0);
    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(gp.add(i));
        let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
        let e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), ax));
        let denom = _mm512_add_ps(one, e);
        let pos = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_setzero_ps());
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let p = x.as_mut_ptr();
    let mut mx = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        mx = _mm512_max_ps(mx, _mm512_loadu_ps(p.add(i)));
        i += 16;
    }
    let mut max = _mm512_reduce_max_ps(mx);
    while i < n {
        max = max.max(*p.add(i));
        i += 1;
    }
    let vmax = _mm512_set1_ps(max);
    let mut sumv = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let e = exp512(_mm512_sub_ps(_mm512_loadu_ps(p.add(i)), vmax));
        _mm512_storeu_ps(p.add(i), e);
        sumv = _mm512_add_ps(sumv, e);
        i += 16;
    }
    let mut sum = hsum512(sumv);
    while i < n {
        let e = (*p.add(i) - max).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    let inv = _mm512_set1_ps(1.0 / sum);
    let mut i = 0usize;
    while i + 16 <= n {
        _mm512_storeu_ps(p.add(i), _mm512_mul_ps(_mm512_loadu_ps(p.add(i)), inv));
        i += 16;
    }
    while i < n {
        *p.add(i) *= 1.0 / sum;
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn weighted_sum(weights: &[f32], v: &[f32], out: &mut [f32], n_vec: usize, dim: usize) {
    let o = out.as_mut_ptr();
    let mut j = 0usize;
    while j + 16 <= dim {
        let mut acc = _mm512_setzero_ps();
        for t in 0..n_vec {
            let p = _mm512_set1_ps(*weights.get_unchecked(t));
            let vv = _mm512_loadu_ps(v.as_ptr().add(t * dim + j));
            acc = _mm512_fmadd_ps(p, vv, acc);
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

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256(x: __m256) -> __m256 {
    let log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6_f32);
    let n = _mm256_cvtps_epi32(_mm256_mul_ps(x, log2e));
    let nf = _mm256_cvtepi32_ps(n);
    let r = _mm256_fnmadd_ps(nf, ln2_hi, x);
    let r = _mm256_fnmadd_ps(nf, ln2_lo, r);
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let n = _mm256_min_epi32(
        _mm256_max_epi32(n, _mm256_set1_epi32(-126)),
        _mm256_set1_epi32(127),
    );
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        n,
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(p, pow2)
}

#[cfg(test)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp256_bench(x: &[f32]) -> [f32; 8] {
    let v = exp256(_mm256_loadu_ps(x.as_ptr()));
    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), v);
    out
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let mut s = hsum256(_mm256_add_ps(acc0, acc1));
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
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

#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_avx2(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len().min(w.len()).min(out.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        acc = _mm256_fmadd_ps(v, v, acc);
        i += 8;
    }
    let mut sum = hsum256(acc);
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

#[target_feature(enable = "avx2,fma")]
pub unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32], silu_only: bool) {
    let n = gate.len().min(if silu_only { gate.len() } else { up.len() });
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let abs_mask = _mm256_set1_epi32(0x7fff_ffff);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(gp.add(i));
        let ax = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(x), abs_mask));
        let e = exp256(_mm256_sub_ps(zero, ax));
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

#[target_feature(enable = "avx2,fma")]
pub unsafe fn softmax_avx2(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let p = x.as_mut_ptr();
    let mut mx = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        mx = _mm256_max_ps(mx, _mm256_loadu_ps(p.add(i)));
        i += 8;
    }
    let mut max = {
        let mut a = [0.0f32; 8];
        _mm256_storeu_ps(a.as_mut_ptr(), mx);
        a.into_iter().fold(f32::NEG_INFINITY, f32::max)
    };
    while i < n {
        max = max.max(*p.add(i));
        i += 1;
    }
    let vmax = _mm256_set1_ps(max);
    let mut sumv = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vmax));
        _mm256_storeu_ps(p.add(i), e);
        sumv = _mm256_add_ps(sumv, e);
        i += 8;
    }
    let mut sum = hsum256(sumv);
    while i < n {
        let e = (*p.add(i) - max).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    let inv = _mm256_set1_ps(1.0 / sum);
    let mut i = 0usize;
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), inv));
        i += 8;
    }
    while i < n {
        *p.add(i) *= 1.0 / sum;
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn weighted_sum_avx2(weights: &[f32], v: &[f32], out: &mut [f32], n_vec: usize, dim: usize) {
    let o = out.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= dim {
        let mut acc = _mm256_setzero_ps();
        for t in 0..n_vec {
            let p = _mm256_set1_ps(*weights.get_unchecked(t));
            let vv = _mm256_loadu_ps(v.as_ptr().add(t * dim + j));
            acc = _mm256_fmadd_ps(p, vv, acc);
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

#[target_feature(enable = "avx2,f16c")]
pub unsafe fn dequantize_f16(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let a = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i).cast()));
        let b = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i + 8).cast()));
        _mm256_storeu_ps(dp.add(i), a);
        _mm256_storeu_ps(dp.add(i + 8), b);
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i).cast())));
        i += 8;
    }
    while i < n {
        *dp.add(i) = half_to_f32_scalar(*sp.add(i));
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn half_to_f32_scalar(bits: u16) -> f32 {
    let h = [bits, 0, 0, 0, 0, 0, 0, 0];
    let v = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast()));
    let mut out = [0.0f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), v);
    out[0]
}

/// Fused single-query attention head: scores + softmax + weighted sum with
/// arithmetic identical to `dot_f32` + `softmax` + `weighted_sum`.
#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn attention_head(q: &[f32], k: &[f32], v: &[f32], len: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    let hd = q.len();
    let ap = q.as_ptr();
    for p in 0..len {
        let bp = k.as_ptr().add(p * hd);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= hd {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)), acc1);
            i += 32;
        }
        while i + 16 <= hd {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
            i += 16;
        }
        let mut s = hsum512(_mm512_add_ps(acc0, acc1));
        while i < hd {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        *scores.get_unchecked_mut(p) = s * scale;
    }
    softmax(scores);
    weighted_sum(scores, &v[..len * hd], out, len, hd);
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn attention_head_avx2(q: &[f32], k: &[f32], v: &[f32], len: usize, scale: f32, scores: &mut [f32], out: &mut [f32]) {
    let hd = q.len();
    let ap = q.as_ptr();
    for p in 0..len {
        let bp = k.as_ptr().add(p * hd);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= hd {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= hd {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            i += 8;
        }
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        while i < hd {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        *scores.get_unchecked_mut(p) = s * scale;
    }
    softmax_avx2(scores);
    weighted_sum_avx2(scores, &v[..len * hd], out, len, hd);
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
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

#[target_feature(enable = "avx2,fma")]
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
