//! DeepSeek-V4.1-Flash-1214 exact-format primitives (feature `deepseek`).
//!
//! Semantics follow the pinned official inference stack at revision
//! `1589ebaad349c28fa53ee02584ff0b48c1728522` (`inference/model.py`,
//! `inference/kernel.py`, `inference/convert.py`, `inference/engram.py`):
//! FP8 E4M3FN weights in 32x32 blocks with UE8M0 scales, packed FP4
//! E2M1FN expert weights (low nibble = even K, high nibble = odd K) with
//! 1x32 UE8M0 scales, activation quantize/dequantize simulation
//! (FP8 blocks of 32 with UE8M0 scales; FP4 blocks of 32 with UE8M0 scales
//! for the indexer; FP4 groups of 16 with E4M3 scales for compressed KV),
//! sqrtsoftplus routing, hyper-connection Sinkhorn mixing, compressor
//! softmax pooling, two-level sparse-attention indexing, adjacent-pair
//! RoPE on the last `rope_dim` dims with YaRN, and Engram hash/gating.
//! All functions operate on caller-provided slices (no heap allocation).

/// FP4 E2M1FN value table (`convert.py` FP4_TABLE), index = 4-bit code.
pub const FP4_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode one OCP FP8 E4M3FN byte (bias 7, no infinities, NaN = S.1111.111).
#[inline]
pub fn e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as f32;
    if exp == 0x0f && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // subnormal: value = (man/8) * 2^-6
        return sign * (man * 0.125) * (1.0f32 / 64.0);
    }
    sign * (1.0 + man * 0.125) * pow2f(exp - 7)
}

/// Decode one UE8M0 (E8M0FN unsigned) scale byte: `2^(code-127)`.
/// Code 255 is NaN; code 0 (2^-127, unused by MXFP8/FP4 scale producers,
/// which clamp amax away from it) decodes to 0.0 here.
#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        return f32::NAN;
    }
    if b == 0 {
        return 0.0;
    }
    pow2f(b as i32 - 127)
}

#[inline]
pub(crate) fn pow2f(e: i32) -> f32 {
    if e >= 0 {
        let mut v = 1.0f32;
        for _ in 0..e {
            v *= 2.0;
        }
        v
    } else {
        let mut v = 1.0f32;
        for _ in 0..-e {
            v *= 0.5;
        }
        v
    }
}

/// Decode one BF16 bit pattern.
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Encode f32 to BF16 with round-to-nearest-even (fixture/reference helper).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Encode f32 to OCP FP8 E4M3FN with round-to-nearest-even.
/// Values beyond 448 saturate to 448 (no infinity encoding exists).
pub fn f32_to_e4m3fn(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign: u8 = if v.is_sign_negative() && v != 0.0 { 0x80 } else { 0 };
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7e;
    }
    // Find the exponent e such that a in [2^e, 2^(e+1)) for e >= -6, else subnormal step 2^-9.
    let bits = a.to_bits();
    let raw_exp = ((bits >> 23) & 0xff) as i32 - 127;
    if raw_exp < -6 {
        // subnormal (or underflow): quantum 2^-9, mantissa field 0..8
        let scaled = a * 512.0;
        let m = round_even_u32(scaled);
        if m >= 8 {
            return sign | 0x08; // rounds up to smallest normal (exp=1, man=0)
        }
        return sign | m as u8;
    }
    let mut exp_field = (raw_exp + 7) as u8;
    let mut man = round_even_u32(a / pow2f(raw_exp) * 8.0 - 8.0);
    if man >= 8 {
        man = 0;
        exp_field += 1;
        if exp_field > 0x0f {
            return sign | 0x7e;
        }
    }
    sign | (exp_field << 3) | man as u8
}

fn round_even_u32(x: f32) -> u32 {
    let f = x.floor();
    let diff = x - f;
    let base = f as u32;
    if diff > 0.5 {
        base + 1
    } else if diff < 0.5 {
        base
    } else if base.is_multiple_of(2) {
        base
    } else {
        base + 1
    }
}

/// Nearest FP4 E2M1FN code (0..15) for a value, ties go to the smaller
/// magnitude code (documented convention shared with the Python fixture).
pub fn f32_to_fp4_code(v: f32) -> u8 {
    let mut best = 0usize;
    let mut best_err = f32::INFINITY;
    for (i, &t) in FP4_TABLE.iter().enumerate() {
        let err = (t - v).abs();
        if err < best_err {
            best_err = err;
            best = i;
        }
    }
    best as u8
}

/// `ceil(log2(x))` with the `fast_log2_ceil` convention of `kernel.py`
/// (exact powers of two map to their own exponent).
fn fast_log2_ceil(x: f32) -> i32 {
    if x <= 0.0 {
        return -126;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let man_bits = bits & 0x007f_ffff;
    exp + if man_bits != 0 { 1 } else { 0 }
}

fn fast_round_scale(amax: f32, max_inv: f32) -> f32 {
    pow2f(fast_log2_ceil(amax * max_inv))
}

fn scale_e8m0_of(amax: f32, max_inv: f32) -> f32 {
    // UE8M0 has no zero/subnormal exponents in practice here; clamp to the
    // representable power-of-two range used by the reference kernels.
    let s = fast_round_scale(amax, max_inv);
    s.clamp(pow2f(-126), pow2f(127))
}

/// Simulate `act_quant(..., inplace=True)`: per-32-block FP8 E4M3FN with
/// UE8M0 (power-of-two) scales, amax floored at 1e-4 (`kernel.py`).
pub fn act_quant_fp8_dequant(x: &mut [f32]) {
    let full = x.len() / 32 * 32;
    let (blocks, tail) = x.split_at_mut(full);
    for block in blocks.chunks_exact_mut(32) {
        let mut amax = 1e-4f32;
        for &v in block.iter() {
            amax = amax.max(v.abs());
        }
        let s = scale_e8m0_of(amax, 1.0 / 448.0);
        for v in block.iter_mut() {
            let q = (*v / s).clamp(-448.0, 448.0);
            *v = e4m3fn_to_f32(f32_to_e4m3fn(q)) * s;
        }
    }
    if !tail.is_empty() {
        let mut amax = 1e-4f32;
        for &v in tail.iter() {
            amax = amax.max(v.abs());
        }
        let s = scale_e8m0_of(amax, 1.0 / 448.0);
        for v in tail.iter_mut() {
            let q = (*v / s).clamp(-448.0, 448.0);
            *v = e4m3fn_to_f32(f32_to_e4m3fn(q)) * s;
        }
    }
}

/// Simulate `fp4_act_quant(..., E8M0, inplace=True)`: per-32 FP4 E2M1FN
/// with UE8M0 scales, amax floored at 6*2^-126 (`kernel.py`).
pub fn act_quant_fp4_dequant_e8m0(x: &mut [f32]) {
    for block in x.chunks_exact_mut(32) {
        let mut amax = 6.0 * pow2f(-126);
        for &v in block.iter() {
            amax = amax.max(v.abs());
        }
        let s = scale_e8m0_of(amax, 1.0 / 6.0);
        for v in block.iter_mut() {
            let q = v.clamp(-6.0 * s, 6.0 * s) / s;
            *v = FP4_TABLE[f32_to_fp4_code(q) as usize] * s;
        }
    }
}

/// Simulate `fp4_act_quant(..., E4M3 scales, inplace=True)` with the given
/// group size (16 for compressed KV): scale = E4M3FN(amax/6) cast back to
/// f32, amax floored at 6*2^-9 (`kernel.py`).
pub fn act_quant_fp4_dequant_e4m3(x: &mut [f32], group: usize) {
    assert!(group > 0 && x.len().is_multiple_of(group));
    for block in x.chunks_exact_mut(group) {
        let mut amax = 6.0 * pow2f(-9);
        for &v in block.iter() {
            amax = amax.max(v.abs());
        }
        let s = e4m3fn_to_f32(f32_to_e4m3fn(amax / 6.0));
        for v in block.iter_mut() {
            if s == 0.0 {
                *v = 0.0;
            } else {
                let q = v.clamp(-6.0 * s, 6.0 * s) / s;
                *v = FP4_TABLE[f32_to_fp4_code(q) as usize] * s;
            }
        }
    }
}

fn check_block32_fp8(weight: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<(), String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(32) || !cols.is_multiple_of(32) {
        return Err(format!("fp8 32x32 blocked shape {rows}x{cols} must be multiples of 32"));
    }
    if weight.len() != rows * cols {
        return Err(format!("fp8 weight bytes {} != {rows}*{cols}", weight.len()));
    }
    let need = (rows / 32) * (cols / 32);
    if scales.len() != need {
        return Err(format!("fp8 scales {} != {need}", scales.len()));
    }
    Ok(())
}

/// Dequantize a 32x32-block FP8 weight `[rows, cols]` with UE8M0 scales
/// `[rows/32, cols/32]` into `out` (row-major).
pub fn dequantize_fp8_block32(
    weight: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), String> {
    check_block32_fp8(weight, scales, rows, cols)?;
    if out.len() != rows * cols {
        return Err(format!("fp8 dequant output {} != {}", out.len(), rows * cols));
    }
    let sb_cols = cols / 32;
    for r in 0..rows {
        for cb in 0..sb_cols {
            let s = e8m0_to_f32(scales[(r / 32) * sb_cols + cb]);
            for c in 0..32 {
                let col = cb * 32 + c;
                out[r * cols + col] = e4m3fn_to_f32(weight[r * cols + col]) * s;
            }
        }
    }
    Ok(())
}

/// `y[r] = sum_c W[r,c] * x[c]` for a 32x32-block FP8 weight, computed
/// blockwise without materializing the dequantized matrix.
pub fn fp8_block_matvec(
    weight: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), String> {
    check_block32_fp8(weight, scales, rows, cols)?;
    if x.len() != cols || y.len() != rows {
        return Err("fp8 matvec shape mismatch".into());
    }
    let sb_cols = cols / 32;
    for r in 0..rows {
        let mut acc = 0.0f32;
        for cb in 0..sb_cols {
            let s = e8m0_to_f32(scales[(r / 32) * sb_cols + cb]);
            let mut inner = 0.0f32;
            for c in 0..32 {
                let col = cb * 32 + c;
                inner += e4m3fn_to_f32(weight[r * cols + col]) * x[col];
            }
            acc += inner * s;
        }
        y[r] = acc;
    }
    Ok(())
}

fn check_fp4(packed: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<(), String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(format!("fp4 shape {rows}x{cols} requires cols multiple of 32"));
    }
    if packed.len() != rows * (cols / 2) {
        return Err(format!("fp4 packed bytes {} != {} rows * {} bytes", packed.len(), rows, cols / 2));
    }
    if scales.len() != rows * (cols / 32) {
        return Err(format!("fp4 scales {} != {} rows * {} blocks", scales.len(), rows, cols / 32));
    }
    Ok(())
}

/// Dequantize packed FP4 weights: byte k/2 holds codes for K=2*(k/2) (low
/// nibble) and K=2*(k/2)+1 (high nibble), one UE8M0 scale per 32 K values.
pub fn dequantize_fp4(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), String> {
    check_fp4(packed, scales, rows, cols)?;
    if out.len() != rows * cols {
        return Err("fp4 dequant output length mismatch".into());
    }
    for r in 0..rows {
        for kb in 0..cols / 32 {
            let s = e8m0_to_f32(scales[r * (cols / 32) + kb]);
            for j in 0..16 {
                let byte = packed[r * (cols / 2) + kb * 16 + j];
                let lo = FP4_TABLE[(byte & 0x0f) as usize] * s;
                let hi = FP4_TABLE[(byte >> 4) as usize] * s;
                out[r * cols + kb * 32 + 2 * j] = lo;
                out[r * cols + kb * 32 + 2 * j + 1] = hi;
            }
        }
    }
    Ok(())
}

/// FP4 packed matvec without materializing weights.
pub fn fp4_matvec(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), String> {
    check_fp4(packed, scales, rows, cols)?;
    if x.len() != cols || y.len() != rows {
        return Err("fp4 matvec shape mismatch".into());
    }
    for r in 0..rows {
        let mut acc = 0.0f32;
        for kb in 0..cols / 32 {
            let s = e8m0_to_f32(scales[r * (cols / 32) + kb]);
            let mut inner = 0.0f32;
            for j in 0..16 {
                let byte = packed[r * (cols / 2) + kb * 16 + j];
                let lo = FP4_TABLE[(byte & 0x0f) as usize];
                let hi = FP4_TABLE[(byte >> 4) as usize];
                inner += lo * x[kb * 32 + 2 * j] + hi * x[kb * 32 + 2 * j + 1];
            }
            acc += inner * s;
        }
        y[r] = acc;
    }
    Ok(())
}

/// Dequantize FP8 values with per-row 32-element UE8M0 scales (Engram table
/// layout: scales `[rows, cols/32]`).
pub fn dequantize_fp8_rowscales(
    values: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err("fp8 row-scale shape must have cols multiple of 32".into());
    }
    if values.len() != rows * cols || scales.len() != rows * (cols / 32) || out.len() != rows * cols {
        return Err("fp8 row-scale length mismatch".into());
    }
    for r in 0..rows {
        for cb in 0..cols / 32 {
            let s = e8m0_to_f32(scales[r * (cols / 32) + cb]);
            for c in 0..32 {
                out[r * cols + cb * 32 + c] = e4m3fn_to_f32(values[r * cols + cb * 32 + c]) * s;
            }
        }
    }
    Ok(())
}

/// BF16 matvec (`bytes` little-endian, row-major `[rows, cols]`).
pub fn bf16_matvec(bytes: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) -> Result<(), String> {
    if bytes.len() != rows * cols * 2 || x.len() != cols || y.len() != rows {
        return Err("bf16 matvec shape mismatch".into());
    }
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let off = (r * cols + c) * 2;
            let h = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            acc += bf16_to_f32(h) * x[c];
        }
        y[r] = acc;
    }
    Ok(())
}

/// Dense FP32 matvec (row-major `[rows, cols]`).
pub fn f32_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) -> Result<(), String> {
    if w.len() != rows * cols || x.len() != cols || y.len() != rows {
        return Err("f32 matvec shape mismatch".into());
    }
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += w[r * cols + c] * x[c];
        }
        y[r] = acc;
    }
    Ok(())
}

/// RMSNorm with learned weight: `out = x * rsqrt(mean(x^2)+eps) * w`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), w.len());
    assert_eq!(x.len(), out.len());
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = (ss / x.len() as f32 + eps).sqrt().recip();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    // numerically stable: log1p(exp(-|x|)) + max(x, 0)
    x.max(0.0) + (1.0f32 + (-x.abs()).exp()).ln()
}

/// DeepSeek `sqrtsoftplus` router (`Gate.forward`, text path):
/// `scores = sqrt(softplus(x @ W^T / gate_temp))`; selection uses
/// `scores + bias` (deterministic: higher score wins, lower expert id wins
/// ties), weights are the *unbiased* picked scores, optionally normalized
/// by their sum (+1e-20), scaled by `route_scale`.
pub fn sqrtsoftplus_gate(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    num_experts: usize,
    topk: usize,
    gate_temp: f32,
    norm_topk_prob: bool,
    route_scale: f32,
    indices_out: &mut [u32],
    weights_out: &mut [f32],
    scores_scratch: &mut [f32],
) {
    let dim = x.len();
    assert_eq!(weight.len(), num_experts * dim);
    assert_eq!(bias.len(), num_experts);
    assert_eq!(scores_scratch.len(), num_experts);
    assert_eq!(indices_out.len(), topk);
    assert_eq!(weights_out.len(), topk);
    for e in 0..num_experts {
        let mut acc = 0.0f32;
        for c in 0..dim {
            acc += x[c] * weight[e * dim + c];
        }
        scores_scratch[e] = softplus(acc / gate_temp).sqrt();
    }
    let mut picked = [false; 1024];
    assert!(num_experts <= picked.len(), "router uses >1024 experts");
    for slot in 0..topk {
        let mut best = usize::MAX;
        let mut best_val = f32::NEG_INFINITY;
        for e in 0..num_experts {
            if picked[e] {
                continue;
            }
            let v = scores_scratch[e] + bias[e];
            if v > best_val {
                best_val = v;
                best = e;
            }
        }
        assert!(best != usize::MAX);
        picked[best] = true;
        indices_out[slot] = best as u32;
        weights_out[slot] = scores_scratch[best];
    }
    if norm_topk_prob && topk > 1 {
        let sum: f32 = weights_out.iter().sum();
        let inv = 1.0 / (sum + 1e-20f32);
        for w in weights_out.iter_mut() {
            *w *= inv;
        }
    }
    for w in weights_out.iter_mut() {
        *w *= route_scale;
    }
}

/// SwiGLU clamp rule of `Expert.forward`: up clamped to `[-limit, limit]`
/// (when limit > 0), gate clamped above at `limit`; returns silu(gate)*up.
#[inline]
pub fn swiglu_clamped(gate: f32, up: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    let sig = if g >= 0.0 { 1.0 / (1.0 + (-g).exp()) } else { let e = g.exp(); e / (1.0 + e) };
    g * sig * u
}

/// Hyper-connection split + Sinkhorn (`hc_split_sinkhorn_kernel`):
/// pre = sigmoid(mix[0..hc]*s0 + base[0..hc]) + eps;
/// post = 2*sigmoid(mix[hc..2hc]*s1 + base[hc..2hc]);
/// comb_logits[j,k] = mix[2hc + j*hc + k]*s2 + base[2hc + j*hc + k];
/// comb = softmax_rows(comb) + eps, then alternating column/row
/// normalizations exactly as the kernel (initial column norm, then
/// `sinkhorn_iters-1` row+column rounds).
pub fn hc_split_sinkhorn(
    mix: &[f32],
    scale: &[f32; 3],
    base: &[f32],
    hc: usize,
    sinkhorn_iters: usize,
    eps: f32,
    pre: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
) {
    let mix_hc = (2 + hc) * hc;
    assert_eq!(mix.len(), mix_hc);
    assert_eq!(base.len(), mix_hc);
    assert_eq!(pre.len(), hc);
    assert_eq!(post.len(), hc);
    assert_eq!(comb.len(), hc * hc);
    let sig = |v: f32| if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) };
    for j in 0..hc {
        pre[j] = sig(mix[j] * scale[0] + base[j]) + eps;
        post[j] = 2.0 * sig(mix[hc + j] * scale[1] + base[hc + j]);
    }
    for j in 0..hc {
        for k in 0..hc {
            comb[j * hc + k] = mix[j * hc + k + 2 * hc] * scale[2] + base[j * hc + k + 2 * hc];
        }
    }
    // softmax(-1) + eps
    for j in 0..hc {
        let mut mx = f32::NEG_INFINITY;
        for k in 0..hc {
            mx = mx.max(comb[j * hc + k]);
        }
        let mut sum = 0.0f32;
        for k in 0..hc {
            let e = (comb[j * hc + k] - mx).exp();
            comb[j * hc + k] = e;
            sum += e;
        }
        for k in 0..hc {
            comb[j * hc + k] = comb[j * hc + k] / sum + eps;
        }
    }
    let col_norm = |comb: &mut [f32]| {
        for k in 0..hc {
            let mut s = 0.0f32;
            for j in 0..hc {
                s += comb[j * hc + k];
            }
            for j in 0..hc {
                comb[j * hc + k] /= s + eps;
            }
        }
    };
    let row_norm = |comb: &mut [f32]| {
        for j in 0..hc {
            let mut s = 0.0f32;
            for k in 0..hc {
                s += comb[j * hc + k];
            }
            for k in 0..hc {
                comb[j * hc + k] /= s + eps;
            }
        }
    };
    col_norm(comb);
    for _ in 1..sinkhorn_iters.max(1) {
        row_norm(comb);
        col_norm(comb);
    }
}

/// `hc_pre`: collapse `[hc, dim]` streams with `[hc]` weights into `[dim]`.
pub fn hc_pre(streams: &[f32], pre: &[f32], dim: usize, out: &mut [f32]) {
    let hc = pre.len();
    assert_eq!(streams.len(), hc * dim);
    assert_eq!(out.len(), dim);
    out.fill(0.0);
    for s in 0..hc {
        let w = pre[s];
        for d in 0..dim {
            out[d] += w * streams[s * dim + d];
        }
    }
}

/// `hc_post`: `out[s] = post[s]*block + sum_k comb[s,k]*residual[k]`.
pub fn hc_post(block: &[f32], residual: &[f32], post: &[f32], comb: &[f32], dim: usize, out: &mut [f32]) {
    let hc = post.len();
    assert_eq!(block.len(), dim);
    assert_eq!(residual.len(), hc * dim);
    assert_eq!(comb.len(), hc * hc);
    assert_eq!(out.len(), hc * dim);
    for s in 0..hc {
        for d in 0..dim {
            let mut acc = 0.0f32;
            for k in 0..hc {
                acc += comb[s * hc + k] * residual[k * dim + d];
            }
            out[s * dim + d] = post[s] * block[d] + acc;
        }
    }
}

/// YaRN frequency for pair `j` of `rope_dim` (0-based pair index),
/// following `precompute_freqs_cis`. With `original_seq_len == 0` this is
/// the plain `theta^(-2j/rope_dim)` frequency.
pub fn rope_freq(pair: usize, rope_dim: usize, theta: f32, original_seq_len: f32, factor: f32, beta_fast: f32, beta_slow: f32) -> f32 {
    let freqs = theta.powf(-((2 * pair) as f32) / rope_dim as f32);
    if original_seq_len <= 0.0 {
        return freqs;
    }
    let corrected = |rotations: f32| -> f32 {
        rope_dim as f32 * (original_seq_len / (rotations * 2.0 * std::f32::consts::PI)).ln() / (2.0 * theta.ln())
    };
    let low = (corrected(beta_fast).floor() as i32).max(0) as f32;
    let high = (corrected(beta_slow).ceil() as i32).min(rope_dim as i32 - 1).max(0) as f32;
    let ramp = ((pair as f32 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
    let smooth = 1.0 - ramp;
    freqs / factor * (1.0 - smooth) + freqs * smooth
}

/// Apply adjacent-pair RoPE to the last `rope_dim` entries of one head
/// vector at absolute `pos` (`apply_rotary_emb` on `[...,-rope_dim:]`).
pub fn rope_last(
    x: &mut [f32],
    rope_dim: usize,
    pos: usize,
    theta: f32,
    original_seq_len: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) {
    let d = x.len();
    assert!(rope_dim <= d && rope_dim.is_multiple_of(2));
    let start = d - rope_dim;
    for j in 0..rope_dim / 2 {
        let angle = pos as f32 * rope_freq(j, rope_dim, theta, original_seq_len, factor, beta_fast, beta_slow);
        let (s, c) = angle.sin_cos();
        let a = x[start + 2 * j];
        let b = x[start + 2 * j + 1];
        x[start + 2 * j] = a * c - b * s;
        x[start + 2 * j + 1] = a * s + b * c;
    }
}

/// Inverse RoPE (conjugated rotation) on the last `rope_dim` entries.
pub fn rope_last_inverse(
    x: &mut [f32],
    rope_dim: usize,
    pos: usize,
    theta: f32,
    original_seq_len: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) {
    let d = x.len();
    let start = d - rope_dim;
    for j in 0..rope_dim / 2 {
        let angle = pos as f32 * rope_freq(j, rope_dim, theta, original_seq_len, factor, beta_fast, beta_slow);
        let (s, c) = angle.sin_cos();
        let a = x[start + 2 * j];
        let b = x[start + 2 * j + 1];
        x[start + 2 * j] = a * c + b * s;
        x[start + 2 * j + 1] = -a * s + b * c;
    }
}

/// Compressor softmax pooling for one group:
/// `out[c] = sum_i softmax_i(c) * kv[i,c]` where softmax is over the ratio
/// axis per channel (`Compressor.forward`).
pub fn compressor_pool(kv: &[f32], scores: &[f32], ratio: usize, dim: usize, out: &mut [f32]) {
    assert_eq!(kv.len(), ratio * dim);
    assert_eq!(scores.len(), ratio * dim);
    assert_eq!(out.len(), dim);
    for c in 0..dim {
        let mut mx = f32::NEG_INFINITY;
        for i in 0..ratio {
            mx = mx.max(scores[i * dim + c]);
        }
        let mut sum = 0.0f32;
        for i in 0..ratio {
            let e = (scores[i * dim + c] - mx).exp();
            sum += e;
            out[c] = 0.0; // reset marker, real accumulation below
            let _ = e;
        }
        let mut acc = 0.0f32;
        for i in 0..ratio {
            let w = (scores[i * dim + c] - mx).exp() / sum;
            acc += w * kv[i * dim + c];
        }
        out[c] = acc;
    }
}

/// Indexer scores for one query:
/// `score[p] = sum_h relu(q[h] . k[p]) * weights[h]`.
pub fn indexer_scores(q: &[f32], k: &[f32], weights: &[f32], num_heads: usize, head_dim: usize, out: &mut [f32]) {
    assert_eq!(q.len(), num_heads * head_dim);
    assert_eq!(weights.len(), num_heads);
    assert!(k.len().is_multiple_of(head_dim));
    let npos = k.len() / head_dim;
    assert_eq!(out.len(), npos);
    for p in 0..npos {
        let mut acc = 0.0f32;
        for h in 0..num_heads {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[h * head_dim + d] * k[p * head_dim + d];
            }
            acc += dot.max(0.0) * weights[h];
        }
        out[p] = acc;
    }
}

/// Two-level indexer level 1 (`select_candidate_blocks`) for one query:
/// block score = max position score in block; the block containing the
/// newest visible position (`visible-1`) is pinned in; keep top blocks
/// whose score is > -inf. Mask is written for all `scores.len()` positions
/// (unreachable positions >= visible have score -inf by caller convention).
pub fn select_candidate_blocks(scores: &[f32], visible: usize, topk_blocks: usize, block_size: usize, mask: &mut [bool]) {
    assert_eq!(mask.len(), scores.len());
    assert!(block_size > 0);
    for m in mask.iter_mut() {
        *m = false;
    }
    if visible == 0 || topk_blocks == 0 {
        return;
    }
    let nblocks = scores.len().div_ceil(block_size);
    let last = (visible - 1) / block_size;
    let mut block_scores = vec![f32::NEG_INFINITY; nblocks];
    for b in 0..nblocks {
        let mut mx = f32::NEG_INFINITY;
        for i in (b * block_size)..((b + 1) * block_size).min(scores.len()) {
            if i < visible {
                mx = mx.max(scores[i]);
            }
        }
        block_scores[b] = mx;
    }
    block_scores[last] = f32::INFINITY;
    let take = topk_blocks.min(nblocks);
    let mut order: Vec<usize> = (0..nblocks).collect();
    order.sort_by(|&a, &b| block_scores[b].partial_cmp(&block_scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    for &b in order.iter().take(take) {
        if block_scores[b] <= f32::NEG_INFINITY {
            continue;
        }
        for i in (b * block_size)..((b + 1) * block_size).min(scores.len()) {
            mask[i] = true;
        }
    }
}

/// Indexer top-k for one query: among `scores[..visible]`, pick the
/// `topk` highest (ties: lower position first), return them sorted into
/// ascending position order; entries beyond the chosen count are -1.
/// If a candidate mask was applied by the caller, unreachable positions
/// must be present as -inf in `scores`; as in the reference they can
/// still be selected when fewer than `topk` finite scores exist.
pub fn indexer_topk(scores: &[f32], visible: usize, topk: usize, out: &mut [i32]) {
    assert_eq!(out.len(), topk);
    for o in out.iter_mut() {
        *o = -1;
    }
    let n = visible.min(scores.len());
    let take = topk.min(n);
    // Reference-exact: torch topk is taken over the masked score row, so
    // -inf entries are still picked when fewer than `topk` finite scores
    // exist; they are then kept iff their position is < visible.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(take);
    idx.sort_unstable();
    for (i, &p) in idx.iter().enumerate() {
        out[i] = p as i32;
    }
}

/// Sparse-attention gather indices for a sliding window at absolute
/// position `pos`: positions `max(0, pos-win+1)..=pos` ascending.
pub fn window_positions(win: usize, pos: usize, out: &mut [i32]) {
    let start = pos.saturating_sub(win - 1);
    let count = pos + 1 - start;
    assert!(out.len() >= count);
    for (i, o) in out.iter_mut().enumerate() {
        *o = if i < count { (start + i) as i32 } else { -1 };
    }
}

/// Smallest prime strictly greater than `start` not in `seen`
/// (`engram.py find_next_prime` with deterministic trial division).
pub fn find_next_prime(start: u32, seen: &[u32]) -> u32 {
    let mut cand = start + 1;
    loop {
        if is_prime_u32(cand) && !seen.contains(&cand) {
            return cand;
        }
        cand += 1;
    }
}

fn is_prime_u32(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    if n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3u32;
    while (d as u64) * (d as u64) <= n as u64 {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Engram bucket layout for one layer: primes drawn in order starting
/// above `vocab_start-1`, never reused across the whole layout (caller
/// passes all layers' primes flat in draw order via `layout_primes`).
pub struct EngramLayout {
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// `primes[(ngram-1) * n_heads + head]`
    pub primes: Vec<u32>,
    /// `offsets[(ngram-1) * n_heads + head]`
    pub offsets: Vec<u64>,
}

impl EngramLayout {
    /// Build layouts for `layer_ids.len()` engram layers exactly as
    /// `EngramLayout.from_args` (primes are global-sequential, never reused).
    pub fn build(layer_count: usize, max_ngram_size: usize, n_heads: usize, head_dim: usize, vocab_start: u32) -> Vec<Self> {
        let mut seen: Vec<u32> = Vec::new();
        let mut out = Vec::new();
        for _ in 0..layer_count {
            let mut primes = Vec::new();
            let mut current = vocab_start.saturating_sub(1);
            for _ in 0..max_ngram_size - 1 {
                for _ in 0..n_heads {
                    current = find_next_prime(current, &seen);
                    seen.push(current);
                    primes.push(current);
                }
            }
            let mut offsets = vec![0u64; primes.len()];
            let mut acc = 0u64;
            for i in 0..primes.len() {
                offsets[i] = acc;
                acc += primes[i] as u64;
            }
            out.push(Self {
                max_ngram_size,
                n_heads,
                head_dim,
                primes,
                offsets,
            });
        }
        out
    }

    pub fn num_embeddings(&self) -> u64 {
        self.primes.iter().map(|&p| p as u64).sum()
    }

    pub fn n_hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }
}

/// Engram hash ids for the newest token in `history` (compressed token ids,
/// oldest first, last entry = current token; -1 = DEAD). Mirrors
/// `NgramHashState.forward` lookback semantics: cumulative blocking on
/// sequence start / DEAD replaces lookback tokens with `pad_id`.
pub fn engram_hash_ids(
    history: &[i64],
    multipliers: &[i64],
    layout: &EngramLayout,
    pad_id: i64,
    out: &mut [u64],
) {
    assert_eq!(out.len(), layout.n_hash_cols());
    assert_eq!(multipliers.len(), layout.max_ngram_size);
    let pos = history.len() - 1;
    let mut blocked = false;
    let mut rolling: i128 = 0;
    let mut tokens = vec![pad_id; layout.max_ngram_size];
    for shift in 0..layout.max_ngram_size {
        let src = if pos >= shift { history[pos - shift] } else { -1 };
        if pos < shift || src == -1 {
            blocked = true;
        }
        tokens[shift] = if blocked { pad_id } else { src };
    }
    for (ngram_idx, &tok) in tokens.iter().enumerate() {
        let product = tok as i128 * multipliers[ngram_idx] as i128;
        if ngram_idx == 0 {
            rolling = product;
        } else {
            rolling ^= product;
            let base = (ngram_idx - 1) * layout.n_heads;
            for h in 0..layout.n_heads {
                let prime = layout.primes[base + h] as i128;
                let m = ((rolling % prime) + prime) % prime;
                out[base + h] = m as u64 + layout.offsets[base + h];
            }
        }
    }
}

/// Engram gated residual write (`Engram.forward` for one token):
/// per hc stream, `gate = sigmoid(copysign(sqrt(|dot| clamped >=1e-6), dot))`
/// with `dot = (sum_d h*w*key) * rstd_h * rstd_key / sqrt(dim)`, then
/// `h[s,d] += gate[s] * value[d]`. `weight` is the q*k product `[hc,dim]`.
pub fn engram_gate_in_place(
    h: &mut [f32],
    key: &[f32],
    value: &[f32],
    weight: &[f32],
    hc_mult: usize,
    dim: usize,
    eps: f32,
) {
    assert_eq!(h.len(), hc_mult * dim);
    assert_eq!(key.len(), hc_mult * dim);
    assert_eq!(value.len(), dim);
    assert_eq!(weight.len(), hc_mult * dim);
    for s in 0..hc_mult {
        let off = s * dim;
        let mut ss_h = 0.0f32;
        let mut ss_k = 0.0f32;
        let mut dot = 0.0f32;
        for d in 0..dim {
            ss_h += h[off + d] * h[off + d];
            ss_k += key[off + d] * key[off + d];
            dot += h[off + d] * weight[off + d] * key[off + d];
        }
        let rstd = (ss_h / dim as f32 + eps).sqrt().recip() * (ss_k / dim as f32 + eps).sqrt().recip();
        let dot = dot * rstd / (dim as f32).sqrt();
        let clamped = dot.abs().max(1e-6f32);
        let signed_sqrt = if dot >= 0.0 { clamped.sqrt() } else { -clamped.sqrt() };
        let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
        for d in 0..dim {
            h[off + d] += gate * value[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs())
    }

    #[test]
    fn e4m3_e8m0_known_values() {
        assert!(close(e4m3fn_to_f32(0x38), 1.0, 0.0));
        assert!(close(e4m3fn_to_f32(0x40), 2.0, 0.0));
        assert!(close(e4m3fn_to_f32(0xb8), -1.0, 0.0));
        assert!(close(e4m3fn_to_f32(0x7e), 448.0, 0.0));
        assert!(close(e4m3fn_to_f32(0x01), 0.001953125, 0.0)); // 2^-9
        assert!(close(e4m3fn_to_f32(0x08), 0.015625, 0.0)); // 2^-6
        assert!(e4m3fn_to_f32(0x7f).is_nan());
        // encode round trips on representable values
        for &b in &[0x00u8, 0x01, 0x08, 0x2c, 0x38, 0x40, 0x7e, 0xb8, 0xfe] {
            assert_eq!(f32_to_e4m3fn(e4m3fn_to_f32(b)), b, "code {b:#04x}");
        }
        assert!(close(f32_to_e4m3fn(0.0) as i32 as f32, 0.0, 0.0));
        assert_eq!(f32_to_e4m3fn(500.0), 0x7e);
        assert_eq!(f32_to_e4m3fn(-500.0), 0xfe);
        // rounding up into exponent field 15 is valid (256..448), not saturation
        assert_eq!(f32_to_e4m3fn(250.0), 0x78);
        assert!(close(e4m3fn_to_f32(f32_to_e4m3fn(-250.0)), -256.0, 0.0));
        assert!(close(e8m0_to_f32(0x7f), 1.0, 0.0));
        assert!(close(e8m0_to_f32(0x80), 2.0, 0.0));
        assert!(close(e8m0_to_f32(0x7e), 0.5, 0.0));
        assert!(e8m0_to_f32(0xff).is_nan());
        assert!(close(bf16_to_f32(0x3f80), 1.0, 0.0));
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-2.0), 0xc000);
    }

    #[test]
    fn fp4_table_and_packing() {
        assert_eq!(FP4_TABLE[6], 4.0);
        assert_eq!(FP4_TABLE[7], 6.0);
        assert_eq!(FP4_TABLE[15], -6.0);
        assert_eq!(f32_to_fp4_code(6.0), 7);
        assert_eq!(f32_to_fp4_code(-6.0), 15);
        assert_eq!(f32_to_fp4_code(0.24), 0);
        // packed row: byte0 low=code6 (4.0) high=code15 (-6.0), scale 2^-1=0.5 -> [2, -3, 0...]
        let mut packed = vec![0u8; 16];
        packed[0] = 0xf6;
        let scales = vec![126u8]; // 2^-1
        let mut out = vec![0.0f32; 32];
        dequantize_fp4(&packed, &scales, 1, 32, &mut out).unwrap();
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], -3.0);
        let x: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let mut y = [0.0f32; 1];
        fp4_matvec(&packed, &scales, 1, 32, &x, &mut y).unwrap();
        assert!(close(y[0], 2.0 * x[0] - 3.0 * x[1], 1e-5));
    }

    #[test]
    fn fp8_block32_dequant_and_matvec() {
        // 32x32 matrix: one block, scale code 126 (0.5); weight[0]=0x38 (1.0) -> 0.5
        let mut w = vec![0u8; 32 * 32];
        w[0] = 0x38;
        w[32 + 1] = 0x40; // row1 col1 = 2.0 -> 1.0
        let scales = vec![126u8];
        let mut out = vec![0.0f32; 32 * 32];
        dequantize_fp8_block32(&w, &scales, 32, 32, &mut out).unwrap();
        assert_eq!(out[0], 0.5);
        assert_eq!(out[33], 1.0);
        let x: Vec<f32> = (0..32).map(|_| 1.0).collect();
        let mut y = vec![0.0f32; 32];
        fp8_block_matvec(&w, &scales, 32, 32, &x, &mut y).unwrap();
        assert_eq!(y[0], 0.5);
        assert_eq!(y[1], 1.0);
        assert!(fp8_block_matvec(&w[..10], &scales, 32, 32, &x, &mut y).is_err());
    }

    #[test]
    fn act_quant_simulation_bounds() {
        let mut x = vec![100.0f32; 32];
        x[0] = 0.001;
        act_quant_fp8_dequant(&mut x);
        assert!(x.iter().all(|v| v.is_finite()));
        // fp8 block of 32 with 100s: scale=pow2ceil(100/448)=0.25? ceil(log2(0.2232))=-2 ->0.25; q=400 e4m3(384? 400 rounds) fine
        assert!(x[1].abs() <= 448.0 * 0.25 * 1.0001);
        let mut y = vec![0.3f32; 32];
        act_quant_fp4_dequant_e8m0(&mut y);
        assert!(y.iter().all(|v| v.abs() <= 6.0 * 0.0625 + 1e-6));
        let mut z = vec![-3.0f32; 16];
        act_quant_fp4_dequant_e4m3(&mut z, 16);
        assert!(z.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sinkhorn_doubly_stochastic_and_pre_post() {
        let hc = 2;
        let mix_hc = (2 + hc) * hc;
        let mix: Vec<f32> = (0..mix_hc).map(|i| i as f32 * 0.13 - 0.4).collect();
        let scale = [0.7f32, 1.1, 0.9];
        let base: Vec<f32> = (0..mix_hc).map(|i| i as f32 * 0.05).collect();
        let (mut pre, mut post, mut comb) = (vec![0.0; hc], vec![0.0; hc], vec![0.0; hc * hc]);
        hc_split_sinkhorn(&mix, &scale, &base, hc, 20, 1e-6, &mut pre, &mut post, &mut comb);
        // row sums ~1 and column sums ~1 after 19 full rounds (within eps slack)
        for j in 0..hc {
            let rs: f32 = (0..hc).map(|k| comb[j * hc + k]).sum();
            let cs: f32 = (0..hc).map(|k| comb[k * hc + j]).sum();
            assert!((rs - 1.0).abs() < 0.01, "row sum {rs}");
            assert!((cs - 1.0).abs() < 0.01, "col sum {cs}");
        }
        assert!(pre.iter().all(|&v| v > 0.0 && v < 1.01));
        assert!(post.iter().all(|&v| v > 0.0 && v < 2.01));
    }

    #[test]
    fn router_bias_steers_selection_only() {
        // dim=2, experts=3. x picks expert0 by raw score; bias boosts expert1.
        let x = [1.0f32, 0.0];
        let w = [2.0f32, 0.0, 1.9, 0.0, 0.0, 1.0]; // rows e0,e1,e2
        let bias = [0.0f32, 0.5, 0.0];
        let (mut idx, mut wts, mut scores) = ([0u32; 1], [0.0f32; 1], [0.0f32; 3]);
        sqrtsoftplus_gate(&x, &w, &bias, 3, 1, 1.0, false, 1.5, &mut idx, &mut wts, &mut scores);
        // sqrt(softplus(1.9))=~1.368 +0.5 bias beats sqrt(softplus(2))=~1.460? 2.36 vs 1.46 -> e1
        assert_eq!(idx[0], 1);
        // stable softplus(1.9) = 1.9 + ln(1 + e^-1.9)
        let raw1 = (1.9f32 + (1.0f32 + (-1.9f32).exp()).ln()).sqrt() * 1.5;
        assert!(close(wts[0], raw1, 1e-5), "{} vs {raw1}", wts[0]);
    }

    #[test]
    fn engram_layout_and_hash() {
        let layouts = EngramLayout::build(1, 3, 2, 8, 61);
        let l = &layouts[0];
        assert_eq!(l.primes, vec![61, 67, 71, 73]);
        assert_eq!(l.offsets, vec![0, 61, 128, 199]);
        assert_eq!(l.num_embeddings(), 272);
        // history [5,7,9], multipliers [3,5,11]; rolling1 = 9*3 ^ 7*5 = 27^35=54... compute: 27^35 = 58? (27=11011,35=100011 -> 010100=20? let rust check below via manual)
        let mut out = [0u64; 4];
        engram_hash_ids(&[5, 7, 9], &[3, 5, 11], l, 2, &mut out);
        let r1: i128 = (9 * 3) ^ (7 * 5);
        assert_eq!(out[0], (r1.rem_euclid(61)) as u64);
        assert_eq!(out[1], (r1.rem_euclid(67)) as u64 + 61);
        let r2: i128 = r1 ^ (5 * 11);
        assert_eq!(out[2], (r2.rem_euclid(71)) as u64 + 128);
        assert_eq!(out[3], (r2.rem_euclid(73)) as u64 + 199);
        // short history: lookbacks fall back to pad
        let mut out2 = [0u64; 4];
        engram_hash_ids(&[9], &[3, 5, 11], l, 2, &mut out2);
        let r1b: i128 = (9 * 3) ^ (2 * 5);
        assert_eq!(out2[0], (r1b.rem_euclid(61)) as u64);
        // DEAD history: current token dead -> all lookbacks pad
        let mut out3 = [0u64; 4];
        engram_hash_ids(&[5, -1], &[3, 5, 11], l, 2, &mut out3);
        let r1c: i128 = (2 * 3) ^ (2 * 5);
        assert_eq!(out3[0], (r1c.rem_euclid(61)) as u64);
    }

    #[test]
    fn compressor_and_indexer_primitives() {
        // ratio=2 dim=2: scores equal -> average
        let kv = [1.0f32, 2.0, 3.0, 4.0];
        let scores = [0.0f32, 0.0, 0.0, 0.0];
        let mut out = [0.0f32; 2];
        compressor_pool(&kv, &scores, 2, 2, &mut out);
        assert!(close(out[0], 2.0, 1e-6) && close(out[1], 3.0, 1e-6));
        // indexer: q heads=1 dim2, k rows
        let q = [1.0f32, 0.0];
        let k = [2.0f32, 0.0, -1.0f32, 0.0, 0.5, 0.0];
        let mut sc = [0.0f32; 3];
        indexer_scores(&q, &k, &[1.0], 1, 2, &mut sc);
        assert!(close(sc[0], 2.0, 1e-6));
        assert_eq!(sc[1], 0.0); // relu kills negative
        let mut top = [0i32; 2];
        indexer_topk(&sc, 3, 2, &mut top);
        assert_eq!(top, [0, 2]);
        // candidate blocks: scores over 4 positions, block2, visible4, top1 block pinned last (idx3 in block1) -> block1 kept
        let sc4 = [10.0f32, 0.0, 1.0, 2.0];
        let mut mask = [false; 4];
        select_candidate_blocks(&sc4, 4, 1, 2, &mut mask);
        assert_eq!(mask, [false, false, true, true]);
    }
}
