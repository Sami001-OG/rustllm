// CPU-scalar-parity quantized GEMV/GEMM kernels consuming the Q8_0/Q8_K
// activation blocks produced by quantize.wgsl.
// binding 0: raw GGUF quantized weights (u32 words, little-endian)
// binding 1: quantized activation blocks (raw bytes in u32 words)
// binding 2: output [batch, nrows] f32
// binding 7: params = [batch, nrows, ncols]

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> q8: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

fn wbyte(off: u32) -> u32 {
    return (weights[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn qbyte(off: u32) -> u32 {
    return (q8[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn w_i8(off: u32) -> i32 {
    let b = i32(wbyte(off));
    return select(b, b - 256, b >= 128);
}

fn q_i8(off: u32) -> i32 {
    let b = i32(qbyte(off));
    return select(b, b - 256, b >= 128);
}

fn q_u16(off: u32) -> u32 {
    return qbyte(off) | (qbyte(off + 1u) << 8u);
}

fn q_i16(off: u32) -> i32 {
    let h = q_u16(off);
    let i = i32(h);
    return select(i, i - 65536, h >= 32768u);
}

fn q_f32(off: u32) -> f32 {
    return bitcast<f32>(qbyte(off) | (qbyte(off + 1u) << 8u) | (qbyte(off + 2u) << 16u) | (qbyte(off + 3u) << 24u));
}

fn f16_bits_to_f32(h: u32) -> f32 {
    let e = (h >> 10u) & 31u;
    let sign = (h & 0x8000u) << 16u;
    if (e == 0u) {
        if ((h & 0x3ffu) == 0u) { return bitcast<f32>(sign); }
        var m = h & 0x3ffu;
        var ex = 113u;
        loop {
            if ((m & 0x400u) != 0u) { break; }
            m = m << 1u;
            ex = ex - 1u;
        }
        m = m & 0x3ffu;
        return bitcast<f32>(sign | (ex << 23u) | (m << 13u));
    }
    if (e == 31u) { return bitcast<f32>(sign | 0x7f800000u | ((h & 0x3ffu) << 13u)); }
    return bitcast<f32>(sign | ((e + 112u) << 23u) | ((h & 0x3ffu) << 13u));
}

fn w_f16(off: u32) -> f32 {
    return f16_bits_to_f32(wbyte(off) | (wbyte(off + 1u) << 8u));
}

fn q_f16(off: u32) -> f32 {
    return f16_bits_to_f32(q_u16(off));
}

fn get_scale_min_k4(j: u32, base: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(wbyte(base + j) & 63u, wbyte(base + j + 4u) & 63u);
    }
    let a = (wbyte(base + j + 4u) & 0x0fu) | ((wbyte(base + j - 4u) >> 6u) << 4u);
    let b = (wbyte(base + j + 4u) >> 4u) | ((wbyte(base + j) >> 6u) << 4u);
    return vec2<u32>(a, b);
}

fn pow3(n: u32) -> u32 {
    if (n == 0u) { return 1u; }
    if (n == 1u) { return 3u; }
    if (n == 2u) { return 9u; }
    if (n == 3u) { return 27u; }
    return 81u;
}

@compute @workgroup_size(64)
fn matmul_q4_k_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 144u;
    let qrow = t * blocks * 292u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 144u;
        let yb = qrow + bi * 292u;
        let wd = w_f16(b);
        let wdm = w_f16(b + 2u);
        let yd = q_f32(yb);
        let d = wd * yd;
        let dmin = wdm * yd;
        var minsum = 0;
        for (var s = 0u; s < 8u; s = s + 1u) {
            let sm = get_scale_min_k4(s, b + 4u);
            let bsum = q_i16(yb + 260u + s * 4u) + q_i16(yb + 260u + s * 4u + 2u);
            minsum = minsum + bsum * i32(sm.y);
        }
        var sum = 0;
        for (var chunk = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm0 = get_scale_min_k4(2u * chunk, b + 4u);
            let sm1 = get_scale_min_k4(2u * chunk + 1u, b + 4u);
            var dot0 = 0;
            var dot1 = 0;
            for (var l = 0u; l < 32u; l = l + 1u) {
                let qb = wbyte(b + 16u + chunk * 32u + l);
                dot0 = dot0 + i32(qb & 15u) * q_i8(yb + 4u + chunk * 64u + l);
                dot1 = dot1 + i32(qb >> 4u) * q_i8(yb + 4u + chunk * 64u + 32u + l);
            }
            sum = sum + dot0 * i32(sm0.x) + dot1 * i32(sm1.x);
        }
        sumf = sumf + d * f32(sum) - dmin * f32(minsum);
    }
    out[idx] = sumf;
}

@compute @workgroup_size(64)
fn matmul_q6_k_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 210u;
    let qrow = t * blocks * 292u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 210u;
        let yb = qrow + bi * 292u;
        let wd = w_f16(b + 208u);
        let yd = q_f32(yb);
        var sum = 0;
        for (var half = 0u; half < 2u; half = half + 1u) {
            for (var l = 0u; l < 32u; l = l + 1u) {
                let ql0 = wbyte(b + half * 64u + l);
                let ql1 = wbyte(b + half * 64u + 32u + l);
                let qh = wbyte(b + 128u + half * 32u + l);
                let q1 = i32((ql0 & 0x0fu) | ((qh & 3u) << 4u)) - 32;
                let q2 = i32((ql1 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
                let q3 = i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
                let q4 = i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
                let sb = b + 192u + half * 8u;
                let is = l / 16u;
                let sc1 = w_i8(sb + is);
                let sc2 = w_i8(sb + 2u + is);
                let sc3 = w_i8(sb + 4u + is);
                let sc4 = w_i8(sb + 6u + is);
                let pbase = 4u + yb + half * 128u + l;
                sum = sum + q1 * sc1 * q_i8(pbase)
                    + q2 * sc2 * q_i8(pbase + 32u)
                    + q3 * sc3 * q_i8(pbase + 64u)
                    + q4 * sc4 * q_i8(pbase + 96u);
            }
        }
        sumf = sumf + (wd * yd) * f32(sum);
    }
    out[idx] = sumf;
}

@compute @workgroup_size(64)
fn matmul_q5_0_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 32u;
    let row_base = row * blocks * 22u;
    let qrow = t * blocks * 34u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 22u;
        let yb = qrow + bi * 34u;
        let wd = w_f16(b);
        let yd = q_f16(yb);
        let qh = wbyte(b + 2u) | (wbyte(b + 3u) << 8u) | (wbyte(b + 4u) << 16u) | (wbyte(b + 5u) << 24u);
        var sumi = 0;
        for (var j = 0u; j < 16u; j = j + 1u) {
            let xh0 = ((qh >> j) << 4u) & 0x10u;
            let xh1 = (qh >> (j + 12u)) & 0x10u;
            let qs = wbyte(b + 6u + j);
            let v0 = i32((qs & 0x0fu) | xh0) - 16;
            let v1 = i32((qs >> 4u) | xh1) - 16;
            sumi = sumi + v0 * q_i8(yb + 2u + j) + v1 * q_i8(yb + 2u + j + 16u);
        }
        sumf = sumf + (f32(sumi) * wd) * yd;
    }
    out[idx] = sumf;
}

@compute @workgroup_size(64)
fn matmul_q8_0_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 32u;
    let row_base = row * blocks * 34u;
    let qrow = t * blocks * 34u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 34u;
        let yb = qrow + bi * 34u;
        let wd = w_f16(b);
        let yd = q_f16(yb);
        var sumi = 0;
        for (var j = 0u; j < 32u; j = j + 1u) {
            sumi = sumi + w_i8(b + 2u + j) * q_i8(yb + 2u + j);
        }
        sumf = sumf + (f32(sumi) * wd) * yd;
    }
    out[idx] = sumf;
}

@compute @workgroup_size(64)
fn matmul_tq1_0_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let nb0 = ncols / 32u;
    let row_base = row * blocks * 54u;
    let qrow = t * nb0 * 34u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 54u;
        let wd = w_f16(b + 52u);
        let base_blk = bi * 8u;
        for (var n = 0u; n < 5u; n = n + 1u) {
            let mul = pow3(n);
            let yb = qrow + (base_blk + n) * 34u;
            let yd = q_f16(yb);
            var isum = 0;
            for (var m = 0u; m < 32u; m = m + 1u) {
                let q = (wbyte(b + m) * mul) & 0xffu;
                let xi = ((q * 3u) >> 8u) & 0xffu;
                isum = isum + (i32(xi) - 1) * q_i8(yb + 2u + m);
            }
            sumf = sumf + (wd * yd) * f32(isum);
        }
        for (var n = 0u; n < 5u; n = n + 1u) {
            let mul = pow3(n);
            let yb = qrow + (base_blk + 5u + n / 2u) * 34u;
            let yd = q_f16(yb);
            let off = 2u + (n % 2u) * 16u;
            var isum = 0;
            for (var m = 0u; m < 16u; m = m + 1u) {
                let q = (wbyte(b + 32u + m) * mul) & 0xffu;
                let xi = ((q * 3u) >> 8u) & 0xffu;
                isum = isum + (i32(xi) - 1) * q_i8(yb + off + m);
            }
            sumf = sumf + (wd * yd) * f32(isum);
        }
        {
            let yb = qrow + (base_blk + 7u) * 34u;
            let yd = q_f16(yb);
            var isum = 0;
            for (var n = 0u; n < 4u; n = n + 1u) {
                let mul = pow3(n);
                for (var j = 0u; j < 4u; j = j + 1u) {
                    let q = (wbyte(b + 48u + j) * mul) & 0xffu;
                    let xi = ((q * 3u) >> 8u) & 0xffu;
                    isum = isum + (i32(xi) - 1) * q_i8(yb + 2u + 16u + n * 4u + j);
                }
            }
            sumf = sumf + (wd * yd) * f32(isum);
        }
    }
    out[idx] = sumf;
}

@compute @workgroup_size(64)
fn matmul_tq2_0_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let nb0 = ncols / 32u;
    let row_base = row * blocks * 66u;
    let qrow = t * nb0 * 34u;
    var sumf = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 66u;
        let wd = w_f16(b + 64u);
        let base_blk = bi * 8u;
        for (var group = 0u; group < 2u; group = group + 1u) {
            for (var l = 0u; l < 4u; l = l + 1u) {
                let yb = qrow + (base_blk + group * 4u + l) * 34u;
                let yd = q_f16(yb);
                var isum = 0;
                for (var m = 0u; m < 32u; m = m + 1u) {
                    let qs = wbyte(b + group * 32u + m);
                    let code = (qs >> (2u * l)) & 3u;
                    isum = isum + (i32(code) - 1) * q_i8(yb + 2u + m);
                }
                sumf = sumf + (wd * yd) * f32(isum);
            }
        }
    }
    out[idx] = sumf;
}
