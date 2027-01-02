// Quantized dequant-GEMV / batched GEMM compute kernels (WGSL -> SPIR-V via naga).
// binding 0: raw GGUF quantized weight bytes (u32 words, little-endian)
// binding 1: activation matrix xs [batch, ncols] f32
// binding 2: output matrix out [batch, nrows] f32
// binding 7: params = [batch, nrows, ncols]

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

fn byte_at(off: u32) -> u32 {
    return (weights[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn u16_at(off: u32) -> u32 {
    return byte_at(off) | (byte_at(off + 1u) << 8u);
}

fn f16_at(off: u32) -> f32 {
    let h = u16_at(off);
    let e = (h >> 10u) & 31u;
    let sign = (h & 0x8000u) << 16u;
    if (e == 0u) {
        if ((h & 0x3ffu) == 0u) {
            return bitcast<f32>(sign);
        }
        var m = h & 0x3ffu;
        var ex = 113u;
        loop {
            if ((m & 0x400u) != 0u) {
                break;
            }
            m = m << 1u;
            ex = ex - 1u;
        }
        m = m & 0x3ffu;
        return bitcast<f32>(sign | (ex << 23u) | (m << 13u));
    }
    if (e == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | ((h & 0x3ffu) << 13u));
    }
    return bitcast<f32>(sign | ((e + 112u) << 23u) | ((h & 0x3ffu) << 13u));
}

fn i8_at(off: u32) -> i32 {
    let b = i32(byte_at(off));
    if (b >= 128) {
        return b - 256;
    }
    return b;
}

fn get_scale_min_k4(j: u32, base: u32) -> vec2<u32> {
    // base points at the 12-byte scales array of BlockQ4_K.
    if (j < 4u) {
        return vec2<u32>(byte_at(base + j) & 63u, byte_at(base + j + 4u) & 63u);
    }
    let a = (byte_at(base + j + 4u) & 0x0fu) | ((byte_at(base + j - 4u) >> 6u) << 4u);
    let b = (byte_at(base + j + 4u) >> 4u) | ((byte_at(base + j) >> 6u) << 4u);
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
fn matmul_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let w_base = row * ncols;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var c = 0u; c < ncols; c = c + 1u) {
        acc = acc + bitcast<f32>(weights[w_base + c]) * xs[x_base + c];
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let w_base = row * ncols * 2u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var c = 0u; c < ncols; c = c + 1u) {
        acc = acc + f16_at(w_base + c * 2u) * xs[x_base + c];
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_q4_k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 144u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 144u;
        let d = f16_at(b);
        let dmin = f16_at(b + 2u);
        let obase = bi * 256u;
        for (var chunk = 0u; chunk < 4u; chunk = chunk + 1u) {
            let sm0 = get_scale_min_k4(2u * chunk, b + 4u);
            let sm1 = get_scale_min_k4(2u * chunk + 1u, b + 4u);
            let d1 = d * f32(sm0.x);
            let m1 = dmin * f32(sm0.y);
            let d2 = d * f32(sm1.x);
            let m2 = dmin * f32(sm1.y);
            let qbase = b + 16u + chunk * 32u;
            for (var l = 0u; l < 32u; l = l + 1u) {
                let q = byte_at(qbase + l);
                let v0 = d1 * f32(q & 15u) - m1;
                let v1 = d2 * f32(q >> 4u) - m2;
                acc = acc + v0 * xs[x_base + obase + chunk * 64u + l];
                acc = acc + v1 * xs[x_base + obase + chunk * 64u + 32u + l];
            }
        }
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_q6_k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 210u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 210u;
        let d = f16_at(b + 208u);
        let obase = bi * 256u;
        for (var half = 0u; half < 2u; half = half + 1u) {
            let ql_base = b + half * 64u;
            let qh_base = b + 128u + half * 32u;
            for (var l = 0u; l < 32u; l = l + 1u) {
                let ql0 = byte_at(ql_base + l);
                let ql1 = byte_at(ql_base + 32u + l);
                let qh = byte_at(qh_base + l);
                let q1 = i32((ql0 & 0x0fu) | ((qh & 3u) << 4u)) - 32;
                let q2 = i32((ql1 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
                let q3 = i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
                let q4 = i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
                let sb = b + 192u + half * 8u;
                let p = obase + half * 128u;
                let s1 = f32(i8_at(sb + l / 16u));
                let s2 = f32(i8_at(sb + 2u + l / 16u));
                let s3 = f32(i8_at(sb + 4u + l / 16u));
                let s4 = f32(i8_at(sb + 6u + l / 16u));
                acc = acc + d * s1 * f32(q1) * xs[x_base + p + l];
                acc = acc + d * s2 * f32(q2) * xs[x_base + p + 32u + l];
                acc = acc + d * s3 * f32(q3) * xs[x_base + p + 64u + l];
                acc = acc + d * s4 * f32(q4) * xs[x_base + p + 96u + l];
            }
        }
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_q8_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 32u;
    let row_base = row * blocks * 34u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 34u;
        let d = f16_at(b);
        let qb = b + 2u;
        let obase = bi * 32u;
        for (var l = 0u; l < 32u; l = l + 1u) {
            acc = acc + d * f32(i8_at(qb + l)) * xs[x_base + obase + l];
        }
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_tq1_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 54u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 54u;
        let d = f16_at(b + 52u);
        let obase = bi * 256u;
        for (var n = 0u; n < 5u; n = n + 1u) {
            let mul = pow3(n);
            for (var m = 0u; m < 32u; m = m + 1u) {
                let q = (byte_at(b + m) * mul) & 0xffu;
                let xi = ((q * 3u) >> 8u) & 0xffu;
                let val = d * (f32(xi) - 1.0);
                acc = acc + val * xs[x_base + obase + n * 32u + m];
            }
        }
        for (var n = 0u; n < 5u; n = n + 1u) {
            let mul = pow3(n);
            for (var m = 0u; m < 16u; m = m + 1u) {
                let q = (byte_at(b + 32u + m) * mul) & 0xffu;
                let xi = ((q * 3u) >> 8u) & 0xffu;
                let val = d * (f32(xi) - 1.0);
                acc = acc + val * xs[x_base + obase + 160u + n * 16u + m];
            }
        }
        for (var n = 0u; n < 4u; n = n + 1u) {
            let mul = pow3(n);
            for (var j = 0u; j < 4u; j = j + 1u) {
                let q = (byte_at(b + 48u + j) * mul) & 0xffu;
                let xi = ((q * 3u) >> 8u) & 0xffu;
                let val = d * (f32(xi) - 1.0);
                acc = acc + val * xs[x_base + obase + 240u + n * 4u + j];
            }
        }
    }
    out[idx] = acc;
}

@compute @workgroup_size(64)
fn matmul_tq2_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = params[0u];
    let nrows = params[1u];
    let ncols = params[2u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let t = idx / nrows;
    let row = idx % nrows;
    let blocks = ncols / 256u;
    let row_base = row * blocks * 66u;
    let x_base = t * ncols;
    var acc = 0.0;
    for (var bi = 0u; bi < blocks; bi = bi + 1u) {
        let b = row_base + bi * 66u;
        let d = f16_at(b + 64u);
        let obase = bi * 256u;
        for (var group = 0u; group < 2u; group = group + 1u) {
            for (var l = 0u; l < 4u; l = l + 1u) {
                for (var m = 0u; m < 32u; m = m + 1u) {
                    let byte = byte_at(b + group * 32u + m);
                    let code = (byte >> (2u * l)) & 3u;
                    let val = d * (f32(code) - 1.0);
                    acc = acc + val * xs[x_base + obase + group * 128u + l * 32u + m];
                }
            }
        }
    }
    out[idx] = acc;
}
