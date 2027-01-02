// Activation quantization kernels matching rustllm_kernels::scalar
// quantize_row_q8_0 / quantize_row_q8_k bit-for-bit.
// binding 0: input xs [rows, ncols] f32
// binding 1: output quantized blocks (raw little-endian bytes; atomic writes
//            avoid overlapping u32 word updates across invocation boundaries)
// binding 7: params = [rows, ncols]

@group(0) @binding(0) var<storage, read> xs: array<f32>;
@group(0) @binding(1) var<storage, read_write> qout: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

fn put_byte(off: u32, val: u32) {
    let word = off >> 2u;
    let sh = (off & 3u) * 8u;
    let mask = 0xffu << sh;
    atomicAnd(&qout[word], ~mask);
    atomicOr(&qout[word], (val & 0xffu) << sh);
}

fn put_u16(off: u32, val: u32) {
    put_byte(off, val & 0xffu);
    put_byte(off + 1u, (val >> 8u) & 0xffu);
}

fn put_f32(off: u32, val: f32) {
    let bits = bitcast<u32>(val);
    put_byte(off, bits & 0xffu);
    put_byte(off + 1u, (bits >> 8u) & 0xffu);
    put_byte(off + 2u, (bits >> 16u) & 0xffu);
    put_byte(off + 3u, (bits >> 24u) & 0xffu);
}

fn f32_to_f16_bits(f: f32) -> u32 {
    let bits = bitcast<u32>(f);
    let sign = (bits >> 16u) & 0x8000u;
    let exp = i32((bits >> 23u) & 0xffu);
    let mant = bits & 0x7fffffu;
    if (exp == 0xff) {
        if (mant == 0u) { return sign | 0x7c00u; }
        var m = mant >> 13u;
        if (m < 0x200u) { m = 0x200u; }
        return sign | 0x7c00u | m;
    }
    var e = exp - 127 + 15;
    if (e >= 31) { return sign | 0x7c00u; }
    if (e <= 0) {
        if (e < -10) { return sign; }
        let mm = mant | 0x800000u;
        let shift = u32(14 - e);
        var half = mm >> shift;
        let rem = mm & ((1u << shift) - 1u);
        let halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) { half = half + 1u; }
        return sign | half;
    }
    var h = (u32(e) << 10u) | (mant >> 13u);
    let rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) { h = h + 1u; }
    return sign | h;
}

fn round_away(v: f32) -> i32 {
    let half = select(0.5, -0.5, v < 0.0);
    return i32(trunc(v + half));
}

fn clamp_q8(q: i32) -> i32 {
    var r = q;
    if (r > 127) { r = 127; }
    if (r < -127) { r = -127; }
    return r;
}

@compute @workgroup_size(64)
fn quantize_q8_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = params[0u];
    let ncols = params[1u];
    let blocks = ncols / 32u;
    let idx = gid.x;
    if (idx >= rows * blocks) { return; }
    let row = idx / blocks;
    let bi = idx % blocks;
    let xbase = row * ncols + bi * 32u;
    var amax = 0.0;
    for (var j = 0u; j < 32u; j = j + 1u) {
        let v = xs[xbase + j];
        amax = max(amax, abs(v));
    }
    let d = amax / 127.0;
    let id = select(0.0, 1.0 / d, d != 0.0);
    let ybase = idx * 34u;
    put_u16(ybase, f32_to_f16_bits(d));
    for (var j = 0u; j < 32u; j = j + 1u) {
        let q = clamp_q8(round_away(xs[xbase + j] * id));
        put_byte(ybase + 2u + j, u32(q) & 0xffu);
    }
}

@compute @workgroup_size(64)
fn quantize_q8_k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = params[0u];
    let ncols = params[1u];
    let blocks = ncols / 256u;
    let idx = gid.x;
    if (idx >= rows * blocks) { return; }
    let row = idx / blocks;
    let bi = idx % blocks;
    let xbase = row * ncols + bi * 256u;
    let ybase = idx * 292u;
    var amax = 0.0;
    var maxv = 0.0;
    for (var j = 0u; j < 256u; j = j + 1u) {
        let v = xs[xbase + j];
        let ax = abs(v);
        if (ax > amax) {
            amax = ax;
            maxv = v;
        }
    }
    if (amax == 0.0) {
        put_f32(ybase, 0.0);
        for (var j = 0u; j < 256u; j = j + 1u) { put_byte(ybase + 4u + j, 0u); }
        for (var s = 0u; s < 16u; s = s + 1u) { put_u16(ybase + 260u + 2u * s, 0u); }
        return;
    }
    let iscale = -127.0 / maxv;
    put_f32(ybase, 1.0 / iscale);
    for (var s = 0u; s < 16u; s = s + 1u) {
        var bsum = 0;
        for (var j = 0u; j < 16u; j = j + 1u) {
            let col = s * 16u + j;
            let q = clamp_q8(round_away(iscale * xs[xbase + col]));
            put_byte(ybase + 4u + col, u32(q) & 0xffu);
            bsum = bsum + q;
        }
        put_u16(ybase + 260u + 2u * s, u32(bsum) & 0xffffu);
    }
}
