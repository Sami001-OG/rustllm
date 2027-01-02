// KV mirror append kernel matching the CPU F16 rounding and GPU mirror layout
// [layer, pos, n_kv, head_dim].
// bindings: 0=k, 1=v, 2=kbuf, 3=vbuf, 7=params
// params: [n_tokens, start_pos, n_kv, head_dim, max_seq, layer_off]

@group(0) @binding(0) var<storage, read> ksrc: array<f32>;
@group(0) @binding(1) var<storage, read> vsrc: array<f32>;
@group(0) @binding(2) var<storage, read_write> kbuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> vbuf: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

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

fn round_f16(f: f32) -> f32 {
    return f16_bits_to_f32(f32_to_f16_bits(f));
}

@compute @workgroup_size(64)
fn copy_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_tokens = params[0u];
    let start_pos = params[1u];
    let n_kv = params[2u];
    let hd = params[3u];
    let max_seq = params[4u];
    let layer_off = params[5u];
    let kvd = n_kv * hd;
    let idx = gid.x;
    if (idx >= n_tokens * kvd) { return; }
    let t = idx / kvd;
    let rem = idx % kvd;
    let kvh = rem / hd;
    let d = rem % hd;
    let pos = start_pos + t;
    if (pos >= max_seq) { return; }
    let dst = layer_off + (kvh * max_seq + pos) * hd + d;
    kbuf[dst] = round_f16(ksrc[idx]);
    vbuf[dst] = round_f16(vsrc[idx]);
}
