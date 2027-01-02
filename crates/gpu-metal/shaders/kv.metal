// language: metal2.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
    uint size4;
};

typedef float type_1[1];
// Fixed-size params binding avoids Apple clang -Warray-bounds on naga's runtime-sized array[1] lowering.
typedef uint params_t[16];

uint f32_to_f16_bits(
    float f
) {
    uint m = {};
    int e = {};
    uint half_ = {};
    bool local = {};
    bool local_1 = {};
    uint h = {};
    bool local_2 = {};
    bool local_3 = {};
    uint bits = as_type<uint>(f);
    uint sign = (bits >> 16u) & 32768u;
    int exp = static_cast<int>((bits >> 23u) & 255u);
    uint mant = bits & 8388607u;
    if (exp == 255) {
        if (mant == 0u) {
            return sign | 31744u;
        }
        m = mant >> 13u;
        uint _e22 = m;
        if (_e22 < 512u) {
            m = 512u;
        }
        uint _e28 = m;
        return (sign | 31744u) | _e28;
    }
    e = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(exp) - as_type<uint>(127))) + as_type<uint>(15));
    int _e35 = e;
    if (_e35 >= 31) {
        return sign | 31744u;
    }
    int _e40 = e;
    if (_e40 <= 0) {
        int _e43 = e;
        if (_e43 < -10) {
            return sign;
        }
        uint mm = mant | 8388608u;
        int _e48 = e;
        uint shift = static_cast<uint>(as_type<int>(as_type<uint>(14) - as_type<uint>(_e48)));
        half_ = mm >> shift;
        uint rem = mm & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (!((rem > halfway))) {
            if (rem == halfway) {
                uint _e70 = half_;
                local_1 = (_e70 & 1u) != 0u;
            } else {
                local_1 = false;
            }
            bool _e76 = local_1;
            local = _e76;
        } else {
            local = true;
        }
        bool _e78 = local;
        if (_e78) {
            uint _e79 = half_;
            half_ = _e79 + 1u;
        }
        uint _e82 = half_;
        return sign | _e82;
    }
    int _e84 = e;
    h = (static_cast<uint>(_e84) << 10u) | (mant >> 13u);
    uint rem_1 = mant & 8191u;
    if (!((rem_1 > 4096u))) {
        if (rem_1 == 4096u) {
            uint _e103 = h;
            local_3 = (_e103 & 1u) != 0u;
        } else {
            local_3 = false;
        }
        bool _e109 = local_3;
        local_2 = _e109;
    } else {
        local_2 = true;
    }
    bool _e111 = local_2;
    if (_e111) {
        uint _e112 = h;
        h = _e112 + 1u;
    }
    uint _e115 = h;
    return sign | _e115;
}

float f16_bits_to_f32_(
    uint h_1
) {
    uint m_1 = {};
    uint ex = 113u;
    uint e_1 = (h_1 >> 10u) & 31u;
    uint sign_1 = (h_1 & 32768u) << 16u;
    if (e_1 == 0u) {
        if ((h_1 & 1023u) == 0u) {
            return as_type<float>(sign_1);
        }
        m_1 = h_1 & 1023u;
        uint2 loop_bound = uint2(4294967295u);
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            uint _e21 = m_1;
            if ((_e21 & 1024u) != 0u) {
                break;
            }
            uint _e26 = m_1;
            m_1 = _e26 << 1u;
            uint _e29 = ex;
            ex = _e29 - 1u;
        }
        uint _e32 = m_1;
        m_1 = _e32 & 1023u;
        uint _e35 = ex;
        uint _e39 = m_1;
        return as_type<float>((sign_1 | (_e35 << 23u)) | (_e39 << 13u));
    }
    if (e_1 == 31u) {
        return as_type<float>((sign_1 | 2139095040u) | ((h_1 & 1023u) << 13u));
    }
    return as_type<float>((sign_1 | ((e_1 + 112u) << 23u)) | ((h_1 & 1023u) << 13u));
}

float round_f16_(
    float f_1
) {
    uint _e1 = f32_to_f16_bits(f_1);
    float _e2 = f16_bits_to_f32_(_e1);
    return _e2;
}
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct copy_kvInput {
};
kernel void copy_kv(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1 const& ksrc [[buffer(0)]]
, device type_1 const& vsrc [[buffer(1)]]
, device type_1& kbuf [[buffer(2)]]
, device type_1& vbuf [[buffer(3)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_tokens = params[0];
    uint start_pos = params[1];
    uint n_kv = params[2];
    uint hd = params[3];
    uint max_seq = params[4];
    uint layer_off = params[5];
    uint kvd = n_kv * hd;
    uint idx = gid.x;
    if (idx >= (n_tokens * kvd)) {
        return;
    }
    uint t = naga_div(idx, kvd);
    uint rem_2 = naga_mod(idx, kvd);
    uint kvh = naga_div(rem_2, hd);
    uint d = naga_mod(rem_2, hd);
    uint pos = start_pos + t;
    if (pos >= max_seq) {
        return;
    }
    uint dst = (layer_off + (((kvh * max_seq) + pos) * hd)) + d;
    float _e38 = ksrc[idx];
    float _e39 = round_f16_(_e38);
    kbuf[dst] = _e39;
    float _e44 = vsrc[idx];
    float _e45 = round_f16_(_e44);
    vbuf[dst] = _e45;
    return;
}
