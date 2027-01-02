// language: metal2.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

typedef float type_1[1];
typedef metal::atomic_uint type_4[1];
// Fixed-size params binding avoids Apple clang -Warray-bounds on naga's runtime-sized array[1] lowering.
typedef uint params_t[16];

void put_byte(
    uint off,
    uint val,
    device type_4& qout,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint word = off >> 2u;
    uint sh = (off & 3u) * 8u;
    uint mask = 255u << sh;
    uint _e13 = metal::atomic_fetch_and_explicit(&qout[word], ~(mask), metal::memory_order_relaxed);
    uint _e19 = metal::atomic_fetch_or_explicit(&qout[word], (val & 255u) << sh, metal::memory_order_relaxed);
    return;
}

void put_u16_(
    uint off_1,
    uint val_1,
    device type_4& qout,
    constant _mslBufferSizes& _buffer_sizes
) {
    put_byte(off_1, val_1 & 255u, qout, _buffer_sizes);
    put_byte(off_1 + 1u, (val_1 >> 8u) & 255u, qout, _buffer_sizes);
    return;
}

void put_f32_(
    uint off_2,
    float val_2,
    device type_4& qout,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint bits = as_type<uint>(val_2);
    put_byte(off_2, bits & 255u, qout, _buffer_sizes);
    put_byte(off_2 + 1u, (bits >> 8u) & 255u, qout, _buffer_sizes);
    put_byte(off_2 + 2u, (bits >> 16u) & 255u, qout, _buffer_sizes);
    put_byte(off_2 + 3u, (bits >> 24u) & 255u, qout, _buffer_sizes);
    return;
}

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
    uint bits_1 = as_type<uint>(f);
    uint sign = (bits_1 >> 16u) & 32768u;
    int exp = static_cast<int>((bits_1 >> 23u) & 255u);
    uint mant = bits_1 & 8388607u;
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

int naga_f2i32(float value) {
    return static_cast<int>(metal::clamp(value, -2147483600.0, 2147483500.0));
}

int round_away(
    float v
) {
    float half_1 = (v < 0.0) ? -0.5 : 0.5;
    return naga_f2i32(metal::trunc(v + half_1));
}

int clamp_q8_(
    int q
) {
    int r = {};
    r = q;
    int _e2 = r;
    if (_e2 > 127) {
        r = 127;
    }
    int _e6 = r;
    if (_e6 < -127) {
        r = -127;
    }
    int _e10 = r;
    return _e10;
}
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct quantize_q8_0_Input {
};
kernel void quantize_q8_0_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1 const& xs [[buffer(0)]]
, device type_4& qout [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float amax = 0.0;
    uint j = 0u;
    uint j_1 = 0u;
    uint rows = params[0];
    uint ncols = params[1];
    uint blocks = naga_div(ncols, 32u);
    uint idx = gid.x;
    if (idx >= (rows * blocks)) {
        return;
    }
    uint row = naga_div(idx, blocks);
    uint bi = naga_mod(idx, blocks);
    uint xbase = (row * ncols) + (bi * 32u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e33 = j;
            j = _e33 + 1u;
        }
        loop_init = false;
        uint _e22 = j;
        if (_e22 < 32u) {
        } else {
            break;
        }
        {
            uint _e26 = j;
            float v_1 = xs[xbase + _e26];
            float _e30 = amax;
            amax = metal::max(_e30, metal::abs(v_1));
        }
    }
    float _e36 = amax;
    float d = _e36 / 127.0;
    float id = (d != 0.0) ? (1.0 / d) : 0.0;
    uint ybase = idx * 34u;
    uint _e47 = f32_to_f16_bits(d);
    put_u16_(ybase, _e47, qout, _buffer_sizes);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e68 = j_1;
            j_1 = _e68 + 1u;
        }
        loop_init_1 = false;
        uint _e50 = j_1;
        if (_e50 < 32u) {
        } else {
            break;
        }
        {
            uint _e54 = j_1;
            float _e57 = xs[xbase + _e54];
            int _e59 = round_away(_e57 * id);
            int _e60 = clamp_q8_(_e59);
            uint _e63 = j_1;
            put_byte((ybase + 2u) + _e63, static_cast<uint>(_e60) & 255u, qout, _buffer_sizes);
        }
    }
    return;
}


struct quantize_q8_kInput {
};
kernel void quantize_q8_k(
  metal::uint3 gid_1 [[thread_position_in_grid]]
, device type_1 const& xs [[buffer(0)]]
, device type_4& qout [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float amax_1 = 0.0;
    float maxv = 0.0;
    uint j_2 = 0u;
    uint j_3 = 0u;
    uint s = 0u;
    uint s_1 = 0u;
    int bsum = {};
    uint j_4 = {};
    uint rows_1 = params[0];
    uint ncols_1 = params[1];
    uint blocks_1 = naga_div(ncols_1, 256u);
    uint idx_1 = gid_1.x;
    if (idx_1 >= (rows_1 * blocks_1)) {
        return;
    }
    uint row_1 = naga_div(idx_1, blocks_1);
    uint bi_1 = naga_mod(idx_1, blocks_1);
    uint xbase_1 = (row_1 * ncols_1) + (bi_1 * 256u);
    uint ybase_1 = idx_1 * 292u;
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e37 = j_2;
            j_2 = _e37 + 1u;
        }
        loop_init_2 = false;
        uint _e26 = j_2;
        if (_e26 < 256u) {
        } else {
            break;
        }
        {
            uint _e30 = j_2;
            float v_2 = xs[xbase_1 + _e30];
            float ax = metal::abs(v_2);
            float _e35 = amax_1;
            if (ax > _e35) {
                amax_1 = ax;
                maxv = v_2;
            }
        }
    }
    float _e40 = amax_1;
    if (_e40 == 0.0) {
        put_f32_(ybase_1, 0.0, qout, _buffer_sizes);
        uint2 loop_bound_3 = uint2(4294967295u);
        bool loop_init_3 = true;
        while(true) {
            if (metal::all(loop_bound_3 == uint2(0u))) { break; }
            loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
            if (!loop_init_3) {
                uint _e54 = j_3;
                j_3 = _e54 + 1u;
            }
            loop_init_3 = false;
            uint _e46 = j_3;
            if (_e46 < 256u) {
            } else {
                break;
            }
            {
                uint _e51 = j_3;
                put_byte((ybase_1 + 4u) + _e51, 0u, qout, _buffer_sizes);
            }
        }
        uint2 loop_bound_4 = uint2(4294967295u);
        bool loop_init_4 = true;
        while(true) {
            if (metal::all(loop_bound_4 == uint2(0u))) { break; }
            loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
            if (!loop_init_4) {
                uint _e69 = s;
                s = _e69 + 1u;
            }
            loop_init_4 = false;
            uint _e59 = s;
            if (_e59 < 16u) {
            } else {
                break;
            }
            {
                uint _e65 = s;
                put_u16_((ybase_1 + 260u) + (2u * _e65), 0u, qout, _buffer_sizes);
            }
        }
        return;
    }
    float _e72 = maxv;
    float iscale = -127.0 / _e72;
    put_f32_(ybase_1, 1.0 / iscale, qout, _buffer_sizes);
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            uint _e122 = s_1;
            s_1 = _e122 + 1u;
        }
        loop_init_5 = false;
        uint _e79 = s_1;
        if (_e79 < 16u) {
        } else {
            break;
        }
        {
            bsum = 0;
            j_4 = 0u;
            uint2 loop_bound_6 = uint2(4294967295u);
            bool loop_init_6 = true;
            while(true) {
                if (metal::all(loop_bound_6 == uint2(0u))) { break; }
                loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
                if (!loop_init_6) {
                    uint _e109 = j_4;
                    j_4 = _e109 + 1u;
                }
                loop_init_6 = false;
                uint _e86 = j_4;
                if (_e86 < 16u) {
                } else {
                    break;
                }
                {
                    uint _e89 = s_1;
                    uint _e92 = j_4;
                    uint col = (_e89 * 16u) + _e92;
                    float _e97 = xs[xbase_1 + col];
                    int _e99 = round_away(iscale * _e97);
                    int _e100 = clamp_q8_(_e99);
                    put_byte((ybase_1 + 4u) + col, static_cast<uint>(_e100) & 255u, qout, _buffer_sizes);
                    int _e107 = bsum;
                    bsum = as_type<int>(as_type<uint>(_e107) + as_type<uint>(_e100));
                }
            }
            uint _e115 = s_1;
            int _e118 = bsum;
            put_u16_((ybase_1 + 260u) + (2u * _e115), static_cast<uint>(_e118) & 65535u, qout, _buffer_sizes);
        }
    }
    return;
}
