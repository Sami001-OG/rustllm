// language: metal2.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
};

// Fixed-size params binding avoids Apple clang -Warray-bounds on naga's runtime-sized array[1] lowering.
typedef uint params_t[16];
typedef float type_3[1];

uint wbyte(
    uint off,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = weights[off >> 2u];
    return (_e5 >> ((off & 3u) * 8u)) & 255u;
}

uint qbyte(
    uint off_1,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = q8_[off_1 >> 2u];
    return (_e5 >> ((off_1 & 3u) * 8u)) & 255u;
}

int w_i8_(
    uint off_2,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = wbyte(off_2, weights, _buffer_sizes);
    int b = static_cast<int>(_e1);
    return (b >= 128) ? as_type<int>(as_type<uint>(b) - as_type<uint>(256)) : b;
}

int q_i8_(
    uint off_3,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = qbyte(off_3, q8_, _buffer_sizes);
    int b_1 = static_cast<int>(_e1);
    return (b_1 >= 128) ? as_type<int>(as_type<uint>(b_1) - as_type<uint>(256)) : b_1;
}

uint q_u16_(
    uint off_4,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = qbyte(off_4, q8_, _buffer_sizes);
    uint _e4 = qbyte(off_4 + 1u, q8_, _buffer_sizes);
    return _e1 | (_e4 << 8u);
}

int q_i16_(
    uint off_5,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = q_u16_(off_5, q8_, _buffer_sizes);
    int i = static_cast<int>(_e1);
    return (_e1 >= 32768u) ? as_type<int>(as_type<uint>(i) - as_type<uint>(65536)) : i;
}

float q_f32_(
    uint off_6,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = qbyte(off_6, q8_, _buffer_sizes);
    uint _e4 = qbyte(off_6 + 1u, q8_, _buffer_sizes);
    uint _e10 = qbyte(off_6 + 2u, q8_, _buffer_sizes);
    uint _e16 = qbyte(off_6 + 3u, q8_, _buffer_sizes);
    return as_type<float>(((_e1 | (_e4 << 8u)) | (_e10 << 16u)) | (_e16 << 24u));
}

float f16_bits_to_f32_(
    uint h
) {
    uint m_3 = {};
    uint ex = 113u;
    uint e = (h >> 10u) & 31u;
    uint sign = (h & 32768u) << 16u;
    if (e == 0u) {
        if ((h & 1023u) == 0u) {
            return as_type<float>(sign);
        }
        m_3 = h & 1023u;
        uint2 loop_bound = uint2(4294967295u);
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            uint _e21 = m_3;
            if ((_e21 & 1024u) != 0u) {
                break;
            }
            uint _e26 = m_3;
            m_3 = _e26 << 1u;
            uint _e29 = ex;
            ex = _e29 - 1u;
        }
        uint _e32 = m_3;
        m_3 = _e32 & 1023u;
        uint _e35 = ex;
        uint _e39 = m_3;
        return as_type<float>((sign | (_e35 << 23u)) | (_e39 << 13u));
    }
    if (e == 31u) {
        return as_type<float>((sign | 2139095040u) | ((h & 1023u) << 13u));
    }
    return as_type<float>((sign | ((e + 112u) << 23u)) | ((h & 1023u) << 13u));
}

float w_f16_(
    uint off_7,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = wbyte(off_7, weights, _buffer_sizes);
    uint _e4 = wbyte(off_7 + 1u, weights, _buffer_sizes);
    float _e8 = f16_bits_to_f32_(_e1 | (_e4 << 8u));
    return _e8;
}

float q_f16_(
    uint off_8,
    device type_1 const& q8_,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = q_u16_(off_8, q8_, _buffer_sizes);
    float _e2 = f16_bits_to_f32_(_e1);
    return _e2;
}

metal::uint2 get_scale_min_k4_(
    uint j_3,
    uint base,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (j_3 < 4u) {
        uint _e5 = wbyte(base + j_3, weights, _buffer_sizes);
        uint _e11 = wbyte((base + j_3) + 4u, weights, _buffer_sizes);
        return metal::uint2(_e5 & 63u, _e11 & 63u);
    }
    uint _e18 = wbyte((base + j_3) + 4u, weights, _buffer_sizes);
    uint _e24 = wbyte((base + j_3) - 4u, weights, _buffer_sizes);
    uint a = (_e18 & 15u) | ((_e24 >> 6u) << 4u);
    uint _e33 = wbyte((base + j_3) + 4u, weights, _buffer_sizes);
    uint _e37 = wbyte(base + j_3, weights, _buffer_sizes);
    uint b_2 = (_e33 >> 4u) | ((_e37 >> 6u) << 4u);
    return metal::uint2(a, b_2);
}

uint pow3_(
    uint n_3
) {
    if (n_3 == 0u) {
        return 1u;
    }
    if (n_3 == 1u) {
        return 3u;
    }
    if (n_3 == 2u) {
        return 9u;
    }
    if (n_3 == 3u) {
        return 27u;
    }
    return 81u;
}
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct matmul_q4_k_q8_Input {
};
kernel void matmul_q4_k_q8_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf = 0.0;
    uint bi = 0u;
    int minsum = {};
    uint s = {};
    int sum = {};
    uint chunk = {};
    int dot0_ = {};
    int dot1_ = {};
    uint l = {};
    uint batch = params[0];
    uint nrows = params[1];
    uint ncols = params[2];
    uint idx = gid.x;
    if (idx >= (batch * nrows)) {
        return;
    }
    uint t = naga_div(idx, nrows);
    uint row = naga_mod(idx, nrows);
    uint blocks = naga_div(ncols, 256u);
    uint row_base = (row * blocks) * 144u;
    uint qrow = (t * blocks) * 292u;
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init) {
            uint _e177 = bi;
            bi = _e177 + 1u;
        }
        loop_init = false;
        uint _e27 = bi;
        if (_e27 < blocks) {
        } else {
            break;
        }
        {
            uint _e29 = bi;
            uint b_3 = row_base + (_e29 * 144u);
            uint _e33 = bi;
            uint yb = qrow + (_e33 * 292u);
            float _e37 = w_f16_(b_3, weights, _buffer_sizes);
            float _e40 = w_f16_(b_3 + 2u, weights, _buffer_sizes);
            float _e41 = q_f32_(yb, q8_, _buffer_sizes);
            float d = _e37 * _e41;
            float dmin = _e40 * _e41;
            minsum = 0;
            s = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e77 = s;
                    s = _e77 + 1u;
                }
                loop_init_1 = false;
                uint _e48 = s;
                if (_e48 < 8u) {
                } else {
                    break;
                }
                {
                    uint _e51 = s;
                    metal::uint2 _e54 = get_scale_min_k4_(_e51, b_3 + 4u, weights, _buffer_sizes);
                    uint _e57 = s;
                    int _e61 = q_i16_((yb + 260u) + (_e57 * 4u), q8_, _buffer_sizes);
                    uint _e64 = s;
                    int _e70 = q_i16_(((yb + 260u) + (_e64 * 4u)) + 2u, q8_, _buffer_sizes);
                    int bsum = as_type<int>(as_type<uint>(_e61) + as_type<uint>(_e70));
                    int _e72 = minsum;
                    minsum = as_type<int>(as_type<uint>(_e72) + as_type<uint>(as_type<int>(as_type<uint>(bsum) * as_type<uint>(static_cast<int>(_e54.y)))));
                }
            }
            sum = 0;
            chunk = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e165 = chunk;
                    chunk = _e165 + 1u;
                }
                loop_init_2 = false;
                uint _e84 = chunk;
                if (_e84 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e88 = chunk;
                    metal::uint2 _e92 = get_scale_min_k4_(2u * _e88, b_3 + 4u, weights, _buffer_sizes);
                    uint _e94 = chunk;
                    metal::uint2 _e100 = get_scale_min_k4_((2u * _e94) + 1u, b_3 + 4u, weights, _buffer_sizes);
                    dot0_ = 0;
                    dot1_ = 0;
                    l = 0u;
                    uint2 loop_bound_4 = uint2(4294967295u);
                    bool loop_init_3 = true;
                    while(true) {
                        if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                        loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                        if (!loop_init_3) {
                            uint _e151 = l;
                            l = _e151 + 1u;
                        }
                        loop_init_3 = false;
                        uint _e107 = l;
                        if (_e107 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e112 = chunk;
                            uint _e116 = l;
                            uint _e118 = wbyte(((b_3 + 16u) + (_e112 * 32u)) + _e116, weights, _buffer_sizes);
                            int _e119 = dot0_;
                            uint _e125 = chunk;
                            uint _e129 = l;
                            int _e131 = q_i8_(((yb + 4u) + (_e125 * 64u)) + _e129, q8_, _buffer_sizes);
                            dot0_ = as_type<int>(as_type<uint>(_e119) + as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(_e118 & 15u)) * as_type<uint>(_e131))));
                            int _e134 = dot1_;
                            uint _e140 = chunk;
                            uint _e146 = l;
                            int _e148 = q_i8_((((yb + 4u) + (_e140 * 64u)) + 32u) + _e146, q8_, _buffer_sizes);
                            dot1_ = as_type<int>(as_type<uint>(_e134) + as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(_e118 >> 4u)) * as_type<uint>(_e148))));
                        }
                    }
                    int _e154 = sum;
                    int _e155 = dot0_;
                    int _e160 = dot1_;
                    sum = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(_e154) + as_type<uint>(as_type<int>(as_type<uint>(_e155) * as_type<uint>(static_cast<int>(_e92.x)))))) + as_type<uint>(as_type<int>(as_type<uint>(_e160) * as_type<uint>(static_cast<int>(_e100.x)))));
                }
            }
            float _e168 = sumf;
            int _e169 = sum;
            int _e173 = minsum;
            sumf = (_e168 + (d * static_cast<float>(_e169))) - (dmin * static_cast<float>(_e173));
        }
    }
    float _e182 = sumf;
    out[idx] = _e182;
    return;
}


struct matmul_q6_k_q8_Input {
};
kernel void matmul_q6_k_q8_(
  metal::uint3 gid_1 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf_1 = 0.0;
    uint bi_1 = 0u;
    int sum_1 = {};
    uint half_ = {};
    uint l_1 = {};
    uint batch_1 = params[0];
    uint nrows_1 = params[1];
    uint ncols_1 = params[2];
    uint idx_1 = gid_1.x;
    if (idx_1 >= (batch_1 * nrows_1)) {
        return;
    }
    uint t_1 = naga_div(idx_1, nrows_1);
    uint row_1 = naga_mod(idx_1, nrows_1);
    uint blocks_1 = naga_div(ncols_1, 256u);
    uint row_base_1 = (row_1 * blocks_1) * 210u;
    uint qrow_1 = (t_1 * blocks_1) * 292u;
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_4 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_4) {
            uint _e190 = bi_1;
            bi_1 = _e190 + 1u;
        }
        loop_init_4 = false;
        uint _e27 = bi_1;
        if (_e27 < blocks_1) {
        } else {
            break;
        }
        {
            uint _e29 = bi_1;
            uint b_4 = row_base_1 + (_e29 * 210u);
            uint _e33 = bi_1;
            uint yb_1 = qrow_1 + (_e33 * 292u);
            float _e39 = w_f16_(b_4 + 208u, weights, _buffer_sizes);
            float _e40 = q_f32_(yb_1, q8_, _buffer_sizes);
            sum_1 = 0;
            half_ = 0u;
            uint2 loop_bound_6 = uint2(4294967295u);
            bool loop_init_5 = true;
            while(true) {
                if (metal::all(loop_bound_6 == uint2(0u))) { break; }
                loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
                if (!loop_init_5) {
                    uint _e181 = half_;
                    half_ = _e181 + 1u;
                }
                loop_init_5 = false;
                uint _e45 = half_;
                if (_e45 < 2u) {
                } else {
                    break;
                }
                {
                    l_1 = 0u;
                    uint2 loop_bound_7 = uint2(4294967295u);
                    bool loop_init_6 = true;
                    while(true) {
                        if (metal::all(loop_bound_7 == uint2(0u))) { break; }
                        loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
                        if (!loop_init_6) {
                            uint _e178 = l_1;
                            l_1 = _e178 + 1u;
                        }
                        loop_init_6 = false;
                        uint _e50 = l_1;
                        if (_e50 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e53 = half_;
                            uint _e57 = l_1;
                            uint _e59 = wbyte((b_4 + (_e53 * 64u)) + _e57, weights, _buffer_sizes);
                            uint _e60 = half_;
                            uint _e66 = l_1;
                            uint _e68 = wbyte(((b_4 + (_e60 * 64u)) + 32u) + _e66, weights, _buffer_sizes);
                            uint _e71 = half_;
                            uint _e75 = l_1;
                            uint _e77 = wbyte(((b_4 + 128u) + (_e71 * 32u)) + _e75, weights, _buffer_sizes);
                            int q1_ = as_type<int>(as_type<uint>(static_cast<int>((_e59 & 15u) | ((_e77 & 3u) << 4u))) - as_type<uint>(32));
                            int q2_ = as_type<int>(as_type<uint>(static_cast<int>((_e68 & 15u) | (((_e77 >> 2u) & 3u) << 4u))) - as_type<uint>(32));
                            int q3_ = as_type<int>(as_type<uint>(static_cast<int>((_e59 >> 4u) | (((_e77 >> 4u) & 3u) << 4u))) - as_type<uint>(32));
                            int q4_ = as_type<int>(as_type<uint>(static_cast<int>((_e68 >> 4u) | (((_e77 >> 6u) & 3u) << 4u))) - as_type<uint>(32));
                            uint _e126 = half_;
                            uint sb = (b_4 + 192u) + (_e126 * 8u);
                            uint _e130 = l_1;
                            uint is = naga_div(_e130, 16u);
                            int _e134 = w_i8_(sb + is, weights, _buffer_sizes);
                            int _e138 = w_i8_((sb + 2u) + is, weights, _buffer_sizes);
                            int _e142 = w_i8_((sb + 4u) + is, weights, _buffer_sizes);
                            int _e146 = w_i8_((sb + 6u) + is, weights, _buffer_sizes);
                            uint _e149 = half_;
                            uint _e153 = l_1;
                            uint pbase = ((4u + yb_1) + (_e149 * 128u)) + _e153;
                            int _e155 = sum_1;
                            int _e157 = q_i8_(pbase, q8_, _buffer_sizes);
                            int _e163 = q_i8_(pbase + 32u, q8_, _buffer_sizes);
                            int _e169 = q_i8_(pbase + 64u, q8_, _buffer_sizes);
                            int _e175 = q_i8_(pbase + 96u, q8_, _buffer_sizes);
                            sum_1 = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(_e155) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(q1_) * as_type<uint>(_e134))) * as_type<uint>(_e157))))) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(q2_) * as_type<uint>(_e138))) * as_type<uint>(_e163))))) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(q3_) * as_type<uint>(_e142))) * as_type<uint>(_e169))))) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(q4_) * as_type<uint>(_e146))) * as_type<uint>(_e175))));
                        }
                    }
                }
            }
            float _e184 = sumf_1;
            int _e186 = sum_1;
            sumf_1 = _e184 + ((_e39 * _e40) * static_cast<float>(_e186));
        }
    }
    float _e195 = sumf_1;
    out[idx_1] = _e195;
    return;
}


struct matmul_q5_0_q8_Input {
};
kernel void matmul_q5_0_q8_(
  metal::uint3 gid_2 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf_2 = 0.0;
    uint bi_2 = 0u;
    int sumi = {};
    uint j = {};
    uint batch_2 = params[0];
    uint nrows_2 = params[1];
    uint ncols_2 = params[2];
    uint idx_2 = gid_2.x;
    if (idx_2 >= (batch_2 * nrows_2)) {
        return;
    }
    uint t_2 = naga_div(idx_2, nrows_2);
    uint row_2 = naga_mod(idx_2, nrows_2);
    uint blocks_2 = naga_div(ncols_2, 32u);
    uint row_base_2 = (row_2 * blocks_2) * 22u;
    uint qrow_2 = (t_2 * blocks_2) * 34u;
    uint2 loop_bound_8 = uint2(4294967295u);
    bool loop_init_7 = true;
    while(true) {
        if (metal::all(loop_bound_8 == uint2(0u))) { break; }
        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
        if (!loop_init_7) {
            uint _e122 = bi_2;
            bi_2 = _e122 + 1u;
        }
        loop_init_7 = false;
        uint _e27 = bi_2;
        if (_e27 < blocks_2) {
        } else {
            break;
        }
        {
            uint _e29 = bi_2;
            uint b_5 = row_base_2 + (_e29 * 22u);
            uint _e33 = bi_2;
            uint yb_2 = qrow_2 + (_e33 * 34u);
            float _e37 = w_f16_(b_5, weights, _buffer_sizes);
            float _e38 = q_f16_(yb_2, q8_, _buffer_sizes);
            uint _e41 = wbyte(b_5 + 2u, weights, _buffer_sizes);
            uint _e44 = wbyte(b_5 + 3u, weights, _buffer_sizes);
            uint _e50 = wbyte(b_5 + 4u, weights, _buffer_sizes);
            uint _e56 = wbyte(b_5 + 5u, weights, _buffer_sizes);
            uint qh = ((_e41 | (_e44 << 8u)) | (_e50 << 16u)) | (_e56 << 24u);
            sumi = 0;
            j = 0u;
            uint2 loop_bound_9 = uint2(4294967295u);
            bool loop_init_8 = true;
            while(true) {
                if (metal::all(loop_bound_9 == uint2(0u))) { break; }
                loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
                if (!loop_init_8) {
                    uint _e113 = j;
                    j = _e113 + 1u;
                }
                loop_init_8 = false;
                uint _e64 = j;
                if (_e64 < 16u) {
                } else {
                    break;
                }
                {
                    uint _e67 = j;
                    uint xh0_ = ((qh >> _e67) << 4u) & 16u;
                    uint _e73 = j;
                    uint xh1_ = (qh >> (_e73 + 12u)) & 16u;
                    uint _e81 = j;
                    uint _e83 = wbyte((b_5 + 6u) + _e81, weights, _buffer_sizes);
                    int v0_ = as_type<int>(as_type<uint>(static_cast<int>((_e83 & 15u) | xh0_)) - as_type<uint>(16));
                    int v1_ = as_type<int>(as_type<uint>(static_cast<int>((_e83 >> 4u) | xh1_)) - as_type<uint>(16));
                    int _e96 = sumi;
                    uint _e99 = j;
                    int _e101 = q_i8_((yb_2 + 2u) + _e99, q8_, _buffer_sizes);
                    uint _e106 = j;
                    int _e110 = q_i8_(((yb_2 + 2u) + _e106) + 16u, q8_, _buffer_sizes);
                    sumi = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(_e96) + as_type<uint>(as_type<int>(as_type<uint>(v0_) * as_type<uint>(_e101))))) + as_type<uint>(as_type<int>(as_type<uint>(v1_) * as_type<uint>(_e110))));
                }
            }
            float _e116 = sumf_2;
            int _e117 = sumi;
            sumf_2 = _e116 + ((static_cast<float>(_e117) * _e37) * _e38);
        }
    }
    float _e127 = sumf_2;
    out[idx_2] = _e127;
    return;
}


struct matmul_q8_0_q8_Input {
};
kernel void matmul_q8_0_q8_(
  metal::uint3 gid_3 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf_3 = 0.0;
    uint bi_3 = 0u;
    int sumi_1 = {};
    uint j_1 = {};
    uint batch_3 = params[0];
    uint nrows_3 = params[1];
    uint ncols_3 = params[2];
    uint idx_3 = gid_3.x;
    if (idx_3 >= (batch_3 * nrows_3)) {
        return;
    }
    uint t_3 = naga_div(idx_3, nrows_3);
    uint row_3 = naga_mod(idx_3, nrows_3);
    uint blocks_3 = naga_div(ncols_3, 32u);
    uint row_base_3 = (row_3 * blocks_3) * 34u;
    uint qrow_3 = (t_3 * blocks_3) * 34u;
    uint2 loop_bound_10 = uint2(4294967295u);
    bool loop_init_9 = true;
    while(true) {
        if (metal::all(loop_bound_10 == uint2(0u))) { break; }
        loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
        if (!loop_init_9) {
            uint _e68 = bi_3;
            bi_3 = _e68 + 1u;
        }
        loop_init_9 = false;
        uint _e27 = bi_3;
        if (_e27 < blocks_3) {
        } else {
            break;
        }
        {
            uint _e29 = bi_3;
            uint b_6 = row_base_3 + (_e29 * 34u);
            uint _e33 = bi_3;
            uint yb_3 = qrow_3 + (_e33 * 34u);
            float _e37 = w_f16_(b_6, weights, _buffer_sizes);
            float _e38 = q_f16_(yb_3, q8_, _buffer_sizes);
            sumi_1 = 0;
            j_1 = 0u;
            uint2 loop_bound_11 = uint2(4294967295u);
            bool loop_init_10 = true;
            while(true) {
                if (metal::all(loop_bound_11 == uint2(0u))) { break; }
                loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
                if (!loop_init_10) {
                    uint _e59 = j_1;
                    j_1 = _e59 + 1u;
                }
                loop_init_10 = false;
                uint _e43 = j_1;
                if (_e43 < 32u) {
                } else {
                    break;
                }
                {
                    int _e46 = sumi_1;
                    uint _e49 = j_1;
                    int _e51 = w_i8_((b_6 + 2u) + _e49, weights, _buffer_sizes);
                    uint _e54 = j_1;
                    int _e56 = q_i8_((yb_3 + 2u) + _e54, q8_, _buffer_sizes);
                    sumi_1 = as_type<int>(as_type<uint>(_e46) + as_type<uint>(as_type<int>(as_type<uint>(_e51) * as_type<uint>(_e56))));
                }
            }
            float _e62 = sumf_3;
            int _e63 = sumi_1;
            sumf_3 = _e62 + ((static_cast<float>(_e63) * _e37) * _e38);
        }
    }
    float _e73 = sumf_3;
    out[idx_3] = _e73;
    return;
}


struct matmul_tq1_0_q8_Input {
};
kernel void matmul_tq1_0_q8_(
  metal::uint3 gid_4 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf_4 = 0.0;
    uint bi_4 = 0u;
    uint n = {};
    int isum = {};
    uint m = {};
    uint n_1 = {};
    int isum_1 = {};
    uint m_1 = {};
    int isum_2 = {};
    uint n_2 = {};
    uint j_2 = {};
    uint batch_4 = params[0];
    uint nrows_4 = params[1];
    uint ncols_4 = params[2];
    uint idx_4 = gid_4.x;
    if (idx_4 >= (batch_4 * nrows_4)) {
        return;
    }
    uint t_4 = naga_div(idx_4, nrows_4);
    uint row_4 = naga_mod(idx_4, nrows_4);
    uint blocks_4 = naga_div(ncols_4, 256u);
    uint nb0_ = naga_div(ncols_4, 32u);
    uint row_base_4 = (row_4 * blocks_4) * 54u;
    uint qrow_4 = (t_4 * nb0_) * 34u;
    uint2 loop_bound_12 = uint2(4294967295u);
    bool loop_init_11 = true;
    while(true) {
        if (metal::all(loop_bound_12 == uint2(0u))) { break; }
        loop_bound_12 -= uint2(loop_bound_12.y == 0u, 1u);
        if (!loop_init_11) {
            uint _e226 = bi_4;
            bi_4 = _e226 + 1u;
        }
        loop_init_11 = false;
        uint _e29 = bi_4;
        if (_e29 < blocks_4) {
        } else {
            break;
        }
        {
            uint _e31 = bi_4;
            uint b_7 = row_base_4 + (_e31 * 54u);
            float _e37 = w_f16_(b_7 + 52u, weights, _buffer_sizes);
            uint _e38 = bi_4;
            uint base_blk = _e38 * 8u;
            n = 0u;
            uint2 loop_bound_13 = uint2(4294967295u);
            bool loop_init_12 = true;
            while(true) {
                if (metal::all(loop_bound_13 == uint2(0u))) { break; }
                loop_bound_13 -= uint2(loop_bound_13.y == 0u, 1u);
                if (!loop_init_12) {
                    uint _e93 = n;
                    n = _e93 + 1u;
                }
                loop_init_12 = false;
                uint _e43 = n;
                if (_e43 < 5u) {
                } else {
                    break;
                }
                {
                    uint _e46 = n;
                    uint _e47 = pow3_(_e46);
                    uint _e48 = n;
                    uint yb_4 = qrow_4 + ((base_blk + _e48) * 34u);
                    float _e53 = q_f16_(yb_4, q8_, _buffer_sizes);
                    isum = 0;
                    m = 0u;
                    uint2 loop_bound_14 = uint2(4294967295u);
                    bool loop_init_13 = true;
                    while(true) {
                        if (metal::all(loop_bound_14 == uint2(0u))) { break; }
                        loop_bound_14 -= uint2(loop_bound_14.y == 0u, 1u);
                        if (!loop_init_13) {
                            uint _e84 = m;
                            m = _e84 + 1u;
                        }
                        loop_init_13 = false;
                        uint _e58 = m;
                        if (_e58 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e61 = m;
                            uint _e63 = wbyte(b_7 + _e61, weights, _buffer_sizes);
                            uint q = (_e63 * _e47) & 255u;
                            uint xi = ((q * 3u) >> 8u) & 255u;
                            int _e73 = isum;
                            uint _e79 = m;
                            int _e81 = q_i8_((yb_4 + 2u) + _e79, q8_, _buffer_sizes);
                            isum = as_type<int>(as_type<uint>(_e73) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(xi)) - as_type<uint>(1))) * as_type<uint>(_e81))));
                        }
                    }
                    float _e87 = sumf_4;
                    int _e89 = isum;
                    sumf_4 = _e87 + ((_e37 * _e53) * static_cast<float>(_e89));
                }
            }
            n_1 = 0u;
            uint2 loop_bound_15 = uint2(4294967295u);
            bool loop_init_14 = true;
            while(true) {
                if (metal::all(loop_bound_15 == uint2(0u))) { break; }
                loop_bound_15 -= uint2(loop_bound_15.y == 0u, 1u);
                if (!loop_init_14) {
                    uint _e160 = n_1;
                    n_1 = _e160 + 1u;
                }
                loop_init_14 = false;
                uint _e98 = n_1;
                if (_e98 < 5u) {
                } else {
                    break;
                }
                {
                    uint _e101 = n_1;
                    uint _e102 = pow3_(_e101);
                    uint _e105 = n_1;
                    uint yb_5 = qrow_4 + (((base_blk + 5u) + naga_div(_e105, 2u)) * 34u);
                    float _e112 = q_f16_(yb_5, q8_, _buffer_sizes);
                    uint _e114 = n_1;
                    uint off_9 = 2u + (naga_mod(_e114, 2u) * 16u);
                    isum_1 = 0;
                    m_1 = 0u;
                    uint2 loop_bound_16 = uint2(4294967295u);
                    bool loop_init_15 = true;
                    while(true) {
                        if (metal::all(loop_bound_16 == uint2(0u))) { break; }
                        loop_bound_16 -= uint2(loop_bound_16.y == 0u, 1u);
                        if (!loop_init_15) {
                            uint _e151 = m_1;
                            m_1 = _e151 + 1u;
                        }
                        loop_init_15 = false;
                        uint _e124 = m_1;
                        if (_e124 < 16u) {
                        } else {
                            break;
                        }
                        {
                            uint _e129 = m_1;
                            uint _e131 = wbyte((b_7 + 32u) + _e129, weights, _buffer_sizes);
                            uint q_1 = (_e131 * _e102) & 255u;
                            uint xi_1 = ((q_1 * 3u) >> 8u) & 255u;
                            int _e141 = isum_1;
                            uint _e146 = m_1;
                            int _e148 = q_i8_((yb_5 + off_9) + _e146, q8_, _buffer_sizes);
                            isum_1 = as_type<int>(as_type<uint>(_e141) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(xi_1)) - as_type<uint>(1))) * as_type<uint>(_e148))));
                        }
                    }
                    float _e154 = sumf_4;
                    int _e156 = isum_1;
                    sumf_4 = _e154 + ((_e37 * _e112) * static_cast<float>(_e156));
                }
            }
            {
                uint yb_6 = qrow_4 + ((base_blk + 7u) * 34u);
                float _e168 = q_f16_(yb_6, q8_, _buffer_sizes);
                isum_2 = 0;
                n_2 = 0u;
                uint2 loop_bound_17 = uint2(4294967295u);
                bool loop_init_16 = true;
                while(true) {
                    if (metal::all(loop_bound_17 == uint2(0u))) { break; }
                    loop_bound_17 -= uint2(loop_bound_17.y == 0u, 1u);
                    if (!loop_init_16) {
                        uint _e217 = n_2;
                        n_2 = _e217 + 1u;
                    }
                    loop_init_16 = false;
                    uint _e173 = n_2;
                    if (_e173 < 4u) {
                    } else {
                        break;
                    }
                    {
                        uint _e176 = n_2;
                        uint _e177 = pow3_(_e176);
                        j_2 = 0u;
                        uint2 loop_bound_18 = uint2(4294967295u);
                        bool loop_init_17 = true;
                        while(true) {
                            if (metal::all(loop_bound_18 == uint2(0u))) { break; }
                            loop_bound_18 -= uint2(loop_bound_18.y == 0u, 1u);
                            if (!loop_init_17) {
                                uint _e214 = j_2;
                                j_2 = _e214 + 1u;
                            }
                            loop_init_17 = false;
                            uint _e180 = j_2;
                            if (_e180 < 4u) {
                            } else {
                                break;
                            }
                            {
                                uint _e185 = j_2;
                                uint _e187 = wbyte((b_7 + 48u) + _e185, weights, _buffer_sizes);
                                uint q_2 = (_e187 * _e177) & 255u;
                                uint xi_2 = ((q_2 * 3u) >> 8u) & 255u;
                                int _e197 = isum_2;
                                uint _e205 = n_2;
                                uint _e209 = j_2;
                                int _e211 = q_i8_((((yb_6 + 2u) + 16u) + (_e205 * 4u)) + _e209, q8_, _buffer_sizes);
                                isum_2 = as_type<int>(as_type<uint>(_e197) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(xi_2)) - as_type<uint>(1))) * as_type<uint>(_e211))));
                            }
                        }
                    }
                }
                float _e220 = sumf_4;
                int _e222 = isum_2;
                sumf_4 = _e220 + ((_e37 * _e168) * static_cast<float>(_e222));
            }
        }
    }
    float _e231 = sumf_4;
    out[idx_4] = _e231;
    return;
}


struct matmul_tq2_0_q8_Input {
};
kernel void matmul_tq2_0_q8_(
  metal::uint3 gid_5 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_1 const& q8_ [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float sumf_5 = 0.0;
    uint bi_5 = 0u;
    uint group = {};
    uint l_2 = {};
    int isum_3 = {};
    uint m_2 = {};
    uint batch_5 = params[0];
    uint nrows_5 = params[1];
    uint ncols_5 = params[2];
    uint idx_5 = gid_5.x;
    if (idx_5 >= (batch_5 * nrows_5)) {
        return;
    }
    uint t_5 = naga_div(idx_5, nrows_5);
    uint row_5 = naga_mod(idx_5, nrows_5);
    uint blocks_5 = naga_div(ncols_5, 256u);
    uint nb0_1 = naga_div(ncols_5, 32u);
    uint row_base_5 = (row_5 * blocks_5) * 66u;
    uint qrow_5 = (t_5 * nb0_1) * 34u;
    uint2 loop_bound_19 = uint2(4294967295u);
    bool loop_init_18 = true;
    while(true) {
        if (metal::all(loop_bound_19 == uint2(0u))) { break; }
        loop_bound_19 -= uint2(loop_bound_19.y == 0u, 1u);
        if (!loop_init_18) {
            uint _e107 = bi_5;
            bi_5 = _e107 + 1u;
        }
        loop_init_18 = false;
        uint _e29 = bi_5;
        if (_e29 < blocks_5) {
        } else {
            break;
        }
        {
            uint _e31 = bi_5;
            uint b_8 = row_base_5 + (_e31 * 66u);
            float _e37 = w_f16_(b_8 + 64u, weights, _buffer_sizes);
            uint _e38 = bi_5;
            uint base_blk_1 = _e38 * 8u;
            group = 0u;
            uint2 loop_bound_20 = uint2(4294967295u);
            bool loop_init_19 = true;
            while(true) {
                if (metal::all(loop_bound_20 == uint2(0u))) { break; }
                loop_bound_20 -= uint2(loop_bound_20.y == 0u, 1u);
                if (!loop_init_19) {
                    uint _e104 = group;
                    group = _e104 + 1u;
                }
                loop_init_19 = false;
                uint _e43 = group;
                if (_e43 < 2u) {
                } else {
                    break;
                }
                {
                    l_2 = 0u;
                    uint2 loop_bound_21 = uint2(4294967295u);
                    bool loop_init_20 = true;
                    while(true) {
                        if (metal::all(loop_bound_21 == uint2(0u))) { break; }
                        loop_bound_21 -= uint2(loop_bound_21.y == 0u, 1u);
                        if (!loop_init_20) {
                            uint _e101 = l_2;
                            l_2 = _e101 + 1u;
                        }
                        loop_init_20 = false;
                        uint _e48 = l_2;
                        if (_e48 < 4u) {
                        } else {
                            break;
                        }
                        {
                            uint _e51 = group;
                            uint _e55 = l_2;
                            uint yb_7 = qrow_5 + (((base_blk_1 + (_e51 * 4u)) + _e55) * 34u);
                            float _e60 = q_f16_(yb_7, q8_, _buffer_sizes);
                            isum_3 = 0;
                            m_2 = 0u;
                            uint2 loop_bound_22 = uint2(4294967295u);
                            bool loop_init_21 = true;
                            while(true) {
                                if (metal::all(loop_bound_22 == uint2(0u))) { break; }
                                loop_bound_22 -= uint2(loop_bound_22.y == 0u, 1u);
                                if (!loop_init_21) {
                                    uint _e92 = m_2;
                                    m_2 = _e92 + 1u;
                                }
                                loop_init_21 = false;
                                uint _e65 = m_2;
                                if (_e65 < 32u) {
                                } else {
                                    break;
                                }
                                {
                                    uint _e68 = group;
                                    uint _e72 = m_2;
                                    uint _e74 = wbyte((b_8 + (_e68 * 32u)) + _e72, weights, _buffer_sizes);
                                    uint _e76 = l_2;
                                    uint code = (_e74 >> (2u * _e76)) & 3u;
                                    int _e81 = isum_3;
                                    uint _e87 = m_2;
                                    int _e89 = q_i8_((yb_7 + 2u) + _e87, q8_, _buffer_sizes);
                                    isum_3 = as_type<int>(as_type<uint>(_e81) + as_type<uint>(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(code)) - as_type<uint>(1))) * as_type<uint>(_e89))));
                                }
                            }
                            float _e95 = sumf_5;
                            int _e97 = isum_3;
                            sumf_5 = _e95 + ((_e37 * _e60) * static_cast<float>(_e97));
                        }
                    }
                }
            }
        }
    }
    float _e112 = sumf_5;
    out[idx_5] = _e112;
    return;
}
