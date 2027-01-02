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

uint byte_at(
    uint off,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = weights[off >> 2u];
    return (_e5 >> ((off & 3u) * 8u)) & 255u;
}

uint u16_at(
    uint off_1,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(off_1, weights, _buffer_sizes);
    uint _e4 = byte_at(off_1 + 1u, weights, _buffer_sizes);
    return _e1 | (_e4 << 8u);
}

float f16_at(
    uint off_2,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint m_3 = {};
    uint ex = 113u;
    uint _e1 = u16_at(off_2, weights, _buffer_sizes);
    uint e = (_e1 >> 10u) & 31u;
    uint sign = (_e1 & 32768u) << 16u;
    if (e == 0u) {
        if ((_e1 & 1023u) == 0u) {
            return as_type<float>(sign);
        }
        m_3 = _e1 & 1023u;
        uint2 loop_bound = uint2(4294967295u);
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            uint _e22 = m_3;
            if ((_e22 & 1024u) != 0u) {
                break;
            }
            uint _e27 = m_3;
            m_3 = _e27 << 1u;
            uint _e30 = ex;
            ex = _e30 - 1u;
        }
        uint _e33 = m_3;
        m_3 = _e33 & 1023u;
        uint _e36 = ex;
        uint _e40 = m_3;
        return as_type<float>((sign | (_e36 << 23u)) | (_e40 << 13u));
    }
    if (e == 31u) {
        return as_type<float>((sign | 2139095040u) | ((_e1 & 1023u) << 13u));
    }
    return as_type<float>((sign | ((e + 112u) << 23u)) | ((_e1 & 1023u) << 13u));
}

int i8_at(
    uint off_3,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(off_3, weights, _buffer_sizes);
    int b = static_cast<int>(_e1);
    if (b >= 128) {
        return as_type<int>(as_type<uint>(b) - as_type<uint>(256));
    }
    return b;
}

metal::uint2 get_scale_min_k4_(
    uint j_1,
    uint base,
    device type_1 const& weights,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (j_1 < 4u) {
        uint _e5 = byte_at(base + j_1, weights, _buffer_sizes);
        uint _e11 = byte_at((base + j_1) + 4u, weights, _buffer_sizes);
        return metal::uint2(_e5 & 63u, _e11 & 63u);
    }
    uint _e18 = byte_at((base + j_1) + 4u, weights, _buffer_sizes);
    uint _e24 = byte_at((base + j_1) - 4u, weights, _buffer_sizes);
    uint a = (_e18 & 15u) | ((_e24 >> 6u) << 4u);
    uint _e33 = byte_at((base + j_1) + 4u, weights, _buffer_sizes);
    uint _e37 = byte_at(base + j_1, weights, _buffer_sizes);
    uint b_1 = (_e33 >> 4u) | ((_e37 >> 6u) << 4u);
    return metal::uint2(a, b_1);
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


struct matmul_f32_Input {
};
kernel void matmul_f32_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc = 0.0;
    uint c = 0u;
    uint batch = params[0];
    uint nrows = params[1];
    uint ncols = params[2];
    uint idx = gid.x;
    if (idx >= (batch * nrows)) {
        return;
    }
    uint t = naga_div(idx, nrows);
    uint row = naga_mod(idx, nrows);
    uint w_base = row * ncols;
    uint x_base = t * ncols;
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init) {
            uint _e37 = c;
            c = _e37 + 1u;
        }
        loop_init = false;
        uint _e21 = c;
        if (_e21 < ncols) {
        } else {
            break;
        }
        {
            float _e23 = acc;
            uint _e25 = c;
            uint _e28 = weights[w_base + _e25];
            uint _e31 = c;
            float _e34 = xs[x_base + _e31];
            acc = _e23 + (as_type<float>(_e28) * _e34);
        }
    }
    float _e42 = acc;
    out[idx] = _e42;
    return;
}


struct matmul_f16_Input {
};
kernel void matmul_f16_(
  metal::uint3 gid_1 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_1 = 0.0;
    uint c_1 = 0u;
    uint batch_1 = params[0];
    uint nrows_1 = params[1];
    uint ncols_1 = params[2];
    uint idx_1 = gid_1.x;
    if (idx_1 >= (batch_1 * nrows_1)) {
        return;
    }
    uint t_1 = naga_div(idx_1, nrows_1);
    uint row_1 = naga_mod(idx_1, nrows_1);
    uint w_base_1 = (row_1 * ncols_1) * 2u;
    uint x_base_1 = t_1 * ncols_1;
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e38 = c_1;
            c_1 = _e38 + 1u;
        }
        loop_init_1 = false;
        uint _e23 = c_1;
        if (_e23 < ncols_1) {
        } else {
            break;
        }
        {
            float _e25 = acc_1;
            uint _e26 = c_1;
            float _e30 = f16_at(w_base_1 + (_e26 * 2u), weights, _buffer_sizes);
            uint _e32 = c_1;
            float _e35 = xs[x_base_1 + _e32];
            acc_1 = _e25 + (_e30 * _e35);
        }
    }
    float _e43 = acc_1;
    out[idx_1] = _e43;
    return;
}


struct matmul_q4_kInput {
};
kernel void matmul_q4_k(
  metal::uint3 gid_2 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_2 = 0.0;
    uint bi = 0u;
    uint chunk = {};
    uint l = {};
    uint batch_2 = params[0];
    uint nrows_2 = params[1];
    uint ncols_2 = params[2];
    uint idx_2 = gid_2.x;
    if (idx_2 >= (batch_2 * nrows_2)) {
        return;
    }
    uint t_2 = naga_div(idx_2, nrows_2);
    uint row_2 = naga_mod(idx_2, nrows_2);
    uint blocks = naga_div(ncols_2, 256u);
    uint row_base = (row_2 * blocks) * 144u;
    uint x_base_2 = t_2 * ncols_2;
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e127 = bi;
            bi = _e127 + 1u;
        }
        loop_init_2 = false;
        uint _e25 = bi;
        if (_e25 < blocks) {
        } else {
            break;
        }
        {
            uint _e27 = bi;
            uint b_2 = row_base + (_e27 * 144u);
            float _e31 = f16_at(b_2, weights, _buffer_sizes);
            float _e34 = f16_at(b_2 + 2u, weights, _buffer_sizes);
            uint _e35 = bi;
            uint obase = _e35 * 256u;
            chunk = 0u;
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e124 = chunk;
                    chunk = _e124 + 1u;
                }
                loop_init_3 = false;
                uint _e40 = chunk;
                if (_e40 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e44 = chunk;
                    metal::uint2 _e48 = get_scale_min_k4_(2u * _e44, b_2 + 4u, weights, _buffer_sizes);
                    uint _e50 = chunk;
                    metal::uint2 _e56 = get_scale_min_k4_((2u * _e50) + 1u, b_2 + 4u, weights, _buffer_sizes);
                    float d1_ = _e31 * static_cast<float>(_e48.x);
                    float m1_ = _e34 * static_cast<float>(_e48.y);
                    float d2_ = _e31 * static_cast<float>(_e56.x);
                    float m2_ = _e34 * static_cast<float>(_e56.y);
                    uint _e71 = chunk;
                    uint qbase = (b_2 + 16u) + (_e71 * 32u);
                    l = 0u;
                    uint2 loop_bound_5 = uint2(4294967295u);
                    bool loop_init_4 = true;
                    while(true) {
                        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
                        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
                        if (!loop_init_4) {
                            uint _e121 = l;
                            l = _e121 + 1u;
                        }
                        loop_init_4 = false;
                        uint _e77 = l;
                        if (_e77 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e80 = l;
                            uint _e82 = byte_at(qbase + _e80, weights, _buffer_sizes);
                            float v0_ = (d1_ * static_cast<float>(_e82 & 15u)) - m1_;
                            float v1_ = (d2_ * static_cast<float>(_e82 >> 4u)) - m2_;
                            float _e93 = acc_2;
                            uint _e96 = chunk;
                            uint _e100 = l;
                            float _e103 = xs[((x_base_2 + obase) + (_e96 * 64u)) + _e100];
                            acc_2 = _e93 + (v0_ * _e103);
                            float _e106 = acc_2;
                            uint _e109 = chunk;
                            uint _e115 = l;
                            float _e118 = xs[(((x_base_2 + obase) + (_e109 * 64u)) + 32u) + _e115];
                            acc_2 = _e106 + (v1_ * _e118);
                        }
                    }
                }
            }
        }
    }
    float _e132 = acc_2;
    out[idx_2] = _e132;
    return;
}


struct matmul_q6_kInput {
};
kernel void matmul_q6_k(
  metal::uint3 gid_3 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_3 = 0.0;
    uint bi_1 = 0u;
    uint half_ = {};
    uint l_1 = {};
    uint batch_3 = params[0];
    uint nrows_3 = params[1];
    uint ncols_3 = params[2];
    uint idx_3 = gid_3.x;
    if (idx_3 >= (batch_3 * nrows_3)) {
        return;
    }
    uint t_3 = naga_div(idx_3, nrows_3);
    uint row_3 = naga_mod(idx_3, nrows_3);
    uint blocks_1 = naga_div(ncols_3, 256u);
    uint row_base_1 = (row_3 * blocks_1) * 210u;
    uint x_base_3 = t_3 * ncols_3;
    uint2 loop_bound_6 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_6 == uint2(0u))) { break; }
        loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
        if (!loop_init_5) {
            uint _e214 = bi_1;
            bi_1 = _e214 + 1u;
        }
        loop_init_5 = false;
        uint _e25 = bi_1;
        if (_e25 < blocks_1) {
        } else {
            break;
        }
        {
            uint _e27 = bi_1;
            uint b_3 = row_base_1 + (_e27 * 210u);
            float _e33 = f16_at(b_3 + 208u, weights, _buffer_sizes);
            uint _e34 = bi_1;
            uint obase_1 = _e34 * 256u;
            half_ = 0u;
            uint2 loop_bound_7 = uint2(4294967295u);
            bool loop_init_6 = true;
            while(true) {
                if (metal::all(loop_bound_7 == uint2(0u))) { break; }
                loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
                if (!loop_init_6) {
                    uint _e211 = half_;
                    half_ = _e211 + 1u;
                }
                loop_init_6 = false;
                uint _e39 = half_;
                if (_e39 < 2u) {
                } else {
                    break;
                }
                {
                    uint _e42 = half_;
                    uint ql_base = b_3 + (_e42 * 64u);
                    uint _e48 = half_;
                    uint qh_base = (b_3 + 128u) + (_e48 * 32u);
                    l_1 = 0u;
                    uint2 loop_bound_8 = uint2(4294967295u);
                    bool loop_init_7 = true;
                    while(true) {
                        if (metal::all(loop_bound_8 == uint2(0u))) { break; }
                        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
                        if (!loop_init_7) {
                            uint _e208 = l_1;
                            l_1 = _e208 + 1u;
                        }
                        loop_init_7 = false;
                        uint _e54 = l_1;
                        if (_e54 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e57 = l_1;
                            uint _e59 = byte_at(ql_base + _e57, weights, _buffer_sizes);
                            uint _e62 = l_1;
                            uint _e64 = byte_at((ql_base + 32u) + _e62, weights, _buffer_sizes);
                            uint _e65 = l_1;
                            uint _e67 = byte_at(qh_base + _e65, weights, _buffer_sizes);
                            int q1_ = as_type<int>(as_type<uint>(static_cast<int>((_e59 & 15u) | ((_e67 & 3u) << 4u))) - as_type<uint>(32));
                            int q2_ = as_type<int>(as_type<uint>(static_cast<int>((_e64 & 15u) | (((_e67 >> 2u) & 3u) << 4u))) - as_type<uint>(32));
                            int q3_ = as_type<int>(as_type<uint>(static_cast<int>((_e59 >> 4u) | (((_e67 >> 4u) & 3u) << 4u))) - as_type<uint>(32));
                            int q4_ = as_type<int>(as_type<uint>(static_cast<int>((_e64 >> 4u) | (((_e67 >> 6u) & 3u) << 4u))) - as_type<uint>(32));
                            uint _e116 = half_;
                            uint sb = (b_3 + 192u) + (_e116 * 8u);
                            uint _e120 = half_;
                            uint p = obase_1 + (_e120 * 128u);
                            uint _e124 = l_1;
                            int _e128 = i8_at(sb + naga_div(_e124, 16u), weights, _buffer_sizes);
                            float s1_ = static_cast<float>(_e128);
                            uint _e132 = l_1;
                            int _e136 = i8_at((sb + 2u) + naga_div(_e132, 16u), weights, _buffer_sizes);
                            float s2_ = static_cast<float>(_e136);
                            uint _e140 = l_1;
                            int _e144 = i8_at((sb + 4u) + naga_div(_e140, 16u), weights, _buffer_sizes);
                            float s3_ = static_cast<float>(_e144);
                            uint _e148 = l_1;
                            int _e152 = i8_at((sb + 6u) + naga_div(_e148, 16u), weights, _buffer_sizes);
                            float s4_ = static_cast<float>(_e152);
                            float _e154 = acc_3;
                            uint _e160 = l_1;
                            float _e163 = xs[(x_base_3 + p) + _e160];
                            acc_3 = _e154 + (((_e33 * s1_) * static_cast<float>(q1_)) * _e163);
                            float _e166 = acc_3;
                            uint _e174 = l_1;
                            float _e177 = xs[((x_base_3 + p) + 32u) + _e174];
                            acc_3 = _e166 + (((_e33 * s2_) * static_cast<float>(q2_)) * _e177);
                            float _e180 = acc_3;
                            uint _e188 = l_1;
                            float _e191 = xs[((x_base_3 + p) + 64u) + _e188];
                            acc_3 = _e180 + (((_e33 * s3_) * static_cast<float>(q3_)) * _e191);
                            float _e194 = acc_3;
                            uint _e202 = l_1;
                            float _e205 = xs[((x_base_3 + p) + 96u) + _e202];
                            acc_3 = _e194 + (((_e33 * s4_) * static_cast<float>(q4_)) * _e205);
                        }
                    }
                }
            }
        }
    }
    float _e219 = acc_3;
    out[idx_3] = _e219;
    return;
}


struct matmul_q8_0_Input {
};
kernel void matmul_q8_0_(
  metal::uint3 gid_4 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_4 = 0.0;
    uint bi_2 = 0u;
    uint l_2 = {};
    uint batch_4 = params[0];
    uint nrows_4 = params[1];
    uint ncols_4 = params[2];
    uint idx_4 = gid_4.x;
    if (idx_4 >= (batch_4 * nrows_4)) {
        return;
    }
    uint t_4 = naga_div(idx_4, nrows_4);
    uint row_4 = naga_mod(idx_4, nrows_4);
    uint blocks_2 = naga_div(ncols_4, 32u);
    uint row_base_2 = (row_4 * blocks_2) * 34u;
    uint x_base_4 = t_4 * ncols_4;
    uint2 loop_bound_9 = uint2(4294967295u);
    bool loop_init_8 = true;
    while(true) {
        if (metal::all(loop_bound_9 == uint2(0u))) { break; }
        loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
        if (!loop_init_8) {
            uint _e59 = bi_2;
            bi_2 = _e59 + 1u;
        }
        loop_init_8 = false;
        uint _e25 = bi_2;
        if (_e25 < blocks_2) {
        } else {
            break;
        }
        {
            uint _e27 = bi_2;
            uint b_4 = row_base_2 + (_e27 * 34u);
            float _e31 = f16_at(b_4, weights, _buffer_sizes);
            uint qb = b_4 + 2u;
            uint _e34 = bi_2;
            uint obase_2 = _e34 * 32u;
            l_2 = 0u;
            uint2 loop_bound_10 = uint2(4294967295u);
            bool loop_init_9 = true;
            while(true) {
                if (metal::all(loop_bound_10 == uint2(0u))) { break; }
                loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
                if (!loop_init_9) {
                    uint _e56 = l_2;
                    l_2 = _e56 + 1u;
                }
                loop_init_9 = false;
                uint _e39 = l_2;
                if (_e39 < 32u) {
                } else {
                    break;
                }
                {
                    float _e42 = acc_4;
                    uint _e43 = l_2;
                    int _e45 = i8_at(qb + _e43, weights, _buffer_sizes);
                    uint _e50 = l_2;
                    float _e53 = xs[(x_base_4 + obase_2) + _e50];
                    acc_4 = _e42 + ((_e31 * static_cast<float>(_e45)) * _e53);
                }
            }
        }
    }
    float _e64 = acc_4;
    out[idx_4] = _e64;
    return;
}


struct matmul_tq1_0_Input {
};
kernel void matmul_tq1_0_(
  metal::uint3 gid_5 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_5 = 0.0;
    uint bi_3 = 0u;
    uint n = {};
    uint m = {};
    uint n_1 = {};
    uint m_1 = {};
    uint n_2 = {};
    uint j = {};
    uint batch_5 = params[0];
    uint nrows_5 = params[1];
    uint ncols_5 = params[2];
    uint idx_5 = gid_5.x;
    if (idx_5 >= (batch_5 * nrows_5)) {
        return;
    }
    uint t_5 = naga_div(idx_5, nrows_5);
    uint row_5 = naga_mod(idx_5, nrows_5);
    uint blocks_3 = naga_div(ncols_5, 256u);
    uint row_base_3 = (row_5 * blocks_3) * 54u;
    uint x_base_5 = t_5 * ncols_5;
    uint2 loop_bound_11 = uint2(4294967295u);
    bool loop_init_10 = true;
    while(true) {
        if (metal::all(loop_bound_11 == uint2(0u))) { break; }
        loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
        if (!loop_init_10) {
            uint _e186 = bi_3;
            bi_3 = _e186 + 1u;
        }
        loop_init_10 = false;
        uint _e25 = bi_3;
        if (_e25 < blocks_3) {
        } else {
            break;
        }
        {
            uint _e27 = bi_3;
            uint b_5 = row_base_3 + (_e27 * 54u);
            float _e33 = f16_at(b_5 + 52u, weights, _buffer_sizes);
            uint _e34 = bi_3;
            uint obase_3 = _e34 * 256u;
            n = 0u;
            uint2 loop_bound_12 = uint2(4294967295u);
            bool loop_init_11 = true;
            while(true) {
                if (metal::all(loop_bound_12 == uint2(0u))) { break; }
                loop_bound_12 -= uint2(loop_bound_12.y == 0u, 1u);
                if (!loop_init_11) {
                    uint _e81 = n;
                    n = _e81 + 1u;
                }
                loop_init_11 = false;
                uint _e39 = n;
                if (_e39 < 5u) {
                } else {
                    break;
                }
                {
                    uint _e42 = n;
                    uint _e43 = pow3_(_e42);
                    m = 0u;
                    uint2 loop_bound_13 = uint2(4294967295u);
                    bool loop_init_12 = true;
                    while(true) {
                        if (metal::all(loop_bound_13 == uint2(0u))) { break; }
                        loop_bound_13 -= uint2(loop_bound_13.y == 0u, 1u);
                        if (!loop_init_12) {
                            uint _e78 = m;
                            m = _e78 + 1u;
                        }
                        loop_init_12 = false;
                        uint _e46 = m;
                        if (_e46 < 32u) {
                        } else {
                            break;
                        }
                        {
                            uint _e49 = m;
                            uint _e51 = byte_at(b_5 + _e49, weights, _buffer_sizes);
                            uint q = (_e51 * _e43) & 255u;
                            uint xi = ((q * 3u) >> 8u) & 255u;
                            float val = _e33 * (static_cast<float>(xi) - 1.0);
                            float _e65 = acc_5;
                            uint _e68 = n;
                            uint _e72 = m;
                            float _e75 = xs[((x_base_5 + obase_3) + (_e68 * 32u)) + _e72];
                            acc_5 = _e65 + (val * _e75);
                        }
                    }
                }
            }
            n_1 = 0u;
            uint2 loop_bound_14 = uint2(4294967295u);
            bool loop_init_13 = true;
            while(true) {
                if (metal::all(loop_bound_14 == uint2(0u))) { break; }
                loop_bound_14 -= uint2(loop_bound_14.y == 0u, 1u);
                if (!loop_init_13) {
                    uint _e132 = n_1;
                    n_1 = _e132 + 1u;
                }
                loop_init_13 = false;
                uint _e86 = n_1;
                if (_e86 < 5u) {
                } else {
                    break;
                }
                {
                    uint _e89 = n_1;
                    uint _e90 = pow3_(_e89);
                    m_1 = 0u;
                    uint2 loop_bound_15 = uint2(4294967295u);
                    bool loop_init_14 = true;
                    while(true) {
                        if (metal::all(loop_bound_15 == uint2(0u))) { break; }
                        loop_bound_15 -= uint2(loop_bound_15.y == 0u, 1u);
                        if (!loop_init_14) {
                            uint _e129 = m_1;
                            m_1 = _e129 + 1u;
                        }
                        loop_init_14 = false;
                        uint _e93 = m_1;
                        if (_e93 < 16u) {
                        } else {
                            break;
                        }
                        {
                            uint _e98 = m_1;
                            uint _e100 = byte_at((b_5 + 32u) + _e98, weights, _buffer_sizes);
                            uint q_1 = (_e100 * _e90) & 255u;
                            uint xi_1 = ((q_1 * 3u) >> 8u) & 255u;
                            float val_1 = _e33 * (static_cast<float>(xi_1) - 1.0);
                            float _e114 = acc_5;
                            uint _e119 = n_1;
                            uint _e123 = m_1;
                            float _e126 = xs[(((x_base_5 + obase_3) + 160u) + (_e119 * 16u)) + _e123];
                            acc_5 = _e114 + (val_1 * _e126);
                        }
                    }
                }
            }
            n_2 = 0u;
            uint2 loop_bound_16 = uint2(4294967295u);
            bool loop_init_15 = true;
            while(true) {
                if (metal::all(loop_bound_16 == uint2(0u))) { break; }
                loop_bound_16 -= uint2(loop_bound_16.y == 0u, 1u);
                if (!loop_init_15) {
                    uint _e183 = n_2;
                    n_2 = _e183 + 1u;
                }
                loop_init_15 = false;
                uint _e137 = n_2;
                if (_e137 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e140 = n_2;
                    uint _e141 = pow3_(_e140);
                    j = 0u;
                    uint2 loop_bound_17 = uint2(4294967295u);
                    bool loop_init_16 = true;
                    while(true) {
                        if (metal::all(loop_bound_17 == uint2(0u))) { break; }
                        loop_bound_17 -= uint2(loop_bound_17.y == 0u, 1u);
                        if (!loop_init_16) {
                            uint _e180 = j;
                            j = _e180 + 1u;
                        }
                        loop_init_16 = false;
                        uint _e144 = j;
                        if (_e144 < 4u) {
                        } else {
                            break;
                        }
                        {
                            uint _e149 = j;
                            uint _e151 = byte_at((b_5 + 48u) + _e149, weights, _buffer_sizes);
                            uint q_2 = (_e151 * _e141) & 255u;
                            uint xi_2 = ((q_2 * 3u) >> 8u) & 255u;
                            float val_2 = _e33 * (static_cast<float>(xi_2) - 1.0);
                            float _e165 = acc_5;
                            uint _e170 = n_2;
                            uint _e174 = j;
                            float _e177 = xs[(((x_base_5 + obase_3) + 240u) + (_e170 * 4u)) + _e174];
                            acc_5 = _e165 + (val_2 * _e177);
                        }
                    }
                }
            }
        }
    }
    float _e191 = acc_5;
    out[idx_5] = _e191;
    return;
}


struct matmul_tq2_0_Input {
};
kernel void matmul_tq2_0_(
  metal::uint3 gid_6 [[thread_position_in_grid]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& xs [[buffer(1)]]
, device type_3& out [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    float acc_6 = 0.0;
    uint bi_4 = 0u;
    uint group = {};
    uint l_3 = {};
    uint m_2 = {};
    uint batch_6 = params[0];
    uint nrows_6 = params[1];
    uint ncols_6 = params[2];
    uint idx_6 = gid_6.x;
    if (idx_6 >= (batch_6 * nrows_6)) {
        return;
    }
    uint t_6 = naga_div(idx_6, nrows_6);
    uint row_6 = naga_mod(idx_6, nrows_6);
    uint blocks_4 = naga_div(ncols_6, 256u);
    uint row_base_4 = (row_6 * blocks_4) * 66u;
    uint x_base_6 = t_6 * ncols_6;
    uint2 loop_bound_18 = uint2(4294967295u);
    bool loop_init_17 = true;
    while(true) {
        if (metal::all(loop_bound_18 == uint2(0u))) { break; }
        loop_bound_18 -= uint2(loop_bound_18.y == 0u, 1u);
        if (!loop_init_17) {
            uint _e95 = bi_4;
            bi_4 = _e95 + 1u;
        }
        loop_init_17 = false;
        uint _e25 = bi_4;
        if (_e25 < blocks_4) {
        } else {
            break;
        }
        {
            uint _e27 = bi_4;
            uint b_6 = row_base_4 + (_e27 * 66u);
            float _e33 = f16_at(b_6 + 64u, weights, _buffer_sizes);
            uint _e34 = bi_4;
            uint obase_4 = _e34 * 256u;
            group = 0u;
            uint2 loop_bound_19 = uint2(4294967295u);
            bool loop_init_18 = true;
            while(true) {
                if (metal::all(loop_bound_19 == uint2(0u))) { break; }
                loop_bound_19 -= uint2(loop_bound_19.y == 0u, 1u);
                if (!loop_init_18) {
                    uint _e92 = group;
                    group = _e92 + 1u;
                }
                loop_init_18 = false;
                uint _e39 = group;
                if (_e39 < 2u) {
                } else {
                    break;
                }
                {
                    l_3 = 0u;
                    uint2 loop_bound_20 = uint2(4294967295u);
                    bool loop_init_19 = true;
                    while(true) {
                        if (metal::all(loop_bound_20 == uint2(0u))) { break; }
                        loop_bound_20 -= uint2(loop_bound_20.y == 0u, 1u);
                        if (!loop_init_19) {
                            uint _e89 = l_3;
                            l_3 = _e89 + 1u;
                        }
                        loop_init_19 = false;
                        uint _e44 = l_3;
                        if (_e44 < 4u) {
                        } else {
                            break;
                        }
                        {
                            m_2 = 0u;
                            uint2 loop_bound_21 = uint2(4294967295u);
                            bool loop_init_20 = true;
                            while(true) {
                                if (metal::all(loop_bound_21 == uint2(0u))) { break; }
                                loop_bound_21 -= uint2(loop_bound_21.y == 0u, 1u);
                                if (!loop_init_20) {
                                    uint _e86 = m_2;
                                    m_2 = _e86 + 1u;
                                }
                                loop_init_20 = false;
                                uint _e49 = m_2;
                                if (_e49 < 32u) {
                                } else {
                                    break;
                                }
                                {
                                    uint _e52 = group;
                                    uint _e56 = m_2;
                                    uint _e58 = byte_at((b_6 + (_e52 * 32u)) + _e56, weights, _buffer_sizes);
                                    uint _e60 = l_3;
                                    uint code = (_e58 >> (2u * _e60)) & 3u;
                                    float val_3 = _e33 * (static_cast<float>(code) - 1.0);
                                    float _e69 = acc_6;
                                    uint _e72 = group;
                                    uint _e76 = l_3;
                                    uint _e80 = m_2;
                                    float _e83 = xs[(((x_base_6 + obase_4) + (_e72 * 128u)) + (_e76 * 32u)) + _e80];
                                    acc_6 = _e69 + (val_3 * _e83);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    float _e100 = acc_6;
    out[idx_6] = _e100;
    return;
}
