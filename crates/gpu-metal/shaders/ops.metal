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

typedef float type_1[1];
// Fixed-size params binding avoids Apple clang -Warray-bounds on naga's runtime-sized array[1] lowering.
typedef uint params_t[16];
struct type_4 {
    float inner[64];
};
struct type_5 {
    float inner[4];
};

struct rmsnormInput {
};
kernel void rmsnorm(
  metal::uint3 lid [[thread_position_in_threadgroup]]
, uint __local_invocation_index [[thread_index_in_threadgroup]]
, device type_1 const& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, threadgroup type_5& sh
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        sh = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float t = 0.0;
    uint i = 0u;
    uint i_1 = {};
    uint ld = lid.x;
    uint n = params[0];
    uint _e7 = params[1];
    float eps = as_type<float>(_e7);
    if (ld == 0u) {
        uint2 loop_bound = uint2(4294967295u);
        bool loop_init = true;
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            if (!loop_init) {
                uint _e24 = i;
                i = _e24 + 1u;
            }
            loop_init = false;
            uint _e15 = i;
            if (_e15 < n) {
            } else {
                break;
            }
            {
                uint _e18 = i;
                float v = a[_e18];
                float _e21 = t;
                t = _e21 + (v * v);
            }
        }
        float _e29 = t;
        sh.inner[0] = 1.0 / metal::sqrt((_e29 / static_cast<float>(n)) + eps);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv = sh.inner[0];
    i_1 = ld;
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e55 = i_1;
            i_1 = _e55 + 64u;
        }
        loop_init_1 = false;
        uint _e40 = i_1;
        if (_e40 < n) {
        } else {
            break;
        }
        {
            uint _e43 = i_1;
            uint _e46 = i_1;
            float _e48 = a[_e46];
            uint _e51 = i_1;
            float _e53 = b[_e51];
            c[_e43] = (_e48 * inv) * _e53;
        }
    }
    return;
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct ropeInput {
};
kernel void rope(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1 const& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint ia = {};
    uint ib = {};
    uint n_tokens = params[0];
    uint n_heads = params[1];
    uint head_dim = params[2];
    uint rope_dim = params[3];
    uint rope_layout = params[4];
    uint half_ = naga_div(rope_dim, 2u);
    uint idx = gid.x;
    uint per_token = n_heads * half_;
    if (idx >= (n_tokens * per_token)) {
        return;
    }
    uint t_4 = naga_div(idx, per_token);
    uint rem = naga_mod(idx, per_token);
    uint j = naga_mod(rem, half_);
    uint h = naga_div(rem, half_);
    uint base = ((t_4 * n_heads) + h) * head_dim;
    ia = base + j;
    ib = (base + half_) + j;
    if (rope_layout == 0u) {
        ia = base + (2u * j);
        ib = (base + (2u * j)) + 1u;
    }
    uint _e45 = ia;
    float va = a[_e45];
    uint _e49 = ib;
    float vb = a[_e49];
    float cv = b[(t_4 * half_) + j];
    float sv = c[(t_4 * half_) + j];
    uint _e63 = ia;
    a[_e63] = (va * cv) - (vb * sv);
    uint _e69 = ib;
    a[_e69] = (va * sv) + (vb * cv);
    return;
}


struct rmsnorm_rowsInput {
};
kernel void rmsnorm_rows(
  metal::uint3 wid [[threadgroup_position_in_grid]]
, metal::uint3 lid_1 [[thread_position_in_threadgroup]]
, uint __local_invocation_index [[thread_index_in_threadgroup]]
, device type_1 const& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, threadgroup type_5& sh
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        sh = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float t_1 = 0.0;
    uint i_2 = 0u;
    uint i_3 = {};
    uint row = wid.x;
    uint rows = params[0];
    uint n_1 = params[1];
    uint _e11 = params[2];
    float eps_1 = as_type<float>(_e11);
    if (row >= rows) {
        return;
    }
    uint ld_1 = lid_1.x;
    uint base_1 = row * n_1;
    if (ld_1 == 0u) {
        uint2 loop_bound_2 = uint2(4294967295u);
        bool loop_init_2 = true;
        while(true) {
            if (metal::all(loop_bound_2 == uint2(0u))) { break; }
            loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
            if (!loop_init_2) {
                uint _e32 = i_2;
                i_2 = _e32 + 1u;
            }
            loop_init_2 = false;
            uint _e22 = i_2;
            if (_e22 < n_1) {
            } else {
                break;
            }
            {
                uint _e25 = i_2;
                float v_1 = a[base_1 + _e25];
                float _e29 = t_1;
                t_1 = _e29 + (v_1 * v_1);
            }
        }
        float _e37 = t_1;
        sh.inner[0] = 1.0 / metal::sqrt((_e37 / static_cast<float>(n_1)) + eps_1);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float inv_1 = sh.inner[0];
    i_3 = ld_1;
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            uint _e65 = i_3;
            i_3 = _e65 + 64u;
        }
        loop_init_3 = false;
        uint _e48 = i_3;
        if (_e48 < n_1) {
        } else {
            break;
        }
        {
            uint _e51 = i_3;
            uint _e55 = i_3;
            float _e58 = a[base_1 + _e55];
            uint _e61 = i_3;
            float _e63 = b[_e61];
            c[base_1 + _e51] = (_e58 * inv_1) * _e63;
        }
    }
    return;
}


struct bias_addInput {
};
kernel void bias_add(
  metal::uint3 gid_1 [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint batch = params[0];
    uint nrows = params[1];
    uint idx_1 = gid_1.x;
    if (idx_1 >= (batch * nrows)) {
        return;
    }
    uint row_1 = naga_mod(idx_1, nrows);
    float _e15 = a[idx_1];
    float _e18 = b[row_1];
    a[idx_1] = _e15 + _e18;
    return;
}


struct swigluInput {
};
kernel void swiglu(
  metal::uint3 gid_2 [[thread_position_in_grid]]
, device type_1 const& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_2 = params[0];
    uint idx_2 = gid_2.x;
    if (idx_2 >= n_2) {
        return;
    }
    float x = a[idx_2];
    float y = b[idx_2];
    float ax = metal::abs(x);
    float e = metal::exp(-(ax));
    float sig = (x >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
    c[idx_2] = (x * sig) * y;
    return;
}


struct softmaxInput {
};
kernel void softmax(
  metal::uint3 lid_2 [[thread_position_in_threadgroup]]
, uint __local_invocation_index [[thread_index_in_threadgroup]]
, device type_1& a [[buffer(0)]]
, device params_t const& params [[buffer(7)]]
, threadgroup type_4& red
, threadgroup type_5& sh
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        red = {};
        sh = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float local_max = -340282300000000000000000000000000000000.0;
    uint i_4 = {};
    float m = -340282300000000000000000000000000000000.0;
    uint i_5 = 0u;
    float local_sum = 0.0;
    uint i_6 = {};
    float t_2 = 0.0;
    uint i_7 = 0u;
    uint i_8 = {};
    uint ld_2 = lid_2.x;
    uint n_3 = params[0];
    i_4 = ld_2;
    uint2 loop_bound_4 = uint2(4294967295u);
    bool loop_init_4 = true;
    while(true) {
        if (metal::all(loop_bound_4 == uint2(0u))) { break; }
        loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
        if (!loop_init_4) {
            uint _e16 = i_4;
            i_4 = _e16 + 64u;
        }
        loop_init_4 = false;
        uint _e8 = i_4;
        if (_e8 < n_3) {
        } else {
            break;
        }
        {
            float _e10 = local_max;
            uint _e12 = i_4;
            float _e14 = a[_e12];
            local_max = metal::max(_e10, _e14);
        }
    }
    float _e21 = local_max;
    red.inner[ld_2] = _e21;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_2 == 0u) {
        uint2 loop_bound_5 = uint2(4294967295u);
        bool loop_init_5 = true;
        while(true) {
            if (metal::all(loop_bound_5 == uint2(0u))) { break; }
            loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
            if (!loop_init_5) {
                uint _e37 = i_5;
                i_5 = _e37 + 1u;
            }
            loop_init_5 = false;
            uint _e28 = i_5;
            if (_e28 < 64u) {
            } else {
                break;
            }
            {
                float _e31 = m;
                uint _e33 = i_5;
                float _e35 = red.inner[_e33];
                m = metal::max(_e31, _e35);
            }
        }
        float _e42 = m;
        sh.inner[0] = _e42;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float m_1 = sh.inner[0];
    i_6 = ld_2;
    uint2 loop_bound_6 = uint2(4294967295u);
    bool loop_init_6 = true;
    while(true) {
        if (metal::all(loop_bound_6 == uint2(0u))) { break; }
        loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
        if (!loop_init_6) {
            uint _e62 = i_6;
            i_6 = _e62 + 64u;
        }
        loop_init_6 = false;
        uint _e49 = i_6;
        if (_e49 < n_3) {
        } else {
            break;
        }
        {
            uint _e52 = i_6;
            float _e54 = a[_e52];
            float e_1 = metal::exp(_e54 - m_1);
            uint _e58 = i_6;
            a[_e58] = e_1;
            float _e60 = local_sum;
            local_sum = _e60 + e_1;
        }
    }
    float _e67 = local_sum;
    red.inner[ld_2] = _e67;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_2 == 0u) {
        uint2 loop_bound_7 = uint2(4294967295u);
        bool loop_init_7 = true;
        while(true) {
            if (metal::all(loop_bound_7 == uint2(0u))) { break; }
            loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
            if (!loop_init_7) {
                uint _e83 = i_7;
                i_7 = _e83 + 1u;
            }
            loop_init_7 = false;
            uint _e74 = i_7;
            if (_e74 < 64u) {
            } else {
                break;
            }
            {
                float _e77 = t_2;
                uint _e79 = i_7;
                float _e81 = red.inner[_e79];
                t_2 = _e77 + _e81;
            }
        }
        float _e88 = t_2;
        sh.inner[1] = _e88;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float _e91 = sh.inner[1];
    float inv_2 = 1.0 / _e91;
    i_8 = ld_2;
    uint2 loop_bound_8 = uint2(4294967295u);
    bool loop_init_8 = true;
    while(true) {
        if (metal::all(loop_bound_8 == uint2(0u))) { break; }
        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
        if (!loop_init_8) {
            uint _e105 = i_8;
            i_8 = _e105 + 64u;
        }
        loop_init_8 = false;
        uint _e95 = i_8;
        if (_e95 < n_3) {
        } else {
            break;
        }
        {
            uint _e98 = i_8;
            uint _e101 = i_8;
            float _e103 = a[_e101];
            a[_e98] = _e103 * inv_2;
        }
    }
    return;
}


struct add_residualInput {
};
kernel void add_residual(
  metal::uint3 gid_3 [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_4 = params[0];
    uint idx_3 = gid_3.x;
    if (idx_3 >= n_4) {
        return;
    }
    float _e10 = a[idx_3];
    float _e13 = b[idx_3];
    a[idx_3] = _e10 + _e13;
    return;
}


struct axpyInput {
};
kernel void axpy(
  metal::uint3 gid_4 [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_5 = params[0];
    uint _e6 = params[1];
    float alpha = as_type<float>(_e6);
    uint idx_4 = gid_4.x;
    if (idx_4 >= n_5) {
        return;
    }
    float _e14 = a[idx_4];
    float _e17 = b[idx_4];
    a[idx_4] = _e14 + (alpha * _e17);
    return;
}


struct dotInput {
};
kernel void dot(
  metal::uint3 lid_3 [[thread_position_in_threadgroup]]
, uint __local_invocation_index [[thread_index_in_threadgroup]]
, device type_1 const& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, threadgroup type_4& red
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        red = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float s = 0.0;
    uint i_9 = {};
    float t_3 = 0.0;
    uint i_10 = 0u;
    uint ld_3 = lid_3.x;
    uint n_6 = params[0];
    i_9 = ld_3;
    uint2 loop_bound_9 = uint2(4294967295u);
    bool loop_init_9 = true;
    while(true) {
        if (metal::all(loop_bound_9 == uint2(0u))) { break; }
        loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
        if (!loop_init_9) {
            uint _e21 = i_9;
            i_9 = _e21 + 64u;
        }
        loop_init_9 = false;
        uint _e8 = i_9;
        if (_e8 < n_6) {
        } else {
            break;
        }
        {
            float _e10 = s;
            uint _e12 = i_9;
            float _e14 = a[_e12];
            uint _e16 = i_9;
            float _e18 = b[_e16];
            s = _e10 + (_e14 * _e18);
        }
    }
    float _e26 = s;
    red.inner[ld_3] = _e26;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_3 == 0u) {
        uint2 loop_bound_10 = uint2(4294967295u);
        bool loop_init_10 = true;
        while(true) {
            if (metal::all(loop_bound_10 == uint2(0u))) { break; }
            loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
            if (!loop_init_10) {
                uint _e42 = i_10;
                i_10 = _e42 + 1u;
            }
            loop_init_10 = false;
            uint _e33 = i_10;
            if (_e33 < 64u) {
            } else {
                break;
            }
            {
                float _e36 = t_3;
                uint _e38 = i_10;
                float _e40 = red.inner[_e38];
                t_3 = _e36 + _e40;
            }
        }
        float _e47 = t_3;
        c[0] = _e47;
        return;
    } else {
        return;
    }
}
