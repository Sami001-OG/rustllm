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
typedef uint type_3[1];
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
, threadgroup type_4& red
, threadgroup type_5& sh
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        red = {};
        sh = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float s = 0.0;
    uint i = {};
    float t = 0.0;
    uint i_1 = 0u;
    uint i_2 = {};
    uint ld = lid.x;
    uint n = params[0];
    uint _e7 = params[1];
    float eps = as_type<float>(_e7);
    i = ld;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e21 = i;
            i = _e21 + 64u;
        }
        loop_init = false;
        uint _e12 = i;
        if (_e12 < n) {
        } else {
            break;
        }
        {
            uint _e15 = i;
            float v = a[_e15];
            float _e18 = s;
            s = _e18 + (v * v);
        }
    }
    float _e26 = s;
    red.inner[ld] = _e26;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld == 0u) {
        uint2 loop_bound_1 = uint2(4294967295u);
        bool loop_init_1 = true;
        while(true) {
            if (metal::all(loop_bound_1 == uint2(0u))) { break; }
            loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
            if (!loop_init_1) {
                uint _e42 = i_1;
                i_1 = _e42 + 1u;
            }
            loop_init_1 = false;
            uint _e33 = i_1;
            if (_e33 < 64u) {
            } else {
                break;
            }
            {
                float _e36 = t;
                uint _e38 = i_1;
                float _e40 = red.inner[_e38];
                t = _e36 + _e40;
            }
        }
        float _e47 = t;
        sh.inner[0] = _e47;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float _e50 = sh.inner[0];
    float inv = 1.0 / metal::sqrt((_e50 / static_cast<float>(n)) + eps);
    i_2 = ld;
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e73 = i_2;
            i_2 = _e73 + 64u;
        }
        loop_init_2 = false;
        uint _e58 = i_2;
        if (_e58 < n) {
        } else {
            break;
        }
        {
            uint _e61 = i_2;
            uint _e64 = i_2;
            float _e66 = a[_e64];
            uint _e69 = i_2;
            float _e71 = b[_e69];
            c[_e61] = (_e66 * inv) * _e71;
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
    uint n_heads = params[0];
    uint head_dim = params[1];
    uint rope_dim = params[2];
    uint rope_layout = params[3];
    uint half_ = naga_div(rope_dim, 2u);
    uint idx = gid.x;
    if (idx >= (n_heads * half_)) {
        return;
    }
    uint j = naga_mod(idx, half_);
    uint h = naga_div(idx, half_);
    uint base = h * head_dim;
    ia = base + j;
    ib = (base + half_) + j;
    if (rope_layout == 0u) {
        ia = base + (2u * j);
        ib = (base + (2u * j)) + 1u;
    }
    uint _e37 = ia;
    float va = a[_e37];
    uint _e41 = ib;
    float vb = a[_e41];
    float cv = b[j];
    float sv = c[j];
    uint _e51 = ia;
    a[_e51] = (va * cv) - (vb * sv);
    uint _e57 = ib;
    a[_e57] = (va * sv) + (vb * cv);
    return;
}


struct swigluInput {
};
kernel void swiglu(
  metal::uint3 gid_1 [[thread_position_in_grid]]
, device type_1 const& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device type_1& c [[buffer(2)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_1 = params[0];
    uint idx_1 = gid_1.x;
    if (idx_1 >= n_1) {
        return;
    }
    float x = a[idx_1];
    float y = b[idx_1];
    c[idx_1] = (x / (1.0 + metal::exp(-(x)))) * y;
    return;
}


struct softmaxInput {
};
kernel void softmax(
  metal::uint3 lid_1 [[thread_position_in_threadgroup]]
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
    uint i_3 = {};
    float m = -340282300000000000000000000000000000000.0;
    uint i_4 = 0u;
    float local_sum = 0.0;
    uint i_5 = {};
    float t_1 = 0.0;
    uint i_6 = 0u;
    uint i_7 = {};
    uint ld_1 = lid_1.x;
    uint n_2 = params[0];
    i_3 = ld_1;
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            uint _e16 = i_3;
            i_3 = _e16 + 64u;
        }
        loop_init_3 = false;
        uint _e8 = i_3;
        if (_e8 < n_2) {
        } else {
            break;
        }
        {
            float _e10 = local_max;
            uint _e12 = i_3;
            float _e14 = a[_e12];
            local_max = metal::max(_e10, _e14);
        }
    }
    float _e21 = local_max;
    red.inner[ld_1] = _e21;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_1 == 0u) {
        uint2 loop_bound_4 = uint2(4294967295u);
        bool loop_init_4 = true;
        while(true) {
            if (metal::all(loop_bound_4 == uint2(0u))) { break; }
            loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
            if (!loop_init_4) {
                uint _e37 = i_4;
                i_4 = _e37 + 1u;
            }
            loop_init_4 = false;
            uint _e28 = i_4;
            if (_e28 < 64u) {
            } else {
                break;
            }
            {
                float _e31 = m;
                uint _e33 = i_4;
                float _e35 = red.inner[_e33];
                m = metal::max(_e31, _e35);
            }
        }
        float _e42 = m;
        sh.inner[0] = _e42;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float m_1 = sh.inner[0];
    i_5 = ld_1;
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            uint _e62 = i_5;
            i_5 = _e62 + 64u;
        }
        loop_init_5 = false;
        uint _e49 = i_5;
        if (_e49 < n_2) {
        } else {
            break;
        }
        {
            uint _e52 = i_5;
            float _e54 = a[_e52];
            float e = metal::exp(_e54 - m_1);
            uint _e58 = i_5;
            a[_e58] = e;
            float _e60 = local_sum;
            local_sum = _e60 + e;
        }
    }
    float _e67 = local_sum;
    red.inner[ld_1] = _e67;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_1 == 0u) {
        uint2 loop_bound_6 = uint2(4294967295u);
        bool loop_init_6 = true;
        while(true) {
            if (metal::all(loop_bound_6 == uint2(0u))) { break; }
            loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
            if (!loop_init_6) {
                uint _e83 = i_6;
                i_6 = _e83 + 1u;
            }
            loop_init_6 = false;
            uint _e74 = i_6;
            if (_e74 < 64u) {
            } else {
                break;
            }
            {
                float _e77 = t_1;
                uint _e79 = i_6;
                float _e81 = red.inner[_e79];
                t_1 = _e77 + _e81;
            }
        }
        float _e88 = t_1;
        sh.inner[1] = _e88;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float _e91 = sh.inner[1];
    float inv_1 = 1.0 / _e91;
    i_7 = ld_1;
    uint2 loop_bound_7 = uint2(4294967295u);
    bool loop_init_7 = true;
    while(true) {
        if (metal::all(loop_bound_7 == uint2(0u))) { break; }
        loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
        if (!loop_init_7) {
            uint _e105 = i_7;
            i_7 = _e105 + 64u;
        }
        loop_init_7 = false;
        uint _e95 = i_7;
        if (_e95 < n_2) {
        } else {
            break;
        }
        {
            uint _e98 = i_7;
            uint _e101 = i_7;
            float _e103 = a[_e101];
            a[_e98] = _e103 * inv_1;
        }
    }
    return;
}


struct add_residualInput {
};
kernel void add_residual(
  metal::uint3 gid_2 [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_3 = params[0];
    uint idx_2 = gid_2.x;
    if (idx_2 >= n_3) {
        return;
    }
    float _e10 = a[idx_2];
    float _e13 = b[idx_2];
    a[idx_2] = _e10 + _e13;
    return;
}


struct axpyInput {
};
kernel void axpy(
  metal::uint3 gid_3 [[thread_position_in_grid]]
, device type_1& a [[buffer(0)]]
, device type_1 const& b [[buffer(1)]]
, device params_t const& params [[buffer(7)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    uint n_4 = params[0];
    uint _e6 = params[1];
    float alpha = as_type<float>(_e6);
    uint idx_3 = gid_3.x;
    if (idx_3 >= n_4) {
        return;
    }
    float _e14 = a[idx_3];
    float _e17 = b[idx_3];
    a[idx_3] = _e14 + (alpha * _e17);
    return;
}


struct dotInput {
};
kernel void dot(
  metal::uint3 lid_2 [[thread_position_in_threadgroup]]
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
    float s_1 = 0.0;
    uint i_8 = {};
    float t_2 = 0.0;
    uint i_9 = 0u;
    uint ld_2 = lid_2.x;
    uint n_5 = params[0];
    i_8 = ld_2;
    uint2 loop_bound_8 = uint2(4294967295u);
    bool loop_init_8 = true;
    while(true) {
        if (metal::all(loop_bound_8 == uint2(0u))) { break; }
        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
        if (!loop_init_8) {
            uint _e21 = i_8;
            i_8 = _e21 + 64u;
        }
        loop_init_8 = false;
        uint _e8 = i_8;
        if (_e8 < n_5) {
        } else {
            break;
        }
        {
            float _e10 = s_1;
            uint _e12 = i_8;
            float _e14 = a[_e12];
            uint _e16 = i_8;
            float _e18 = b[_e16];
            s_1 = _e10 + (_e14 * _e18);
        }
    }
    float _e26 = s_1;
    red.inner[ld_2] = _e26;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (ld_2 == 0u) {
        uint2 loop_bound_9 = uint2(4294967295u);
        bool loop_init_9 = true;
        while(true) {
            if (metal::all(loop_bound_9 == uint2(0u))) { break; }
            loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
            if (!loop_init_9) {
                uint _e42 = i_9;
                i_9 = _e42 + 1u;
            }
            loop_init_9 = false;
            uint _e33 = i_9;
            if (_e33 < 64u) {
            } else {
                break;
            }
            {
                float _e36 = t_2;
                uint _e38 = i_9;
                float _e40 = red.inner[_e38];
                t_2 = _e36 + _e40;
            }
        }
        float _e47 = t_2;
        c[0] = _e47;
        return;
    } else {
        return;
    }
}
