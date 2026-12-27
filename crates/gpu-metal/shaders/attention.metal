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
typedef uint type_3[1];
// Fixed-size params binding avoids Apple clang -Warray-bounds on naga's runtime-sized array[1] lowering.
typedef uint params_t[16];
struct type_4 {
    float inner[256];
};
struct type_5 {
    float inner[64];
};
struct type_6 {
    float inner[4];
};
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct flash_attnInput {
};
kernel void flash_attn(
  metal::uint3 wid [[threadgroup_position_in_grid]]
, metal::uint3 lid3_ [[thread_position_in_threadgroup]]
, uint __local_invocation_index [[thread_index_in_threadgroup]]
, device type_1 const& q [[buffer(0)]]
, device type_1 const& kbuf [[buffer(1)]]
, device type_1 const& vbuf [[buffer(2)]]
, device type_1& out [[buffer(3)]]
, device params_t const& params [[buffer(7)]]
, threadgroup type_4& acc
, threadgroup type_5& red
, threadgroup type_6& sh
, constant _mslBufferSizes& _buffer_sizes [[buffer(20)]]
) {
    if (__local_invocation_index == 0u) {
        acc = {};
        red = {};
        sh = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    bool local = {};
    uint d = {};
    uint p = 0u;
    float part = {};
    uint d_1 = {};
    float s = {};
    uint i = {};
    uint d_2 = {};
    uint d_3 = {};
    uint ld = lid3_.x;
    uint n_head = params[0];
    uint n_kv = params[1];
    uint hd = params[2];
    uint start_pos = params[4];
    uint n_tokens = params[5];
    uint qd = params[6];
    uint layer_off = params[7];
    uint max_seq = params[8];
    uint _e29 = params[9];
    float scale = as_type<float>(_e29);
    uint qh = naga_mod(wid.x, n_head);
    uint t = naga_div(wid.x, n_head);
    if (!((t >= n_tokens))) {
        local = hd > 256u;
    } else {
        local = true;
    }
    bool _e42 = local;
    if (_e42) {
        return;
    }
    uint total_len = (start_pos + t) + 1u;
    if (total_len > max_seq) {
        return;
    }
    uint group = naga_div(n_head, n_kv);
    uint kvh = naga_div(qh, group);
    uint obase = (t * qd) + (qh * hd);
    uint kbase = layer_off + ((kvh * max_seq) * hd);
    d = ld;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e62 = d;
            d = _e62 + 64u;
        }
        loop_init = false;
        uint _e56 = d;
        if (_e56 < hd) {
        } else {
            break;
        }
        {
            uint _e59 = d;
            acc.inner[_e59] = 0.0;
        }
    }
    if (ld == 0u) {
        sh.inner[0] = -340282300000000000000000000000000000000.0;
        sh.inner[1] = 0.0;
        sh.inner[2] = 1.0;
        sh.inner[3] = 0.0;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e186 = p;
            p = _e186 + 1u;
        }
        loop_init_1 = false;
        uint _e81 = p;
        if (_e81 < total_len) {
        } else {
            break;
        }
        {
            part = 0.0;
            uint _e85 = p;
            uint kp = kbase + (_e85 * hd);
            d_1 = ld;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e104 = d_1;
                    d_1 = _e104 + 64u;
                }
                loop_init_2 = false;
                uint _e89 = d_1;
                if (_e89 < hd) {
                } else {
                    break;
                }
                {
                    float _e91 = part;
                    uint _e93 = d_1;
                    float _e96 = q[obase + _e93];
                    uint _e98 = d_1;
                    float _e101 = kbuf[kp + _e98];
                    part = _e91 + (_e96 * _e101);
                }
            }
            float _e109 = part;
            red.inner[ld] = _e109;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (ld == 0u) {
                s = 0.0;
                i = 0u;
                uint2 loop_bound_3 = uint2(4294967295u);
                bool loop_init_3 = true;
                while(true) {
                    if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                    loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                    if (!loop_init_3) {
                        uint _e125 = i;
                        i = _e125 + 1u;
                    }
                    loop_init_3 = false;
                    uint _e116 = i;
                    if (_e116 < 64u) {
                    } else {
                        break;
                    }
                    {
                        float _e119 = s;
                        uint _e121 = i;
                        float _e123 = red.inner[_e121];
                        s = _e119 + _e123;
                    }
                }
                float _e128 = s;
                s = _e128 * scale;
                float _e132 = sh.inner[0];
                float _e133 = s;
                float mnew = metal::max(_e132, _e133);
                float _e137 = sh.inner[0];
                float alpha = metal::exp(_e137 - mnew);
                float _e140 = s;
                float w = metal::exp(_e140 - mnew);
                sh.inner[0] = mnew;
                float _e149 = sh.inner[1];
                sh.inner[1] = (_e149 * alpha) + w;
                sh.inner[2] = alpha;
                sh.inner[3] = w;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            float alpha_1 = sh.inner[2];
            float w_1 = sh.inner[3];
            uint _e162 = p;
            uint vp = kbase + (_e162 * hd);
            d_2 = ld;
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_4 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_4) {
                    uint _e183 = d_2;
                    d_2 = _e183 + 64u;
                }
                loop_init_4 = false;
                uint _e166 = d_2;
                if (_e166 < hd) {
                } else {
                    break;
                }
                {
                    uint _e169 = d_2;
                    uint _e172 = d_2;
                    float _e174 = acc.inner[_e172];
                    uint _e177 = d_2;
                    float _e180 = vbuf[vp + _e177];
                    acc.inner[_e169] = (_e174 * alpha_1) + (w_1 * _e180);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    float _e191 = sh.inner[1];
    float inv = 1.0 / _e191;
    d_3 = ld;
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            uint _e206 = d_3;
            d_3 = _e206 + 64u;
        }
        loop_init_5 = false;
        uint _e195 = d_3;
        if (_e195 < hd) {
        } else {
            break;
        }
        {
            uint _e198 = d_3;
            uint _e202 = d_3;
            float _e204 = acc.inner[_e202];
            out[obase + _e198] = _e204 * inv;
        }
    }
    return;
}
