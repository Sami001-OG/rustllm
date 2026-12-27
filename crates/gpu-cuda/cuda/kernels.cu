// Custom CUDA/PTX compute kernels for rustllm's CUDA backend.
// Compiled to PTX with clang's pure LLVM NVPTX backend; loaded through the
// CUDA driver API dynamically by cudarc (no CUDA Toolkit needed at runtime).
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#include <__clang_cuda_builtin_vars.h>

typedef unsigned int u32;
typedef unsigned char u8;

static __device__ __attribute__((always_inline)) inline int dp4a_s32(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}
static __device__ __attribute__((always_inline)) inline float shfl_down_f32(float v, int d) {
    float out;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(v), "r"(d));
    return out;
}
static __device__ __attribute__((always_inline)) inline int shfl_down_i32(int v, int d) {
    int out;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(out) : "r"(v), "r"(d));
    return out;
}
static __device__ __attribute__((always_inline)) inline float warp_sum_f32(float v) {
    v += shfl_down_f32(v, 16);
    v += shfl_down_f32(v, 8);
    v += shfl_down_f32(v, 4);
    v += shfl_down_f32(v, 2);
    v += shfl_down_f32(v, 1);
    return v;
}
static __device__ __attribute__((always_inline)) inline int warp_sum_i32(int v) {
    v += shfl_down_i32(v, 16);
    v += shfl_down_i32(v, 8);
    v += shfl_down_i32(v, 4);
    v += shfl_down_i32(v, 2);
    v += shfl_down_i32(v, 1);
    return v;
}
static __device__ __attribute__((always_inline)) inline float expf_fast(float x) {
    float r;
    float y = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}
static __device__ __attribute__((always_inline)) inline float sqrtf_rn(float x) {
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
static __device__ __attribute__((always_inline)) inline void sync_threads() {
    asm volatile("bar.sync 0;" ::: "memory");
}
static __device__ __attribute__((always_inline)) inline float u32_to_f32(u32 u) {
    union { u32 u; float f; } v;
    v.u = u;
    return v.f;
}
static __device__ __attribute__((always_inline)) inline u32 f32_to_u32(float f) {
    union { u32 u; float f; } v;
    v.f = f;
    return v.u;
}

static __device__ u8 byte_at(const u32* w, u32 off) {
    return (u8)((w[off >> 2] >> ((off & 3u) * 8u)) & 0xffu);
}
static __device__ float f16_at(const u32* w, u32 off) {
    u32 h = (u32)byte_at(w, off) | ((u32)byte_at(w, off + 1u) << 8u);
    u32 e = (h >> 10u) & 31u;
    u32 sign = (h & 0x8000u) << 16u;
    if (e == 0u) {
        if ((h & 0x3ffu) == 0u) return u32_to_f32(sign);
        u32 m = h & 0x3ffu;
        u32 ex = 113u;
        while ((m & 0x400u) == 0u) { m <<= 1u; ex -= 1u; }
        m &= 0x3ffu;
        return u32_to_f32(sign | (ex << 23u) | (m << 13u));
    }
    if (e == 31u) return u32_to_f32(sign | 0x7f800000u | ((h & 0x3ffu) << 13u));
    return u32_to_f32(sign | ((e + 112u) << 23u) | ((h & 0x3ffu) << 13u));
}
static __device__ unsigned short f32_to_f16(float f) {
    u32 bits = f32_to_u32(f);
    unsigned short sign = (unsigned short)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xffu);
    u32 mant = bits & 0x7fffffu;
    if (exp == 0xff) {
        if (mant == 0u) return (unsigned short)(sign | 0x7c00u);
        return (unsigned short)(sign | 0x7c00u | (unsigned short)((mant >> 13) > 0x200u ? (mant >> 13) : 0x200u));
    }
    int e = exp - 127 + 15;
    if (e >= 31) return (unsigned short)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x800000u;
        int shift = 14 - e;
        u32 half = 1u << (shift - 1);
        u32 round = mant & ((1u << shift) - 1u);
        u32 m = mant >> shift;
        if (round > half || (round == half && (m & 1u) != 0u)) m += 1u;
        return (unsigned short)(sign | (unsigned short)m);
    }
    u32 round = mant & 0x1fffu;
    u32 m = mant >> 13;
    if (round > 0x1000u || (round == 0x1000u && (m & 1u) != 0u)) {
        m += 1u;
        if (m == 0x400u) { m = 0u; e += 1; if (e >= 31) return (unsigned short)(sign | 0x7c00u); }
    }
    return (unsigned short)(sign | (unsigned short)(e << 10) | (unsigned short)m);
}
static __device__ float f16_round(float f) {
    return f16_at((const u32*)&f, 0u); // unused placeholder
}
static __device__ int i8_at(const u32* w, u32 off) {
    int b = (int)byte_at(w, off);
    return b >= 128 ? b - 256 : b;
}
static __device__ float s8_to_f32(u8 b) {
    int v = (int)b;
    if (v >= 128) v -= 256;
    return (float)v;
}
static __device__ void get_scale_min_k4(const u32* w, u32 base, u32 j, u32* sc, u32* mn) {
    if (j < 4u) {
        *sc = (u32)byte_at(w, base + j) & 63u;
        *mn = (u32)byte_at(w, base + j + 4u) & 63u;
    } else {
        *sc = ((u32)byte_at(w, base + j + 4u) & 0x0fu) | (((u32)byte_at(w, base + j - 4u) >> 6u) << 4u);
        *mn = ((u32)byte_at(w, base + j + 4u) >> 4u) | (((u32)byte_at(w, base + j) >> 6u) << 4u);
    }
}
static __device__ u32 pow3(u32 n) {
    if (n == 0u) return 1u;
    if (n == 1u) return 3u;
    if (n == 2u) return 9u;
    if (n == 3u) return 27u;
    return 81u;
}

#define ACC4(val, col) do { \
    float vv_ = (val); u32 cc_ = (u32)(col); \
    a0 += vv_ * xs[(t0 + 0) * ncols + cc_]; \
    if (bt > 1) a1 += vv_ * xs[(t0 + 1) * ncols + cc_]; \
    if (bt > 2) a2 += vv_ * xs[(t0 + 2) * ncols + cc_]; \
    if (bt > 3) a3 += vv_ * xs[(t0 + 3) * ncols + cc_]; \
} while (0)

static __device__ void write4(float* out, int row, int nrows, int t0, int bt, float a0, float a1, float a2, float a3) {
    if (threadIdx.x == 0) {
        out[(t0 + 0) * nrows + row] = a0;
        if (bt > 1) out[(t0 + 1) * nrows + row] = a1;
        if (bt > 2) out[(t0 + 2) * nrows + row] = a2;
        if (bt > 3) out[(t0 + 3) * nrows + row] = a3;
    }
}

extern "C" __global__ void matmul_f32(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int col = lane; col < ncols; col += 32) {
        ACC4(u32_to_f32(w[row * ncols + col]), col);
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_q4_k(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t0 = blockIdx.y * 4;
    int bt = batch - t0; if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256; u32 row_base = (u32)row * (u32)blocks * 144u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < blocks; bi += 32) {
        u32 b = row_base + (u32)bi * 144u;
        float d = f16_at(w, b); float dmin = f16_at(w, b + 2u);
        u32 obase = (u32)bi * 256u;
        for (u32 chunk = 0u; chunk < 4u; chunk++) {
            u32 s0, m0, s1, m1;
            get_scale_min_k4(w, b + 4u, 2u * chunk, &s0, &m0);
            get_scale_min_k4(w, b + 4u, 2u * chunk + 1u, &s1, &m1);
            float d1 = d * (float)s0, mn1 = dmin * (float)m0;
            float d2 = d * (float)s1, mn2 = dmin * (float)m1;
            u32 qbase = b + 16u + chunk * 32u;
            for (u32 l = 0u; l < 32u; l++) {
                u32 q = byte_at(w, qbase + l);
                ACC4(d1 * (float)(q & 15u) - mn1, obase + chunk * 64u + l);
                ACC4(d2 * (float)(q >> 4u) - mn2, obase + chunk * 64u + 32u + l);
            }
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_q6_k(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t0 = blockIdx.y * 4;
    int bt = batch - t0; if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256; u32 row_base = (u32)row * (u32)blocks * 210u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < blocks; bi += 32) {
        u32 b = row_base + (u32)bi * 210u;
        float d = f16_at(w, b + 208u);
        u32 obase = (u32)bi * 256u;
        for (u32 half = 0u; half < 2u; half++) {
            u32 qlb = b + half * 64u;
            u32 qhb = b + 128u + half * 32u;
            for (u32 l = 0u; l < 32u; l++) {
                u32 ql0 = byte_at(w, qlb + l);
                u32 ql1 = byte_at(w, qlb + 32u + l);
                u32 qh = byte_at(w, qhb + l);
                int q1 = (int)((ql0 & 0x0fu) | ((qh & 3u) << 4u)) - 32;
                int q2 = (int)((ql1 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
                int q3 = (int)((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
                int q4 = (int)((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
                u32 sb = b + 192u + half * 8u;
                u32 p = obase + half * 128u;
                float s1 = (float)i8_at(w, sb + l / 16u);
                float s2 = (float)i8_at(w, sb + 2u + l / 16u);
                float s3 = (float)i8_at(w, sb + 4u + l / 16u);
                float s4 = (float)i8_at(w, sb + 6u + l / 16u);
                ACC4(d * s1 * (float)q1, p + l);
                ACC4(d * s2 * (float)q2, p + 32u + l);
                ACC4(d * s3 * (float)q3, p + 64u + l);
                ACC4(d * s4 * (float)q4, p + 96u + l);
            }
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_q8_0(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t0 = blockIdx.y * 4;
    int bt = batch - t0; if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 32; u32 row_base = (u32)row * (u32)blocks * 34u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < blocks; bi += 32) {
        u32 b = row_base + (u32)bi * 34u;
        float d = f16_at(w, b);
        u32 qb = b + 2u; u32 obase = (u32)bi * 32u;
        for (u32 l = 0u; l < 32u; l++) {
            float wv = d * s8_to_f32(byte_at(w, qb + l));
            ACC4(wv, obase + l);
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_tq1_0(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t0 = blockIdx.y * 4;
    int bt = batch - t0; if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256; u32 row_base = (u32)row * (u32)blocks * 54u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < blocks; bi += 32) {
        u32 b = row_base + (u32)bi * 54u;
        float d = f16_at(w, b + 52u);
        u32 obase = (u32)bi * 256u;
        for (u32 n = 0u; n < 5u; n++) {
            u32 mul = pow3(n);
            for (u32 m = 0u; m < 32u; m++) {
                u32 q = ((u32)byte_at(w, b + m) * mul) & 0xffu;
                u32 xi = ((q * 3u) >> 8u) & 0xffu;
                ACC4(d * ((float)xi - 1.0f), obase + n * 32u + m);
            }
        }
        for (u32 n = 0u; n < 5u; n++) {
            u32 mul = pow3(n);
            for (u32 m = 0u; m < 16u; m++) {
                u32 q = ((u32)byte_at(w, b + 32u + m) * mul) & 0xffu;
                u32 xi = ((q * 3u) >> 8u) & 0xffu;
                ACC4(d * ((float)xi - 1.0f), obase + 160u + n * 16u + m);
            }
        }
        for (u32 n = 0u; n < 4u; n++) {
            u32 mul = pow3(n);
            for (u32 j = 0u; j < 4u; j++) {
                u32 q = ((u32)byte_at(w, b + 48u + j) * mul) & 0xffu;
                u32 xi = ((q * 3u) >> 8u) & 0xffu;
                ACC4(d * ((float)xi - 1.0f), obase + 240u + n * 4u + j);
            }
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_tq2_0(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t0 = blockIdx.y * 4;
    int bt = batch - t0; if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256; u32 row_base = (u32)row * (u32)blocks * 66u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int bi = lane; bi < blocks; bi += 32) {
        u32 b = row_base + (u32)bi * 66u;
        float d = f16_at(w, b + 64u);
        u32 obase = (u32)bi * 256u;
        for (u32 group = 0u; group < 2u; group++) {
            for (u32 l = 0u; l < 4u; l++) {
                for (u32 m = 0u; m < 32u; m++) {
                    u32 byte = byte_at(w, b + group * 32u + m);
                    u32 code = (byte >> (2u * l)) & 3u;
                    ACC4(d * ((float)code - 1.0f), obase + group * 128u + l * 32u + m);
                }
            }
        }
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1); a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

// Warp-level DP4A Q8_0 GEMV with on-the-fly Q8_0 activation quantization.
extern "C" __global__ void matmul_q8_0_dp4a(const u32* w, const float* xs, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x; int t = blockIdx.y; int lane = threadIdx.x;
    if (row >= nrows || t >= batch) return;
    int blocks = ncols / 32;
    u32 row_base = (u32)row * (u32)blocks * 34u;
    float total = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 34u;
        float dw = f16_at(w, b);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        int col = bi * 32 + lane * 4;
        if (lane < 8) {
            x0 = xs[t * ncols + col + 0];
            x1 = xs[t * ncols + col + 1];
            x2 = xs[t * ncols + col + 2];
            x3 = xs[t * ncols + col + 3];
        }
        float ax0 = x0 < 0.0f ? -x0 : x0;
        float ax1 = x1 < 0.0f ? -x1 : x1;
        float ax2 = x2 < 0.0f ? -x2 : x2;
        float ax3 = x3 < 0.0f ? -x3 : x3;
        float amax = ax0 > ax1 ? ax0 : ax1;
        if (ax2 > amax) amax = ax2;
        if (ax3 > amax) amax = ax3;
        // Warp max reduction
        #define WMAX_STEP(d) do { float o_ = shfl_down_f32(amax, (d)); if (o_ > amax) amax = o_; } while (0)
        WMAX_STEP(16); WMAX_STEP(8); WMAX_STEP(4); WMAX_STEP(2); WMAX_STEP(1);
        #undef WMAX_STEP
        // All lanes need the block max; broadcast from lane 0 via shfl.
        float block_max;
        asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;" : "=f"(block_max) : "f"(amax));
        float d = block_max / 127.0f;
        unsigned short dh = f32_to_f16(d);
        float df = f16_at((const u32*)&dh, 0u);
        float id = df != 0.0f ? 1.0f / df : 0.0f;
        int qa = 0;
        if (lane < 8) {
            float v0 = x0 * id, v1 = x1 * id, v2 = x2 * id, v3 = x3 * id;
            int i0 = (int)(v0 >= 0.0f ? v0 + 0.5f : v0 - 0.5f);
            int i1 = (int)(v1 >= 0.0f ? v1 + 0.5f : v1 - 0.5f);
            int i2 = (int)(v2 >= 0.0f ? v2 + 0.5f : v2 - 0.5f);
            int i3 = (int)(v3 >= 0.0f ? v3 + 0.5f : v3 - 0.5f);
            if (i0 > 127) i0 = 127; if (i0 < -127) i0 = -127;
            if (i1 > 127) i1 = 127; if (i1 < -127) i1 = -127;
            if (i2 > 127) i2 = 127; if (i2 < -127) i2 = -127;
            if (i3 > 127) i3 = 127; if (i3 < -127) i3 = -127;
            qa = (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
        }
        int qw = 0;
        if (lane < 8) {
            u32 wb = b + 2u + (u32)lane * 4u;
            qw = (int)byte_at(w, wb) | ((int)byte_at(w, wb + 1u) << 8)
               | ((int)byte_at(w, wb + 2u) << 16) | ((int)byte_at(w, wb + 3u) << 24);
        }
        int prod = dp4a_s32(qw, qa, 0);
        int sum = warp_sum_i32(prod);
        if (lane == 0) total += (float)sum * dw * df;
    }
    if (lane == 0) out[t * nrows + row] = total;
}

extern "C" __global__ void rmsnorm_kernel(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float red[128];
    int ld = threadIdx.x;
    float s = 0.0f;
    for (int i = ld; i < n; i += 128) s += x[i] * x[i];
    red[ld] = s;
    sync_threads();
    if (ld == 0) {
        float t = 0.0f;
        for (int i = 0; i < 128; i++) t += red[i];
        red[0] = t;
    }
    sync_threads();
    float inv = 1.0f / sqrtf_rn(red[0] / (float)n + eps);
    for (int i = ld; i < n; i += 128) out[i] = x[i] * inv * w[i];
}

extern "C" __global__ void rope_kernel(float* x, const float* cosv, const float* sinv, int n_heads, int head_dim, int rope_dim, int layout) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rope_dim / 2;
    if (idx >= n_heads * half) return;
    int j = idx % half;
    int h = idx / half;
    int base = h * head_dim;
    int ia = layout == 0 ? base + 2 * j : base + j;
    int ib = layout == 0 ? base + 2 * j + 1 : base + half + j;
    float va = x[ia]; float vb = x[ib];
    float cv = cosv[j]; float sv = sinv[j];
    x[ia] = va * cv - vb * sv;
    x[ib] = va * sv + vb * cv;
}

extern "C" __global__ void swiglu_kernel(float* gate, const float* up, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = gate[idx];
    gate[idx] = (x / (1.0f + expf_fast(-x))) * up[idx];
}

extern "C" __global__ void softmax_kernel(float* x, int n) {
    __shared__ float red[128];
    int ld = threadIdx.x;
    float local_max = -3.402823e38f;
    for (int i = ld; i < n; i += 128) {
        float v = x[i];
        if (v > local_max) local_max = v;
    }
    red[ld] = local_max;
    sync_threads();
    if (ld == 0) {
        float m = -3.402823e38f;
        for (int i = 0; i < 128; i++) if (red[i] > m) m = red[i];
        red[0] = m;
    }
    sync_threads();
    float m = red[0];
    float s = 0.0f;
    for (int i = ld; i < n; i += 128) {
        float e = expf_fast(x[i] - m);
        x[i] = e;
        s += e;
    }
    red[ld] = s;
    sync_threads();
    if (ld == 0) {
        float t = 0.0f;
        for (int i = 0; i < 128; i++) t += red[i];
        red[0] = t;
    }
    sync_threads();
    float inv = 1.0f / red[0];
    for (int i = ld; i < n; i += 128) x[i] *= inv;
}

extern "C" __global__ void add_residual_kernel(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

extern "C" __global__ void axpy_kernel(float* dst, const float* src, float alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += alpha * src[idx];
}

extern "C" __global__ void dot_kernel(const float* a, const float* b, float* out, int n) {
    __shared__ float red[128];
    int ld = threadIdx.x;
    float s = 0.0f;
    for (int i = ld; i < n; i += 128) s += a[i] * b[i];
    red[ld] = s;
    sync_threads();
    if (ld == 0) {
        float t = 0.0f;
        for (int i = 0; i < 128; i++) t += red[i];
        out[0] = t;
    }
}

// Online-softmax FlashAttention over F32 GPU KV mirror layout
// [layer, pos, n_kv, head_dim].
extern "C" __global__ void flash_attn_kernel(
    const float* q, const float* kbuf, const float* vbuf, float* out,
    int n_head, int n_kv, int hd, int start_pos, int n_tokens, int qd,
    int layer_off, int max_seq, float scale
) {
    __shared__ float acc[256];
    __shared__ float red[64];
    __shared__ float sh[4];
    int ld = threadIdx.x;
    int qh = blockIdx.x % n_head;
    int t = blockIdx.x / n_head;
    if (t >= n_tokens || hd > 256) return;
    int total_len = start_pos + t + 1;
    if (total_len > max_seq) return;
    int group = n_head / n_kv;
    int kvh = qh / group;
    int qbase = t * qd + qh * hd;
    for (int d = ld; d < hd; d += 64) acc[d] = 0.0f;
    if (ld == 0) { sh[0] = -3.402823e38f; sh[1] = 0.0f; sh[2] = 1.0f; sh[3] = 0.0f; }
    sync_threads();
    for (int p = 0; p < total_len; p++) {
        float part = 0.0f;
        int kp = layer_off + (p * n_kv + kvh) * hd;
        for (int d = ld; d < hd; d += 64) part += q[qbase + d] * kbuf[kp + d];
        red[ld] = part;
        sync_threads();
        if (ld == 0) {
            float s = 0.0f;
            for (int i = 0; i < 64; i++) s += red[i];
            s *= scale;
            float mnew = sh[0] > s ? sh[0] : s;
            float alpha = expf_fast(sh[0] - mnew);
            float w = expf_fast(s - mnew);
            sh[0] = mnew;
            sh[1] = sh[1] * alpha + w;
            sh[2] = alpha;
            sh[3] = w;
        }
        sync_threads();
        float alpha = sh[2]; float w = sh[3];
        int vp = layer_off + (p * n_kv + kvh) * hd;
        for (int d = ld; d < hd; d += 64) acc[d] = acc[d] * alpha + w * vbuf[vp + d];
        sync_threads();
    }
    float inv = 1.0f / sh[1];
    for (int d = ld; d < hd; d += 64) out[t * qd + qh * hd + d] = acc[d] * inv;
}
