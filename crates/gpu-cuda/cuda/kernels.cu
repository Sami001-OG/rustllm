// Custom CUDA/PTX compute kernels for rustllm's CUDA backend.
// Compiled to PTX with clang's pure LLVM NVPTX backend; loaded through the
// CUDA driver API dynamically by cudarc (no CUDA Toolkit needed at runtime).
//
// Quantized GEMV/GEMM kernels reproduce the CPU scalar integer-dot semantics
// (Q8_K/Q8_0 activation quantization, block scale/min scaling, per-block float
// accumulation order) so GPU logits match the CPU reference closely enough
// for identical greedy output. Each warp handles one output row and up to
// four tokens so weight bytes are read once per four-token group.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#include <__clang_cuda_builtin_vars.h>

typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;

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
static __device__ __attribute__((always_inline)) inline float shfl_idx_f32(float v, int lane) {
    float out;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(v), "r"(lane));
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
static __device__ __attribute__((always_inline)) inline float warp_max_f32(float v) {
    float o;
    o = shfl_down_f32(v, 16); if (o > v) v = o;
    o = shfl_down_f32(v, 8); if (o > v) v = o;
    o = shfl_down_f32(v, 4); if (o > v) v = o;
    o = shfl_down_f32(v, 2); if (o > v) v = o;
    o = shfl_down_f32(v, 1); if (o > v) v = o;
    return shfl_idx_f32(v, 0);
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
static __device__ __attribute__((always_inline)) inline float fabs_bits(float f) {
    return u32_to_f32(f32_to_u32(f) & 0x7fffffffu);
}
// Round to nearest, ties away from zero (Rust f32::round / roundf).
static __device__ __attribute__((always_inline)) inline int round_away(float v) {
    int r;
    float half = v >= 0.0f ? 0.5f : -0.5f;
    float t = v + half;
    asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(r) : "f"(t));
    return r;
}
static __device__ __attribute__((always_inline)) inline int clamp_q8(int q) {
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

static __device__ u8 byte_at(const u32* w, u32 off) {
    return (u8)((w[off >> 2] >> ((off & 3u) * 8u)) & 0xffu);
}
static __device__ u8 byte_at_u8(const u8* p, u32 off) {
    return p[off];
}
static __device__ int i8_at(const u32* w, u32 off) {
    int b = (int)byte_at(w, off);
    return b >= 128 ? b - 256 : b;
}
static __device__ int i8_at_u8(const u8* p, u32 off) {
    int b = (int)p[off];
    return b >= 128 ? b - 256 : b;
}
static __device__ int i16_at_u8(const u8* p, u32 off) {
    int v = (int)p[off] | ((int)p[off + 1u] << 8);
    return v >= 32768 ? v - 65536 : v;
}
static __device__ float f32_at_u8(const u8* p, u32 off) {
    u32 v = (u32)p[off] | ((u32)p[off + 1u] << 8) | ((u32)p[off + 2u] << 16)
        | ((u32)p[off + 3u] << 24);
    return u32_to_f32(v);
}
static __device__ void put_u16_u8(u8* p, u32 off, u32 h) {
    p[off] = (u8)(h & 0xffu);
    p[off + 1u] = (u8)((h >> 8) & 0xffu);
}
static __device__ void put_f32_u8(u8* p, u32 off, float f) {
    u32 v = f32_to_u32(f);
    p[off] = (u8)(v & 0xffu);
    p[off + 1u] = (u8)((v >> 8) & 0xffu);
    p[off + 2u] = (u8)((v >> 16) & 0xffu);
    p[off + 3u] = (u8)((v >> 24) & 0xffu);
}
static __device__ float f16_to_f32_bits(u32 h) {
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
static __device__ float f16_at(const u32* w, u32 off) {
    u32 h = (u32)byte_at(w, off) | ((u32)byte_at(w, off + 1u) << 8u);
    return f16_to_f32_bits(h);
}
static __device__ float f16_at_u8(const u8* p, u32 off) {
    u32 h = (u32)p[off] | ((u32)p[off + 1u] << 8u);
    return f16_to_f32_bits(h);
}
static __device__ u32 f32_to_f16_u32(float f) {
    u32 bits = f32_to_u32(f);
    u32 sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu);
    u32 mant = bits & 0x7fffffu;
    if (exp == 0xff) {
        if (mant == 0u) return sign | 0x7c00u;
        u32 m = mant >> 13;
        if (m < 0x200u) m = 0x200u;
        return sign | 0x7c00u | m;
    }
    int e = exp - 127 + 15;
    if (e >= 31) return sign | 0x7c00u;
    if (e <= 0) {
        if (e < -10) return sign;
        u32 m = mant | 0x800000u;
        int shift = 14 - e;
        u32 half = m >> (u32)shift;
        u32 rem = m & ((1u << (u32)shift) - 1u);
        u32 halfway = 1u << (u32)(shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0u)) half += 1u;
        return sign | half;
    }
    u32 h = ((u32)e << 10) | (mant >> 13);
    u32 rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) h += 1u;
    return sign | h;
}
static __device__ int i8_to_i32(u32 b) {
    return b >= 128u ? (int)b - 256 : (int)b;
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
static __device__ void write4(float* out, int row, int nrows, int t0, int bt,
                              float a0, float a1, float a2, float a3) {
    if (threadIdx.x == 0) {
        out[(t0 + 0) * nrows + row] = a0;
        if (bt > 1) out[(t0 + 1) * nrows + row] = a1;
        if (bt > 2) out[(t0 + 2) * nrows + row] = a2;
        if (bt > 3) out[(t0 + 3) * nrows + row] = a3;
    }
}

// ---- Activation quantization ----
extern "C" __global__ void quantize_q8_0(const float* xs, u8* out, int rows, int ncols) {
    int row = blockIdx.x;
    int bi = blockIdx.y;
    int blocks = ncols / 32;
    if (row >= rows || bi >= blocks) return;
    int lane = threadIdx.x;
    const float* x = xs + (u32)row * (u32)ncols + (u32)bi * 32u;
    u8* y = out + ((u32)row * (u32)blocks + (u32)bi) * 34u;
    float v = x[lane];
    float amax = warp_max_f32(fabs_bits(v));
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lane == 0) put_u16_u8(y, 0u, f32_to_f16_u32(d));
    int q = clamp_q8(round_away(v * id));
    y[2u + (u32)lane] = (u8)(q & 0xff);
}

extern "C" __global__ void quantize_q8_k(const float* xs, u8* out, int rows, int ncols) {
    __shared__ float sh[4];
    int row = blockIdx.x;
    int bi = blockIdx.y;
    int blocks = ncols / 256;
    if (row >= rows || bi >= blocks) return;
    int lane = threadIdx.x;
    const float* x = xs + (u32)row * (u32)ncols + (u32)bi * 256u;
    u8* y = out + ((u32)row * (u32)blocks + (u32)bi) * 292u;
    if (lane == 0) {
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 256; j++) {
            float v = x[j];
            float ax = fabs_bits(v);
            if (ax > amax) { amax = ax; maxv = v; }
        }
        sh[1] = amax;
        if (amax == 0.0f) {
            sh[0] = 0.0f;
            put_f32_u8(y, 0u, 0.0f);
        } else {
            float iscale = -127.0f / maxv;
            sh[0] = iscale;
            put_f32_u8(y, 0u, 1.0f / iscale);
        }
    }
    sync_threads();
    float iscale = sh[0];
    int is_zero = (sh[1] == 0.0f) ? 1 : 0;
    if (!is_zero) {
        for (int k = 0; k < 8; k++) {
            int j = lane * 8 + k;
            int q = clamp_q8(round_away(iscale * x[j]));
            y[4u + (u32)j] = (u8)(q & 0xff);
        }
        sync_threads();
        if (lane < 16) {
            int sum = 0;
            for (int j = 0; j < 16; j++) {
                sum += i8_at_u8(y, 4u + (u32)lane * 16u + (u32)j);
            }
            put_u16_u8(y, 260u + (u32)lane * 2u, (u32)(sum & 0xffff));
        }
    } else if (lane == 0) {
        for (int j = 0; j < 256; j++) y[4u + (u32)j] = 0;
        for (int j = 0; j < 16; j++) put_u16_u8(y, 260u + (u32)j * 2u, 0u);
    }
}

// ---- F32 / F16 dense kernels ----
#define ACC4(val, col) do { \
    float vv_ = (val); u32 cc_ = (u32)(col); \
    a0 += vv_ * xs[(t0 + 0) * ncols + cc_]; \
    if (bt > 1) a1 += vv_ * xs[(t0 + 1) * ncols + cc_]; \
    if (bt > 2) a2 += vv_ * xs[(t0 + 2) * ncols + cc_]; \
    if (bt > 3) a3 += vv_ * xs[(t0 + 3) * ncols + cc_]; \
} while (0)

extern "C" __global__ void matmul_f32(const u32* w, const float* xs, float* out,
                                      int batch, int nrows, int ncols) {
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
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
    a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

extern "C" __global__ void matmul_f16(const u32* w, const float* xs, float* out,
                                      int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    u32 row_base = (u32)row * (u32)ncols * 2u;
    for (int col = lane; col < ncols; col += 32) {
        ACC4(f16_at(w, row_base + (u32)col * 2u), col);
    }
    a0 = warp_sum_f32(a0); a1 = warp_sum_f32(a1);
    a2 = warp_sum_f32(a2); a3 = warp_sum_f32(a3);
    write4(out, row, nrows, t0, bt, a0, a1, a2, a3);
}

// ---- Q4_K (Q8_K activation blocks, CPU scalar integer semantics) ----
extern "C" __global__ void matmul_q4_k(const u32* w, const u8* q8, float* out,
                                       int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256;
    u32 row_base = (u32)row * (u32)blocks * 144u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 144u;
        float wd = f16_at(w, b);
        float wdm = f16_at(w, b + 2u);
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (u32 chunk = 0u; chunk < 4u; chunk++) {
            u32 sc0, mn0, sc1, mn1;
            get_scale_min_k4(w, b + 4u, 2u * chunk, &sc0, &mn0);
            get_scale_min_k4(w, b + 4u, 2u * chunk + 1u, &sc1, &mn1);
            u32 qb = byte_at(w, b + 16u + chunk * 32u + (u32)lane);
            int vlo = (int)(qb & 15u);
            int vhi = (int)(qb >> 4u);
            int wlo = vlo * (int)sc0;
            int whi = vhi * (int)sc1;
            u32 qoff_lo = 4u + chunk * 64u + (u32)lane;
            u32 qoff_hi = qoff_lo + 32u;
            if (bt > 0) {
                const u8* y = q8 + ((u32)(t0 + 0) * (u32)blocks + (u32)bi) * 292u;
                p0 += wlo * i8_at_u8(y, qoff_lo) + whi * i8_at_u8(y, qoff_hi);
            }
            if (bt > 1) {
                const u8* y = q8 + ((u32)(t0 + 1) * (u32)blocks + (u32)bi) * 292u;
                p1 += wlo * i8_at_u8(y, qoff_lo) + whi * i8_at_u8(y, qoff_hi);
            }
            if (bt > 2) {
                const u8* y = q8 + ((u32)(t0 + 2) * (u32)blocks + (u32)bi) * 292u;
                p2 += wlo * i8_at_u8(y, qoff_lo) + whi * i8_at_u8(y, qoff_hi);
            }
            if (bt > 3) {
                const u8* y = q8 + ((u32)(t0 + 3) * (u32)blocks + (u32)bi) * 292u;
                p3 += wlo * i8_at_u8(y, qoff_lo) + whi * i8_at_u8(y, qoff_hi);
            }
        }
        p0 = warp_sum_i32(p0);
        p1 = warp_sum_i32(p1);
        p2 = warp_sum_i32(p2);
        p3 = warp_sum_i32(p3);
        if (lane == 0) {
            int ms[4] = {0, 0, 0, 0};
            for (u32 s = 0u; s < 8u; s++) {
                u32 sc, mn;
                get_scale_min_k4(w, b + 4u, s, &sc, &mn);
                for (int t = 0; t < bt; t++) {
                    const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 292u;
                    int bsum = i16_at_u8(y, 260u + s * 4u) + i16_at_u8(y, 260u + s * 4u + 2u);
                    ms[t] += bsum * (int)mn;
                }
            }
            int sums[4] = {p0, p1, p2, p3};
            float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
            for (int t = 0; t < bt; t++) {
                const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 292u;
                float yd = f32_at_u8(y, 0u);
                float d = wd * yd;
                float dmin = wdm * yd;
                *sf[t] += d * (float)sums[t] - dmin * (float)ms[t];
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

// ---- Q6_K (Q8_K activation blocks, CPU scalar integer semantics) ----
extern "C" __global__ void matmul_q6_k(const u32* w, const u8* q8, float* out,
                                       int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256;
    u32 row_base = (u32)row * (u32)blocks * 210u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 210u;
        float wd = f16_at(w, b + 208u);
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (u32 half = 0u; half < 2u; half++) {
            u32 ql0 = byte_at(w, b + half * 64u + (u32)lane);
            u32 ql1 = byte_at(w, b + half * 64u + 32u + (u32)lane);
            u32 qh = byte_at(w, b + 128u + half * 32u + (u32)lane);
            int q1 = (int)((ql0 & 0x0fu) | ((qh & 3u) << 4u)) - 32;
            int q2 = (int)((ql1 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32;
            int q3 = (int)((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32;
            int q4 = (int)((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32;
            u32 sb = b + 192u + half * 8u;
            int is = lane >> 4;
            int sc1 = i8_at(w, sb + (u32)is);
            int sc2 = i8_at(w, sb + 2u + (u32)is);
            int sc3 = i8_at(w, sb + 4u + (u32)is);
            int sc4 = i8_at(w, sb + 6u + (u32)is);
            u32 pbase = 4u + half * 128u + (u32)lane;
            if (bt > 0) {
                const u8* y = q8 + ((u32)(t0 + 0) * (u32)blocks + (u32)bi) * 292u;
                p0 += q1 * sc1 * i8_at_u8(y, pbase)
                    + q2 * sc2 * i8_at_u8(y, pbase + 32u)
                    + q3 * sc3 * i8_at_u8(y, pbase + 64u)
                    + q4 * sc4 * i8_at_u8(y, pbase + 96u);
            }
            if (bt > 1) {
                const u8* y = q8 + ((u32)(t0 + 1) * (u32)blocks + (u32)bi) * 292u;
                p1 += q1 * sc1 * i8_at_u8(y, pbase)
                    + q2 * sc2 * i8_at_u8(y, pbase + 32u)
                    + q3 * sc3 * i8_at_u8(y, pbase + 64u)
                    + q4 * sc4 * i8_at_u8(y, pbase + 96u);
            }
            if (bt > 2) {
                const u8* y = q8 + ((u32)(t0 + 2) * (u32)blocks + (u32)bi) * 292u;
                p2 += q1 * sc1 * i8_at_u8(y, pbase)
                    + q2 * sc2 * i8_at_u8(y, pbase + 32u)
                    + q3 * sc3 * i8_at_u8(y, pbase + 64u)
                    + q4 * sc4 * i8_at_u8(y, pbase + 96u);
            }
            if (bt > 3) {
                const u8* y = q8 + ((u32)(t0 + 3) * (u32)blocks + (u32)bi) * 292u;
                p3 += q1 * sc1 * i8_at_u8(y, pbase)
                    + q2 * sc2 * i8_at_u8(y, pbase + 32u)
                    + q3 * sc3 * i8_at_u8(y, pbase + 64u)
                    + q4 * sc4 * i8_at_u8(y, pbase + 96u);
            }
        }
        p0 = warp_sum_i32(p0);
        p1 = warp_sum_i32(p1);
        p2 = warp_sum_i32(p2);
        p3 = warp_sum_i32(p3);
        if (lane == 0) {
            int sums[4] = {p0, p1, p2, p3};
            float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
            for (int t = 0; t < bt; t++) {
                const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 292u;
                float yd = f32_at_u8(y, 0u);
                float d = wd * yd;
                *sf[t] += d * (float)sums[t];
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

// ---- Q5_0 / Q8_0 (Q8_0 activation blocks, CPU scalar semantics) ----
extern "C" __global__ void matmul_q5_0(const u32* w, const u8* q8, float* out,
                                       int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 32;
    u32 row_base = (u32)row * (u32)blocks * 22u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    int j = lane & 15;
    int hi = lane >> 4;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 22u;
        float wd = f16_at(w, b);
        u32 qh = (u32)byte_at(w, b + 2u) | ((u32)byte_at(w, b + 3u) << 8)
               | ((u32)byte_at(w, b + 4u) << 16) | ((u32)byte_at(w, b + 5u) << 24);
        u32 qb = byte_at(w, b + 6u + (u32)j);
        u32 nib = hi ? (qb >> 4u) : (qb & 0x0fu);
        u32 xh;
        if (hi) {
            xh = ((qh >> (u32)(j + 12)) & 0x10u);
        } else {
            xh = (((qh >> (u32)j) << 4u) & 0x10u);
        }
        int val = (int)(nib | xh) - 16;
        int bit = (int)qb & 0x0f;
        (void)bit;
        u32 qi = (u32)j + (hi ? 16u : 0u);
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (bt > 0) {
            const u8* y = q8 + ((u32)(t0 + 0) * (u32)blocks + (u32)bi) * 34u;
            p0 = val * i8_at_u8(y, 2u + qi);
        }
        if (bt > 1) {
            const u8* y = q8 + ((u32)(t0 + 1) * (u32)blocks + (u32)bi) * 34u;
            p1 = val * i8_at_u8(y, 2u + qi);
        }
        if (bt > 2) {
            const u8* y = q8 + ((u32)(t0 + 2) * (u32)blocks + (u32)bi) * 34u;
            p2 = val * i8_at_u8(y, 2u + qi);
        }
        if (bt > 3) {
            const u8* y = q8 + ((u32)(t0 + 3) * (u32)blocks + (u32)bi) * 34u;
            p3 = val * i8_at_u8(y, 2u + qi);
        }
        p0 = warp_sum_i32(p0);
        p1 = warp_sum_i32(p1);
        p2 = warp_sum_i32(p2);
        p3 = warp_sum_i32(p3);
        if (lane == 0) {
            int sums[4] = {p0, p1, p2, p3};
            float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
            for (int t = 0; t < bt; t++) {
                const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 34u;
                float xd = f16_at_u8(y, 0u);
                *sf[t] += ((float)sums[t] * wd) * xd;
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

static __device__ __attribute__((always_inline)) inline void matmul_q8_0_body(
    const u32* w, const u8* q8, float* out, int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 32;
    u32 row_base = (u32)row * (u32)blocks * 34u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 34u;
        float wd = f16_at(w, b);
        int qw = i8_at(w, b + 2u + (u32)lane);
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (bt > 0) {
            const u8* y = q8 + ((u32)(t0 + 0) * (u32)blocks + (u32)bi) * 34u;
            p0 = qw * i8_at_u8(y, 2u + (u32)lane);
        }
        if (bt > 1) {
            const u8* y = q8 + ((u32)(t0 + 1) * (u32)blocks + (u32)bi) * 34u;
            p1 = qw * i8_at_u8(y, 2u + (u32)lane);
        }
        if (bt > 2) {
            const u8* y = q8 + ((u32)(t0 + 2) * (u32)blocks + (u32)bi) * 34u;
            p2 = qw * i8_at_u8(y, 2u + (u32)lane);
        }
        if (bt > 3) {
            const u8* y = q8 + ((u32)(t0 + 3) * (u32)blocks + (u32)bi) * 34u;
            p3 = qw * i8_at_u8(y, 2u + (u32)lane);
        }
        p0 = warp_sum_i32(p0);
        p1 = warp_sum_i32(p1);
        p2 = warp_sum_i32(p2);
        p3 = warp_sum_i32(p3);
        if (lane == 0) {
            int sums[4] = {p0, p1, p2, p3};
            float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
            for (int t = 0; t < bt; t++) {
                const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 34u;
                float xd = f16_at_u8(y, 0u);
                *sf[t] += ((float)sums[t] * wd) * xd;
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

extern "C" __global__ void matmul_q8_0(const u32* w, const u8* q8, float* out,
                                       int batch, int nrows, int ncols) {
    matmul_q8_0_body(w, q8, out, batch, nrows, ncols);
}

// Legacy name kept for the driver entry table / structural validation; it
// uses the same quantized activation path and DP4A for its first four bytes.
extern "C" __global__ void matmul_q8_0_dp4a(const u32* w, const u8* q8, float* out,
                                            int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 32;
    u32 row_base = (u32)row * (u32)blocks * 34u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 34u;
        float wd = f16_at(w, b);
        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (lane < 8) {
            u32 wb = b + 2u + (u32)lane * 4u;
            int wq = (int)byte_at(w, wb) | ((int)byte_at(w, wb + 1u) << 8)
                   | ((int)byte_at(w, wb + 2u) << 16) | ((int)byte_at(w, wb + 3u) << 24);
            {
                const u8* y = q8 + ((u32)t0 * (u32)blocks + (u32)bi) * 34u + 2u + (u32)lane * 4u;
                int xq = (int)y[0] | ((int)y[1] << 8) | ((int)y[2] << 16) | ((int)y[3] << 24);
                p0 = dp4a_s32(wq, xq, 0);
            }
            if (bt > 1) {
                const u8* y = q8 + ((u32)(t0 + 1) * (u32)blocks + (u32)bi) * 34u + 2u + (u32)lane * 4u;
                int x1 = (int)y[0] | ((int)y[1] << 8) | ((int)y[2] << 16) | ((int)y[3] << 24);
                p1 = dp4a_s32(wq, x1, 0);
            }
            if (bt > 2) {
                const u8* y = q8 + ((u32)(t0 + 2) * (u32)blocks + (u32)bi) * 34u + 2u + (u32)lane * 4u;
                int x2 = (int)y[0] | ((int)y[1] << 8) | ((int)y[2] << 16) | ((int)y[3] << 24);
                p2 = dp4a_s32(wq, x2, 0);
            }
            if (bt > 3) {
                const u8* y = q8 + ((u32)(t0 + 3) * (u32)blocks + (u32)bi) * 34u + 2u + (u32)lane * 4u;
                int x3 = (int)y[0] | ((int)y[1] << 8) | ((int)y[2] << 16) | ((int)y[3] << 24);
                p3 = dp4a_s32(wq, x3, 0);
            }
        }
        p0 = warp_sum_i32(p0);
        p1 = warp_sum_i32(p1);
        p2 = warp_sum_i32(p2);
        p3 = warp_sum_i32(p3);
        if (lane == 0) {
            int sums[4] = {p0, p1, p2, p3};
            float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
            for (int t = 0; t < bt; t++) {
                const u8* y = q8 + ((u32)(t0 + t) * (u32)blocks + (u32)bi) * 34u;
                float xd = f16_at_u8(y, 0u);
                *sf[t] += ((float)sums[t] * wd) * xd;
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

// ---- Ternary TQ1_0 / TQ2_0 (Q8_0 activation blocks, CPU scalar semantics) ----
extern "C" __global__ void matmul_tq1_0(const u32* w, const u8* q8, float* out,
                                        int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256;
    u32 row_base = (u32)row * (u32)blocks * 54u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 54u;
        float wd = f16_at(w, b + 52u);
        u32 ybase = (u32)bi * 8u;
        for (u32 n = 0u; n < 5u; n++) {
            u32 mul = pow3(n);
            int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if (lane < 32) {
                u32 q = ((u32)byte_at(w, b + (u32)lane) * mul) & 0xffu;
                int val = (int)((((q * 3u) >> 8u) & 0xffu)) - 1;
                u32 ybi = ybase + n;
                if (bt > 0) {
                    const u8* y = q8 + ((u32)(t0 + 0) * (u32)(ncols / 32) + ybi) * 34u;
                    p0 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 1) {
                    const u8* y = q8 + ((u32)(t0 + 1) * (u32)(ncols / 32) + ybi) * 34u;
                    p1 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 2) {
                    const u8* y = q8 + ((u32)(t0 + 2) * (u32)(ncols / 32) + ybi) * 34u;
                    p2 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 3) {
                    const u8* y = q8 + ((u32)(t0 + 3) * (u32)(ncols / 32) + ybi) * 34u;
                    p3 = val * i8_at_u8(y, 2u + (u32)lane);
                }
            }
            p0 = warp_sum_i32(p0); p1 = warp_sum_i32(p1);
            p2 = warp_sum_i32(p2); p3 = warp_sum_i32(p3);
            if (lane == 0) {
                int sums[4] = {p0, p1, p2, p3};
                float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
                for (int t = 0; t < bt; t++) {
                    const u8* y = q8 + ((u32)(t0 + t) * (u32)(ncols / 32) + ybase + n) * 34u;
                    float xd = f16_at_u8(y, 0u);
                    *sf[t] += (wd * xd) * (float)sums[t];
                }
            }
        }
        for (u32 n = 0u; n < 5u; n++) {
            u32 mul = pow3(n);
            int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if (lane < 16) {
                u32 q = ((u32)byte_at(w, b + 32u + (u32)lane) * mul) & 0xffu;
                int val = (int)((((q * 3u) >> 8u) & 0xffu)) - 1;
                u32 ybi = ybase + 5u + n / 2u;
                u32 qoff = 2u + (n % 2u) * 16u + (u32)lane;
                if (bt > 0) {
                    const u8* y = q8 + ((u32)(t0 + 0) * (u32)(ncols / 32) + ybi) * 34u;
                    p0 = val * i8_at_u8(y, qoff);
                }
                if (bt > 1) {
                    const u8* y = q8 + ((u32)(t0 + 1) * (u32)(ncols / 32) + ybi) * 34u;
                    p1 = val * i8_at_u8(y, qoff);
                }
                if (bt > 2) {
                    const u8* y = q8 + ((u32)(t0 + 2) * (u32)(ncols / 32) + ybi) * 34u;
                    p2 = val * i8_at_u8(y, qoff);
                }
                if (bt > 3) {
                    const u8* y = q8 + ((u32)(t0 + 3) * (u32)(ncols / 32) + ybi) * 34u;
                    p3 = val * i8_at_u8(y, qoff);
                }
            }
            p0 = warp_sum_i32(p0); p1 = warp_sum_i32(p1);
            p2 = warp_sum_i32(p2); p3 = warp_sum_i32(p3);
            if (lane == 0) {
                int sums[4] = {p0, p1, p2, p3};
                float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
                for (int t = 0; t < bt; t++) {
                    const u8* y = q8 + ((u32)(t0 + t) * (u32)(ncols / 32) + ybase + 5u + n / 2u) * 34u;
                    float xd = f16_at_u8(y, 0u);
                    *sf[t] += (wd * xd) * (float)sums[t];
                }
            }
        }
        {
            int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if (lane < 16) {
                u32 n = (u32)lane / 4u;
                u32 jj = (u32)lane % 4u;
                u32 q = ((u32)byte_at(w, b + 48u + jj) * pow3(n)) & 0xffu;
                int val = (int)((((q * 3u) >> 8u) & 0xffu)) - 1;
                u32 ybi = ybase + 7u;
                u32 qoff = 2u + 16u + (u32)lane;
                if (bt > 0) {
                    const u8* y = q8 + ((u32)(t0 + 0) * (u32)(ncols / 32) + ybi) * 34u;
                    p0 = val * i8_at_u8(y, qoff);
                }
                if (bt > 1) {
                    const u8* y = q8 + ((u32)(t0 + 1) * (u32)(ncols / 32) + ybi) * 34u;
                    p1 = val * i8_at_u8(y, qoff);
                }
                if (bt > 2) {
                    const u8* y = q8 + ((u32)(t0 + 2) * (u32)(ncols / 32) + ybi) * 34u;
                    p2 = val * i8_at_u8(y, qoff);
                }
                if (bt > 3) {
                    const u8* y = q8 + ((u32)(t0 + 3) * (u32)(ncols / 32) + ybi) * 34u;
                    p3 = val * i8_at_u8(y, qoff);
                }
            }
            p0 = warp_sum_i32(p0); p1 = warp_sum_i32(p1);
            p2 = warp_sum_i32(p2); p3 = warp_sum_i32(p3);
            if (lane == 0) {
                int sums[4] = {p0, p1, p2, p3};
                float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
                for (int t = 0; t < bt; t++) {
                    const u8* y = q8 + ((u32)(t0 + t) * (u32)(ncols / 32) + ybase + 7u) * 34u;
                    float xd = f16_at_u8(y, 0u);
                    *sf[t] += (wd * xd) * (float)sums[t];
                }
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

extern "C" __global__ void matmul_tq2_0(const u32* w, const u8* q8, float* out,
                                        int batch, int nrows, int ncols) {
    int row = blockIdx.x;
    int t0 = blockIdx.y * 4;
    int bt = batch - t0;
    if (bt > 4) bt = 4;
    if (row >= nrows || bt <= 0) return;
    int lane = threadIdx.x;
    int blocks = ncols / 256;
    u32 row_base = (u32)row * (u32)blocks * 66u;
    float s0f = 0.0f, s1f = 0.0f, s2f = 0.0f, s3f = 0.0f;
    for (int bi = 0; bi < blocks; bi++) {
        u32 b = row_base + (u32)bi * 66u;
        float wd = f16_at(w, b + 64u);
        u32 ybase = (u32)bi * 8u;
        for (u32 group = 0u; group < 2u; group++) {
            u32 qbyte = byte_at(w, b + group * 32u + (u32)lane);
            for (u32 l = 0u; l < 4u; l++) {
                u32 code = (qbyte >> (2u * l)) & 3u;
                int val = (int)code - 1;
                u32 ybi = ybase + group * 4u + l;
                int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if (bt > 0) {
                    const u8* y = q8 + ((u32)(t0 + 0) * (u32)(ncols / 32) + ybi) * 34u;
                    p0 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 1) {
                    const u8* y = q8 + ((u32)(t0 + 1) * (u32)(ncols / 32) + ybi) * 34u;
                    p1 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 2) {
                    const u8* y = q8 + ((u32)(t0 + 2) * (u32)(ncols / 32) + ybi) * 34u;
                    p2 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                if (bt > 3) {
                    const u8* y = q8 + ((u32)(t0 + 3) * (u32)(ncols / 32) + ybi) * 34u;
                    p3 = val * i8_at_u8(y, 2u + (u32)lane);
                }
                p0 = warp_sum_i32(p0); p1 = warp_sum_i32(p1);
                p2 = warp_sum_i32(p2); p3 = warp_sum_i32(p3);
                if (lane == 0) {
                    int sums[4] = {p0, p1, p2, p3};
                    float* sf[4] = {&s0f, &s1f, &s2f, &s3f};
                    for (int t = 0; t < bt; t++) {
                        const u8* y = q8 + ((u32)(t0 + t) * (u32)(ncols / 32) + ybi) * 34u;
                        float xd = f16_at_u8(y, 0u);
                        *sf[t] += (wd * xd) * (float)sums[t];
                    }
                }
            }
        }
    }
    write4(out, row, nrows, t0, bt, s0f, s1f, s2f, s3f);
}

// ---- Elementwise / norm / bias / RoPE / attention ----
extern "C" __global__ void rmsnorm_rows_kernel(const float* x, const float* w, float* out,
                                               int rows, int n, float eps) {
    __shared__ float sh[2];
    int row = blockIdx.x;
    if (row >= rows) return;
    int ld = threadIdx.x;
    const float* xr = x + (u32)row * (u32)n;
    float* orow = out + (u32)row * (u32)n;
    if (ld == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; i++) sum += xr[i] * xr[i];
        sh[0] = 1.0f / sqrtf_rn(sum / (float)n + eps);
    }
    sync_threads();
    float scale = sh[0];
    for (int i = ld; i < n; i += 128) {
        orow[i] = xr[i] * scale * w[i];
    }
}

extern "C" __global__ void rmsnorm_kernel(const float* x, const float* w, float* out,
                                          int n, float eps) {
    __shared__ float sh[2];
    int ld = threadIdx.x;
    if (ld == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; i++) sum += x[i] * x[i];
        sh[0] = 1.0f / sqrtf_rn(sum / (float)n + eps);
    }
    sync_threads();
    float scale = sh[0];
    for (int i = ld; i < n; i += 128) out[i] = x[i] * scale * w[i];
}

extern "C" __global__ void bias_add_kernel(float* out, const float* bias,
                                           int batch, int nrows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (r >= nrows || t >= batch) return;
    out[(u32)t * (u32)nrows + (u32)r] += bias[r];
}

extern "C" __global__ void rope_kernel(float* x, const float* cosv, const float* sinv,
                                       int n_tokens, int n_heads, int head_dim,
                                       int rope_dim, int layout) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = rope_dim / 2;
    int per_token = n_heads * half;
    if (idx >= n_tokens * per_token) return;
    int t = idx / per_token;
    int rem = idx % per_token;
    int j = rem % half;
    int h = rem / half;
    int base = (t * n_heads + h) * head_dim;
    int ia = layout == 0 ? base + 2 * j : base + j;
    int ib = layout == 0 ? base + 2 * j + 1 : base + half + j;
    float va = x[ia]; float vb = x[ib];
    float cv = cosv[t * half + j];
    float sv = sinv[t * half + j];
    x[ia] = va * cv - vb * sv;
    x[ib] = va * sv + vb * cv;
}

extern "C" __global__ void swiglu_kernel(float* gate, const float* up, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = gate[idx];
    float ax = fabs_bits(x);
    float e = expf_fast(-ax);
    float sig = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    gate[idx] = (x * sig) * up[idx];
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

extern "C" __global__ void copy_kv_kernel(const float* k, const float* v, float* kbuf,
                                          float* vbuf, int n_tokens, int start_pos,
                                          int n_kv, int hd, int max_seq, int layer_off) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kvd = n_kv * hd;
    int total = n_tokens * kvd;
    if (idx >= total) return;
    int t = idx / kvd;
    int rem = idx % kvd;
    int pos = start_pos + t;
    if (pos >= max_seq) return;
    int dst = layer_off + pos * kvd + rem;
    kbuf[dst] = f16_to_f32_bits(f32_to_f16_u32(k[idx]));
    vbuf[dst] = f16_to_f32_bits(f32_to_f16_u32(v[idx]));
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
