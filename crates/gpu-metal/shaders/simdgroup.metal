// Optional Apple Silicon simdgroup matrix micro-kernel (8x8 F32 tiles).
// The primary backend dispatches the portable MSL kernels generated from the
// shared WGSL compute kernels (matmul.metal / ops.metal / attention.metal);
// this kernel exercises Metal's simdgroup_matrix ops for F32 batched matrix
// tiles on Apple GPUs (Metal 2.3+, Apple7+). Each simdgroup computes one 8x8
// output tile with uniform control flow across all lanes.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void simdgroup_matmul_8x8_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    const uint row = gid.y * 8;
    const uint col = gid.x * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < dim; k += 8) {
        simdgroup_float8x8 ma;
        simdgroup_float8x8 mb;
        simdgroup_load(ma, a + row * dim + k, dim, ulong2(0, 0), false);
        simdgroup_load(mb, b + k * dim + col, dim, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    simdgroup_store(acc, out + row * dim + col, dim, ulong2(0, 0), false);
}
