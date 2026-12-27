// Optional Apple Silicon simdgroup matrix micro-kernel (8x8 F32 tiles).
// The primary backend dispatches the portable MSL kernels generated from the
// shared WGSL compute kernels (matmul.metal / ops.metal / attention.metal);
// this kernel documents/uses Metal's simdgroup_matrix ops for F32 batched
// matrix tiles on Apple GPUs (Metal 2.3+, Apple7+).
#include <metal_stdlib>
using namespace metal;

kernel void simdgroup_matmul_8x8_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // One 8x8 tile per simdgroup; each lane contributes one element.
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> ma;
    simdgroup_matrix<float, 8, 8> mb;
    const uint row = tid.y;
    const uint col = tid.x;
    for (uint k = 0; k < dim; k += 8) {
        simdgroup_load(ma, a + row * dim + k, dim);
        simdgroup_load(mb, b + k * dim + col, dim);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    simdgroup_store(acc, out + row * dim + col, dim);
    (void)lane;
}
