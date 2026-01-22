//
//  Kernels.metal
//  YanGPULab
//
//  Created by Yan Xu on 2026-01-22.
//

#include <metal_stdlib>

using namespace metal;

kernel void vector_add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = a[id] + b[id];
    }
}

kernel void reduce_sum_8(device const float* a [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]]) {
    threadgroup float scratch[8];
    
    float x = (tid < n) ? a[tid] : 0.0f;
    scratch[tid] = x;
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    for (uint stride = tpg / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        out[0] = scratch[0];
    }
}

kernel void reduce_sum_partials_256(device const float* a [[buffer((0))]], device float* partials [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint TPG = 256;
    
    threadgroup float scratch[TPG];
    
    uint start = tg_id * TPG;
    uint idx = start + tid;
    
    float x = (idx < n) ? a[idx] : 0.0f;
    scratch[tid] = x;
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    for (uint stride = TPG / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        partials[tg_id] = scratch[0];
    }
}

kernel void reduce_sum_partials_strided(device const float* a [[buffer(0)]], device float* partials [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]], uint tg_id [[threadgroup_position_in_grid]], uint tpg [[threads_per_threadgroup]], uint grid_threads [[threads_per_grid]]) {
    threadgroup float scratch[256];
    
    uint global_id = tg_id * tpg + tid;
    
    float local_sum = 0.0f;
    for (uint idx = global_id; idx < n; idx += grid_threads) {
        local_sum += a[idx];
    }
    
    scratch[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    for (uint stride = tpg / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    
    if (tid == 0) {
        partials[tg_id] = scratch[0];
    }
}
