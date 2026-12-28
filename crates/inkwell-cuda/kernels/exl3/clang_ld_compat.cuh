#pragma once

// Clang 18 through 20 skip NVIDIA sm_32_intrinsics.h and do not declare
// __ldcs/__ldcg. CUDA 12 headers and later Clang releases do. These
// overloads cover the types Inkwell actually loads. nvcc keeps the
// toolkit declarations.
//
// Host and device passes both parse the kernels, so each overload is
// marked __host__ __device__. The device path emits the cache-hint PTX;
// the host path is a plain load used only for type checking.

#if defined(__clang__) && !defined(__ldcs)

__host__ __device__ __forceinline__ unsigned int __ldcs(const unsigned int* ptr) {
#if defined(__CUDA_ARCH__)
    unsigned int value;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
    return value;
#else
    return *ptr;
#endif
}

__host__ __device__ __forceinline__ uint2 __ldcs(const uint2* ptr) {
#if defined(__CUDA_ARCH__)
    uint2 value;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(value.x), "=r"(value.y)
                 : "l"(ptr));
    return value;
#else
    return *ptr;
#endif
}

__host__ __device__ __forceinline__ float __ldcg(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float value;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
    return value;
#else
    return *ptr;
#endif
}

#endif
