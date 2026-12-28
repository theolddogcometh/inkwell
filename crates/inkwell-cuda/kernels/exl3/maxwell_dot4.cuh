#pragma once

#include <cstdint>

// Four-way packed-byte dot product. Pascal sm_61+ uses dp4a. Maxwell sm_50
// has no dp4a; PTX vmad with byte selectors lowers to VMAD.S8/U8 and is
// available from sm_20. Host and unknown arches keep the scalar form.

__device__ __forceinline__ int inkwell_dp4a_s32(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__CUDA_ARCH__)
    int d = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(d)
        : "r"(a), "r"(b));
    return d;
#else
    const auto* a8 = reinterpret_cast<const signed char*>(&a);
    const auto* b8 = reinterpret_cast<const signed char*>(&b);
    return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
#endif
}

__device__ __forceinline__ unsigned inkwell_dp4a_u32(unsigned a, unsigned b, unsigned c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    unsigned d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#elif defined(__CUDA_ARCH__)
    unsigned d = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(d)
        : "r"(a), "r"(b));
    return d;
#else
    return c + (a & 255u) * (b & 255u) + ((a >> 8) & 255u) * ((b >> 8) & 255u)
        + ((a >> 16) & 255u) * ((b >> 16) & 255u) + ((a >> 24) & 255u) * ((b >> 24) & 255u);
#endif
}
