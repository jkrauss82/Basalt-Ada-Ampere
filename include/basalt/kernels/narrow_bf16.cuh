// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 (or f16x2) for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// Below sm_89 neither cvt exists (the FP8 conversions came with Ada), so E4M3 codes go to f32 by exact integer
// reconstruction (`e4m3_f32_bits`) and widen the same way; E2M1 has always had its integer route.  A product that
// multiplies on the f16 tensor cores instead takes the codes as f16x2 (`e4m3x2_f16x2`, `ue4m3_f16x2`), the same
// reconstruction below sm_89.  tests/kernels/narrow_bf16_parity.cu compares the ways on every input.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000)
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
}

/// an E4M3 byte as the f32 of its exact value (E4M3 normals (1 + m/8) x 2^(e - 7), e = 15 with m < 7 included, up to
/// 448; a subnormal m x 2^-9 normalised by hand; 0x7F / 0xFF the f32 NaN) by exact integer reconstruction.
__device__ __forceinline__ unsigned e4m3_f32_bits(unsigned v) {
    const unsigned s = (v >> 7) & 1u, e = (v >> 3) & 0xfu, m = v & 7u;
    if (e == 0u && m == 0u) return s << 31;                                      // +/- 0
    if (e == 0u) {                                                               // m x 2^-9: value = 2^p (1 + (m - 2^p) / 2^p)
        const unsigned p = m >= 4u ? 2u : m >= 2u ? 1u : 0u;
        return (s << 31) | ((118u + p) << 23) | ((m - (1u << p)) << (23 - p));
    }
    if (e == 0xfu && m == 7u) return (s << 31) | 0x7fc00000u;                    // E4M3's NaN
    return (s << 31) | ((e + 120u) << 23) | (m << 20);                            // (1 + m/8) x 2^(e - 7)
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through exact integer reconstruction -
/// no FP8 conversion exists below sm_89.  Every E4M3 value is exact in bf16, so widening the f32s is a no-op and the
/// bits are via_f16's.
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_int(unsigned x) {
    unsigned f[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) f[half] = e4m3_f32_bits((x >> (8 * half)) & 0xffu);
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(__uint_as_float(f[1])), "f"(__uint_as_float(f[0])));
    return h;
}

/// two E4M3 bytes as f16x2 through the same reconstruction - no FP8 conversion exists below sm_89, and every E4M3
/// value is exact in f16 too, so the bits are via_f16's (narrow_bf16_parity checks that for every input).
__device__ __forceinline__ unsigned e4m3x2_f16x2_via_int(unsigned x) {
    unsigned f[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) f[half] = e4m3_f32_bits((x >> (8 * half)) & 0xffu);
    unsigned h;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(__uint_as_float(f[1])), "f"(__uint_as_float(f[0])));
    return h;
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
#else
    auto nibble_bf16 = [](unsigned c) -> unsigned {
        const unsigned m = c & 7u;
        const unsigned hi = m == 0u ? 0u : (m < 4u ? 0x3F00u : 0x4000u);
        const unsigned lo = m >= 2u ? ((m & 3u) << 6) : 0u;
        return ((c & 8u) << 12) | hi | lo;
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xffu;
        h[i] = nibble_bf16(b & 0xfu) | (nibble_bf16(b >> 4) << 16);
    }
#endif
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    return e4m3x2_bf16x2_via_int(x);   // no FP8 conversion below Ada: exact integer reconstruction
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// two E4M3 bytes as f16x2 (exact): the FP8 conversion where it exists, the reconstruction below sm_89
__device__ __forceinline__ unsigned e4m3x2_f16x2(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    return e4m3x2_f16x2_via_int(x);   // no FP8 conversion below Ada: exact integer reconstruction
#else
    unsigned h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((unsigned short) x));
    return h;
#endif
}

/// the UE4M3 scale byte in both halves of the result as the same f16, positive and a NaN's as zero: a dense W4A4
/// product's scale operand (prefill/fp4_dense_ada.cuh, where this was cvt.rn.f16x2.e4m3x2 with this same clamp).
__device__ __forceinline__ unsigned ue4m3_f16x2(unsigned sb) {
    const unsigned b = sb & 0xffu;
    unsigned d = e4m3x2_f16x2(b | (b << 8));
    asm("{ .reg .b32 z; mov.b32 z, 0; and.b32 %0, %0, 0x7FFF7FFF; max.f16x2 %0, %0, z; }" : "+r"(d));
    return d;
}

/// two bf16x2 words multiplied elementwise, rounding to nearest even
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    const float fa0 = __uint_as_float((a & 0xffffu) << 16);
    const float fa1 = __uint_as_float(a & 0xffff0000u);
    const float fb0 = __uint_as_float((b & 0xffffu) << 16);
    const float fb1 = __uint_as_float(b & 0xffff0000u);
    unsigned d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(fa1 * fb1), "f"(fa0 * fb0));
    return d;
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = bf16x2_mul(t[i], sc);
#endif
}

/// a group of 16 E2M1 codes (w.x then w.y, the low nibble first) times its one E4M3 scale byte, as eight bf16x2 (exact).
/// Where the codes have no conversion instruction: the eight magnitudes times the scale are made once as two tables of
/// bytes, and byte permutes pick four values at a time.  The bits are e2m1x8_bf16x2_scaled's.
__device__ __forceinline__ void e2m1x16_bf16x2_scaled(uint2 w, unsigned scale, unsigned (&h)[8]) {
#if BASALT_CVT_BF16X2_NARROW
    const unsigned sc = e4m3x2_bf16x2(scale | (scale << 8));
    e2m1x8_bf16x2_scaled(w.x, sc, *reinterpret_cast<unsigned(*)[4]>(h));
    e2m1x8_bf16x2_scaled(w.y, sc, *reinterpret_cast<unsigned(*)[4]>(h + 4));
#else
    float s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    s = __uint_as_float(e4m3_f32_bits(scale));   // no FP8 conversion below Ada: exact integer reconstruction
#else
    unsigned f;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"((unsigned short) scale));
    asm("{ .reg .f16 l, u; mov.b32 {l, u}, %1; cvt.f32.f16 %0, l; }" : "=f"(s) : "r"(f));
#endif
    // magnitudes 0, .5 | 1, 1.5 | 2, 3 | 4, 6 as bf16 pairs; a doubling is one exponent step (none of a zero scale)
    const unsigned one = __float_as_uint(s) >> 16, step = s == 0.0f ? 0u : 0x00800080u;
    const unsigned t23 = one | (__float_as_uint(s * 1.5f) & 0xffff0000u);
    const unsigned t01 = (one - (step & 0xffffu)) << 16, t45 = t23 + step, t67 = t45 + step;
    const unsigned lo0 = __byte_perm(t01, t23, 0x6420), lo1 = __byte_perm(t45, t67, 0x6420);
    const unsigned hi0 = __byte_perm(t01, t23, 0x7531), hi1 = __byte_perm(t45, t67, 0x7531);
    const unsigned v[4] = {w.x, w.x >> 16, w.y, w.y >> 16};
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // four codes: their low bytes, their high bytes with the sign, then interleaved
        const unsigned m = v[i] & 0x7777u;
        const unsigned lo = __byte_perm(lo0, lo1, m);
        const unsigned hi = __byte_perm(hi0, hi1, m) | __byte_perm(0u, 0x80808080u, (v[i] >> 1) & 0x4444u);
        h[2 * i] = __byte_perm(lo, hi, 0x5140);
        h[2 * i + 1] = __byte_perm(lo, hi, 0x7362);
    }
#endif
}

}  // namespace basalt::kernels
