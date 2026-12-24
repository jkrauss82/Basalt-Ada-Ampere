// tests/kernels/narrow_bf16_parity.cu - the FP8 E4M3 and FP4 E2M1 conversions to bf16x2 (basalt/kernels/narrow_bf16.cuh)
// against the f16 route the header takes before CUDA 13.2, the pre-Ada integer route, and the host's values: every pair
// of E4M3 bytes, and every E2M1 byte at every UE4M3 scale byte in each byte of the word, bit for bit, NaNs included
// (their bits against the other routes; the host only says NaN).  The same for the codes as f16x2, which the
// f16-tensor-core dense products take (e4m3x2_f16x2 and its scale operand ue4m3_f16x2).  Built with CUDA 13.2 or later
// this checks the direct instruction against the fallback; built with 13.0 or 13.1 the selected route is the f16
// fallback, and this checks the integer route (what an sm_86 build's F8 windows and FP4 dense products use) against it
// and the host values.  Exit 77 without a GPU.
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/narrow_bf16.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kN = 1 << 16;

// i: two E4M3 bytes - the selected route, the f16 route, the pre-Ada integer route
__global__ void e4m3(unsigned* got, unsigned* alt, unsigned* soft) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    got[i] = bk::e4m3x2_bf16x2(i);
    alt[i] = bk::e4m3x2_bf16x2_via_f16(i);
    soft[i] = bk::e4m3x2_bf16x2_via_int(i);
}

// i: two E4M3 bytes - the selected route and the pre-Ada integer route, both to f16x2; below 256 also the dense
// product's scale operand for the byte i
__global__ void e4m3_f16(unsigned* got, unsigned* alt, unsigned* dup) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    got[i] = bk::e4m3x2_f16x2(i);
    alt[i] = bk::e4m3x2_f16x2_via_int(i);
    if (i < 256u) dup[i] = bk::ue4m3_f16x2(i);
}

// the word for i: byte k is the low byte of i plus 37 k, so every byte position sees all 256 values; the high byte of i
// is the UE4M3 scale
__host__ __device__ unsigned e2m1_word(unsigned i) {
    unsigned w = 0;
    for (int k = 0; k < 4; ++k) w |= ((i + 37u * k) & 0xffu) << (8 * k);
    return w;
}

__global__ void e2m1(unsigned* got, unsigned* alt) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned s = i >> 8;
    const unsigned sc = bk::e4m3x2_bf16x2(s | (s << 8));
    unsigned h[4], t[4];
    bk::e2m1x8_bf16x2_scaled(e2m1_word(i), sc, h);
    bk::e2m1x8_bf16x2_via_f16(e2m1_word(i), t);
    for (int k = 0; k < 4; ++k) {
        const unsigned d = bk::bf16x2_mul(t[k], bk::e4m3x2_bf16x2_via_f16(s | (s << 8)));
        got[4 * i + k] = h[k];
        alt[4 * i + k] = d;
    }
}

__global__ void kv4_decode(unsigned* got) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 v = bk::kv4_decode8(e2m1_word(i), i >> 8);
    got[4 * i + 0] = v.x;
    got[4 * i + 1] = v.y;
    got[4 * i + 2] = v.z;
    got[4 * i + 3] = v.w;
}

// the same words as a group's first and second half under one scale, through the group's table
__global__ void e2m1_group(unsigned* got, unsigned* alt) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned s = i >> 8, w = e2m1_word(i);
    const unsigned sc = bk::e4m3x2_bf16x2(s | (s << 8));
    unsigned h[8], t[4];
    bk::e2m1x16_bf16x2_scaled(make_uint2(w, ~w), s, h);
    bk::e2m1x8_bf16x2_scaled(w, sc, t);
    for (int k = 0; k < 4; ++k) got[4 * i + k] = h[k], alt[4 * i + k] = t[k];
    bk::e2m1x8_bf16x2_scaled(~w, sc, t);
    for (int k = 0; k < 4; ++k)
        if (h[4 + k] != t[k]) got[4 * i + k] = ~alt[4 * i + k];   // a second half that differs shows as a failure
}

float e4m3f(unsigned b) {
    __nv_fp8_e4m3 v;
    const uint8_t u = (uint8_t) b;
    std::memcpy(&v, &u, 1);
    return (float) v;
}
float e2m1f(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
bool bf16_nan(unsigned h) { return (h & 0x7f80u) == 0x7f80u && (h & 0x7fu); }
// the bf16 bits of v, which bf16 holds exactly
unsigned bf16_of(float v) {
    unsigned u;
    std::memcpy(&u, &v, 4);
    return u >> 16;
}
bool f16_nan(unsigned h) { return (h & 0x7c00u) == 0x7c00u && (h & 0x3ffu); }
// the f16 bits of a normal v, which f16 holds exactly (every E4M3 value from 2^-9 to 448 does)
unsigned f16_of(float v) {
    unsigned u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) == 0u) return u >> 16;   // +/- 0 has no biased exponent to rebias
    const unsigned s = u >> 31, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    return (s << 15) | ((e - 112u) << 10) | (m >> 13);   // f16 = (e - 127 + 15) x 2^mantissa
}

int fails = 0;
// one half: the two routes' bits equal, and the host's value (a NaN only as a NaN)
void check(const char* what, unsigned in, int half, unsigned got, unsigned alt, float want) {
    const unsigned g = (got >> (16 * half)) & 0xffffu, a = (alt >> (16 * half)) & 0xffffu;
    const bool ok = g == a && (want != want ? bf16_nan(g) : g == bf16_of(want));
    if (!ok && fails++ < 8)
        std::printf("FAIL %s input 0x%x half %d: direct 0x%04x, via f16 0x%04x, host 0x%04x\n", what, in, half, g, a,
                    bf16_of(want));
}

// one half of the e4m3 sweep: the selected, the f16 and the integer routes' bits equal, and the host's value (a NaN
// only as a NaN)
void check3(const char* what, unsigned in, int half, unsigned got, unsigned alt, unsigned soft, float want) {
    const unsigned g = (got >> (16 * half)) & 0xffffu, a = (alt >> (16 * half)) & 0xffffu;
    const unsigned s = (soft >> (16 * half)) & 0xffffu;
    const bool ok = g == a && g == s && (want != want ? bf16_nan(g) : g == bf16_of(want));
    if (!ok && fails++ < 8)
        std::printf("FAIL %s input 0x%x half %d: selected 0x%04x, via f16 0x%04x, via int 0x%04x, host 0x%04x\n", what,
                    in, half, g, a, s, bf16_of(want));
}

// one half of the e4m3 f16 sweep: the selected and the integer routes' bits equal, and the host's value as f16 (a NaN
// only as a NaN)
void checkf(const char* what, unsigned in, int half, unsigned got, unsigned soft, float want) {
    const unsigned g = (got >> (16 * half)) & 0xffffu, s = (soft >> (16 * half)) & 0xffffu;
    const bool ok = g == s && (want != want ? f16_nan(g) : g == f16_of(want));
    if (!ok && fails++ < 8)
        std::printf("FAIL %s input 0x%x half %d: selected 0x%04x, via int 0x%04x, host 0x%04x\n", what, in, half, g, s,
                    f16_of(want));
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    unsigned *got, *alt, *soft;
    if (cudaMalloc(&got, 4 * kN * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&alt, 4 * kN * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&soft, kN * sizeof(unsigned)) != cudaSuccess)
        return 77;
    std::vector<unsigned> g(4 * kN), a(4 * kN), s(4 * kN);

    e4m3<<<kN / 256, 256>>>(got, alt, soft);
    if (cudaMemcpy(g.data(), got, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(a.data(), alt, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(s.data(), soft, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e4m3 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i)
        for (int half = 0; half < 2; ++half) check3("e4m3x2", i, half, g[i], a[i], s[i], e4m3f(i >> (8 * half)));
    std::printf("e4m3x2: NaN 0x7f -> 0x%04x, 0xff -> 0x%04x\n", g[0x7f] & 0xffffu, g[0xff] & 0xffffu);

    e4m3_f16<<<kN / 256, 256>>>(got, alt, soft);
    if (cudaMemcpy(g.data(), got, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(a.data(), alt, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(s.data(), soft, 256 * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e4m3 f16 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i)
        for (int half = 0; half < 2; ++half) checkf("e4m3x2 f16", i, half, g[i], a[i], e4m3f(i >> (8 * half)));
    // the dense product's scale operand: both halves the same positive f16 of the byte, its NaN as zero
    for (unsigned b = 0; b < 256u; ++b) {
        const unsigned lo = s[b] & 0xffffu, hi = (s[b] >> 16) & 0xffffu;
        const float v = e4m3f(b & 0x7fu);
        const unsigned want = v != v ? 0u : f16_of(v);
        if ((lo != hi || lo != want) && fails++ < 8)
            std::printf("FAIL ue4m3_f16x2 input 0x%02x: 0x%04x / 0x%04x, want 0x%04x\n", b, lo, hi, want);
    }
    std::printf("e4m3x2 f16: NaN 0x7f -> 0x%04x, its scale operand 0x%04x\n", g[0x7f] & 0xffffu, s[0x7f] & 0xffffu);

    e2m1<<<kN / 256, 256>>>(got, alt);
    if (cudaMemcpy(g.data(), got, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(a.data(), alt, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e2m1 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i) {
        const float sc = e4m3f(i >> 8);
        const unsigned w = e2m1_word(i);
        for (int k = 0; k < 4; ++k)
            for (int half = 0; half < 2; ++half)
                check("e2m1x8 scaled", i, half, g[4 * i + k], a[4 * i + k], e2m1f(w >> (8 * k + 4 * half)) * sc);
    }

    kv4_decode<<<kN / 256, 256>>>(got);
    if (cudaMemcpy(g.data(), got, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: kv4_decode kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i) {
        const float sc = e4m3f(i >> 8);
        const unsigned w = e2m1_word(i);
        for (int k = 0; k < 4; ++k)
            for (int half = 0; half < 2; ++half) {
                const unsigned gh = (g[4 * i + k] >> (16 * half)) & 0xffffu;
                const float want = e2m1f(w >> (8 * k + 4 * half)) * sc;
                const bool ok = want != want ? ((gh & 0x7c00u) == 0x7c00u && (gh & 0x03ffu) != 0)
                                             : gh == __half_as_ushort(__float2half_rn(want));
                if (!ok && fails++ < 8)
                    std::printf("FAIL kv4_decode8 input 0x%x k %d half %d: got 0x%04x, host 0x%04x\n", i, k, half, gh,
                                (unsigned) __half_as_ushort(__float2half_rn(want)));
            }
    }
    // the group's table (scales as a pack has them: finite, positive)
    e2m1_group<<<kN / 256, 256>>>(got, alt);
    if (cudaMemcpy(g.data(), got, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(a.data(), alt, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e2m1 group kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < (0x7fu << 8); ++i)
        for (int k = 0; k < 4; ++k)
            for (int half = 0; half < 2; ++half)
                check("e2m1x16 scaled", i, half, g[4 * i + k], a[4 * i + k], e2m1f(e2m1_word(i) >> (8 * k + 4 * half)) * e4m3f(i >> 8));

    std::printf("%s (%s): %d failures\n", fails ? "FAIL" : "OK",
                BASALT_CVT_BF16X2_NARROW ? "the direct cvt against the f16 and integer routes" : "the f16 route against the integer route",
                fails);
    return fails ? 1 : 0;
}
