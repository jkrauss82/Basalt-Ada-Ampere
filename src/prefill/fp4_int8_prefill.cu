// src/prefill/fp4_int8_prefill.cu - see include/basalt/prefill/fp4_int8_prefill.hpp.
// Ported from ninfer's w4_cublas_prefill.cu (df739faf9), adapted to our NVFP4 planes and fp32 rows:
// the planes are the same block_scale_k16_m128x4_v1 layout (codes [row][K/2], a 512-byte scale tile
// per 128 rows), the tensor scale is a device float, and the chunk's rows are FP32, not BF16.
#include "basalt/prefill/fp4_int8_prefill.hpp"

#include "basalt/core/cuda_cc.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>

namespace basalt::prefill::fp4_int8 {
namespace {

constexpr int kGroup = 64;        // the channel scales' groups: a channel scale per value, grouped for the row bound
constexpr float kBalanceAlpha = 0.6F;
constexpr int kThreads = 256;
constexpr int kWeightSamples = 256;
constexpr int kTokenSamples = 2048;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("fp4 int8 prefill: ") + what + ": " + cudaGetErrorString(e));
}
void check_blas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("fp4 int8 prefill: cuBLAS ") + what + ": " + std::to_string((int) s));
}

constexpr float kIntegerShift = 12582912.0F;  // 1.5 * 2^23: a float up to 2^22 added to it rounds to the nearest integer
__device__ __forceinline__ std::uint32_t nearest_integer(float value) { return __float_as_uint(value + kIntegerShift); }
__device__ __forceinline__ float small_integer_as_float(int value) {
    return __uint_as_float(__float_as_uint(kIntegerShift) + static_cast<unsigned>(value)) - kIntegerShift;
}

// The channel scales of word w's eight columns, in two loads.
struct WordScales {
    float4 half[2];
    __device__ __forceinline__ WordScales(const float* channel_scale, int w)
        : half{reinterpret_cast<const float4*>(channel_scale)[2 * w], reinterpret_cast<const float4*>(channel_scale)[2 * w + 1]} {}
    __device__ __forceinline__ float operator[](int j) const {
        const float4& f = half[j >> 2];
        return (j & 3) == 0 ? f.x : (j & 3) == 1 ? f.y : (j & 3) == 2 ? f.z : f.w;
    }
};

// An unsigned E4M3 block scale as FP32.
__device__ __forceinline__ float e4m3_scale(std::uint8_t storage) {
    const std::uint32_t exponent = storage >> 3, mantissa = storage & 7u;
    return exponent != 0 ? __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20))
                         : static_cast<float>(mantissa) * 0.001953125F;
}
// Twice the magnitude of an E2M1 code: 0, 1, 2, 3, 4, 6, 8 or 12.
__device__ __forceinline__ float e2m1_doubled_magnitude(std::uint32_t code) {
    return small_integer_as_float(static_cast<int>((0xC8643210u >> (4u * (code & 7u))) & 15u));
}

// One block for a row of each `stride` of an NVFP4 plane: the largest magnitude of its values times
// their channel scales, then the row as int8 against that magnitude. The tensor scale goes into the
// row scale. `out` holds the sampled rows at blockIdx.x, in row order.
__global__ void nvfp4_row_to_int8(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                                  const float* __restrict__ w_scale, int k, int stride,
                                  const float* __restrict__ channel_scale, std::int8_t* __restrict__ out,
                                  float* __restrict__ row_scale) {
    const int row = static_cast<int>(blockIdx.x * stride + ((blockIdx.x * 2654435769u) >> 16) % static_cast<unsigned>(stride));
    const auto* c_row = reinterpret_cast<const std::uint32_t*>(codes + static_cast<std::size_t>(row) * (k / 2));
    std::int8_t* o_row = out + static_cast<std::size_t>(blockIdx.x) * k;
    // A 512-byte scale tile holds 128 rows by four 16-column groups, rows 32 apart side by side.
    const std::uint8_t* s_row = scales + static_cast<std::size_t>(row / 128) * (k / 64) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4;
    const auto block_scale = [&](int group) {
        return 0.5F * e4m3_scale(s_row[static_cast<std::size_t>(group >> 2) * 512 + (group & 3)]);
    };
    const int words = k / 8;
    __shared__ float s_max[kThreads / 32];
    float local = 0.0F;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const std::uint32_t packed = c_row[w];
        const WordScales channel(channel_scale, w);
        float peak = 0.0F;
#pragma unroll
        for (int j = 0; j < 8; ++j) peak = fmaxf(peak, e2m1_doubled_magnitude(packed >> (4 * j)) * channel[j]);
        local = fmaxf(local, peak * block_scale(w / 2));
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = local;
    __syncthreads();
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float peak = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) peak = fmaxf(peak, s_max[w]);
        s_scale = peak > 0.0F ? peak / 127.0F : 1.0F;
        row_scale[blockIdx.x] = s_scale * (*w_scale > 0.0F ? *w_scale : 1.0F);
    }
    __syncthreads();
    const float inv = 1.0F / s_scale;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const std::uint32_t packed = c_row[w];
        const WordScales channel(channel_scale, w);
        const float block = block_scale(w / 2) * inv;
        std::uint32_t bytes[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const std::uint32_t code = packed >> (4 * j);
            const float magnitude = e2m1_doubled_magnitude(code) * block * channel[j];
            const float value = __uint_as_float(__float_as_uint(magnitude) ^ ((code & 8u) << 28));
            bytes[j / 4] |= (nearest_integer(value) & 0xffu) << (8 * (j % 4));
        }
        auto* o_word = reinterpret_cast<std::uint32_t*>(o_row + w * 8);
        o_word[0] = bytes[0];
        o_word[1] = bytes[1];
    }
}

__global__ void fill_ones(float* __restrict__ out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = 1.0F;
}

// The largest magnitude of row blockIdx.x * stride of x.
__global__ void row_peak(const float* __restrict__ x, int k, int stride, float* __restrict__ peak) {
    const float* row = x + static_cast<std::size_t>(blockIdx.x) * stride * k;
    __shared__ float s_max[kThreads / 32];
    float local = 0.0F;
    for (int j = threadIdx.x; j < k; j += kThreads) local = fmaxf(local, fabsf(row[j]));
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float most = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) most = fmaxf(most, s_max[w]);
        peak[blockIdx.x] = most;
    }
}

// sum[j] += (x[j] / peak)^2 of `rows` rows of x, `stride` apart, in units of 2^-40.
__global__ void channel_energy(const float* __restrict__ x, int k, int rows, int stride, const float* __restrict__ peak,
                               unsigned long long* __restrict__ sum) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    float energy = 0.0F;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const float value = x[static_cast<std::size_t>(r) * stride * k + j];
        const float share = peak[r] > 0.0F ? value / peak[r] : 0.0F;
        energy += share * share;
    }
    atomicAdd(sum + j, static_cast<unsigned long long>(energy * 1099511627776.0F));
}

// sum[j] += w8[j]^2 of `rows` rows.
__global__ void column_energy(const std::int8_t* __restrict__ w8, int k, int rows, unsigned* __restrict__ sum) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    unsigned energy = 0;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const int value = w8[static_cast<std::size_t>(r) * k + j];
        energy += static_cast<unsigned>(value * value);
    }
    atomicAdd(sum + j, energy);
}

// RMS(x[j]) / RMS(w[j]). A channel all but dead counts as one unit of 2^-40 a row in x and as half a step in w.
__global__ void channel_ratio(const unsigned long long* __restrict__ x_energy, int x_rows, const unsigned* __restrict__ w_energy,
                              int w_rows, int k, float* __restrict__ ratio) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const float x = (static_cast<float>(x_energy[j]) * 0x1p-40F) / static_cast<float>(x_rows);
    const float w = static_cast<float>(w_energy[j]) / static_cast<float>(w_rows);
    ratio[j] = sqrtf((x + 0x1p-40F) / (w + 0.25F));
}

// A sum of logs rather than a product: k is thousands of terms and the product underflows. One block,
// and a tree rather than an atomic, because this has to be reproducible: an atomic's order would move
// every channel scale and through it every rounding decision in the quantiser.
__global__ void channel_log_sum(const float* __restrict__ ratio, int k, float* __restrict__ log_sum) {
    __shared__ float partial[kThreads];
    float sum = 0.0F;
    for (int j = static_cast<int>(threadIdx.x); j < k; j += kThreads) sum += logf(fmaxf(ratio[j], 1e-20F));
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) *log_sum = partial[0];
}

__global__ void channel_scales(const float* __restrict__ ratio, const float* __restrict__ log_sum, int k, float alpha,
                               float* __restrict__ scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    const float geo = __expf(*log_sum / static_cast<float>(k));
    scale[j] = __powf(fmaxf(ratio[j], 1e-20F) / fmaxf(geo, 1e-20F), alpha);
}

// One block per token: the absmax of x[j] / channel_scale[j] over the row, then the row as int8.
__global__ void quantise_tokens(const float* __restrict__ x, int k, const float* __restrict__ channel_scale,
                                std::int8_t* __restrict__ out, float* __restrict__ token_scale) {
    const int token = blockIdx.x;
    const float* x_col = x + static_cast<std::size_t>(token) * k;
    std::int8_t* o_col = out + static_cast<std::size_t>(token) * k;
    __shared__ float s_absmax[kThreads / 32];
    float local = 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) local = fmaxf(local, fabsf(x_col[i] / channel_scale[i]));
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    if ((threadIdx.x & 31) == 0) s_absmax[threadIdx.x >> 5] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float absmax = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) absmax = fmaxf(absmax, s_absmax[w]);
        s_absmax[0] = absmax;
        token_scale[token] = absmax > 0.0F ? absmax / 127.0F : 1.0F;
    }
    __syncthreads();
    const float inv = s_absmax[0] > 0.0F ? 127.0F / s_absmax[0] : 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads)
        o_col[i] = static_cast<std::int8_t>(fminf(fmaxf(rintf(x_col[i] / channel_scale[i] * inv), -127.0F), 127.0F));
}

// cells [tokens][n]: the GEMM's int32 sums become their FP32 products in place.
__global__ void rescale_epilogue(float* __restrict__ cells, const float* __restrict__ row_scale,
                                 const float* __restrict__ token_scale, int n, int tokens) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::size_t>(n) * tokens) return;
    const int row = static_cast<int>(index % n);
    const int token = static_cast<int>(index / n);
    cells[index] = static_cast<float>(__float_as_int(cells[index])) * row_scale[row] * token_scale[token];
}

__device__ __forceinline__ float silu(float v) { return v / (1.0F + __expf(-v)); }

// hidden [tokens][F] = silu(gate) * up from the int32 sums of the gate and up products, `c` [tokens][2F]
// with ld 2F (gate rows 0 .. F, up rows F .. 2F).
__global__ void swiglu_epilogue(const int* __restrict__ c, const float* __restrict__ row_scale_gate,
                                const float* __restrict__ row_scale_up, const float* __restrict__ token_scale, int F,
                                int tokens, float* __restrict__ hidden) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::size_t>(F) * tokens) return;
    const int row = static_cast<int>(index % F);
    const int token = static_cast<int>(index / F);
    const float ts = token_scale[token];
    const float gate = static_cast<float>(c[static_cast<std::size_t>(token) * 2 * F + row]) * row_scale_gate[row] * ts;
    const float up = static_cast<float>(c[static_cast<std::size_t>(token) * 2 * F + F + row]) * row_scale_up[row] * ts;
    hidden[index] = silu(gate) * up;
}

struct ScaleScratch {
    unsigned long long* x_energy;
    unsigned* w_energy;
    float* ratio;
    float* peak;
    float* reduction;
    static std::size_t bytes(std::size_t k) {
        return k * (sizeof(unsigned long long) + sizeof(unsigned) + sizeof(float)) + (kTokenSamples + 1) * sizeof(float);
    }
    explicit ScaleScratch(void* at, std::size_t k)
        : x_energy(static_cast<unsigned long long*>(at)),
          w_energy(reinterpret_cast<unsigned*>(x_energy + k)),
          ratio(reinterpret_cast<float*>(w_energy + k)),
          peak(ratio + k),
          reduction(peak + kTokenSamples) {}
};

}  // namespace

bool enabled() {
#if BASALT_CUDA_CC >= 90
    return false;
#else
    const char* env = std::getenv("BASALT_INT8_PREFILL");
    return !env || std::string(env) != "0";
#endif
}

bool eligible(int64_t rows, int64_t K) { return rows > 128 && rows % 128 == 0 && K % 64 == 0 && K >= 64; }

std::size_t scratch_bytes(int64_t K) { return ScaleScratch::bytes(static_cast<std::size_t>(K)); }

void write_matrix(int8_t* values, float* row_scale, float* channel_scale, void* scratch, const void* w,
                  const float* w_scale, const float* x, int64_t rows, int64_t K, int64_t tokens, cudaStream_t st) {
    if (!eligible(rows, K) || tokens <= 0) throw std::runtime_error("fp4 int8 prefill: write of an ineligible shape");
    const int k = static_cast<int>(K);
    const auto* codes = static_cast<const std::uint8_t*>(w);
    const auto* scales = codes + static_cast<std::size_t>(rows) * k / 2;  // the planes' scale tile follows the codes
    const auto write_row = [&](int stride) {
        nvfp4_row_to_int8<<<static_cast<unsigned>(rows / stride), kThreads, 0, st>>>(codes, scales, w_scale, k, stride,
                                                                                     channel_scale, values, row_scale);
        check(cudaGetLastError(), "nvfp4_row_to_int8");
    };
    const ScaleScratch s(scratch, static_cast<std::size_t>(k));
    check(cudaMemsetAsync(s.x_energy, 0, static_cast<std::size_t>(k) * (sizeof(*s.x_energy) + sizeof(*s.w_energy)), st),
          "scratch zero");
    const auto blocks = static_cast<unsigned>((k + 255) / 256);
    const auto channel_grid = [&](int rows_, int slices) { return dim3(blocks, static_cast<unsigned>(std::min(rows_, slices))); };
    // The sampled rows of the matrix as they are, in the place of its first ones.
    const int w_stride = std::max(rows / kWeightSamples, static_cast<int64_t>(1));
    const int w_rows = static_cast<int>(rows / w_stride);
    fill_ones<<<blocks, 256, 0, st>>>(channel_scale, k);
    write_row(w_stride);
    column_energy<<<channel_grid(w_rows, 16), 256, 0, st>>>(values, k, w_rows, s.w_energy);
    const int x_stride = static_cast<int>((tokens + kTokenSamples - 1) / kTokenSamples);
    const int x_rows = static_cast<int>((tokens + x_stride - 1) / x_stride);
    row_peak<<<static_cast<unsigned>(x_rows), kThreads, 0, st>>>(x, k, x_stride, s.peak);
    channel_energy<<<channel_grid(x_rows, 64), 256, 0, st>>>(x, k, x_rows, x_stride, s.peak, s.x_energy);
    channel_ratio<<<blocks, 256, 0, st>>>(s.x_energy, x_rows, s.w_energy, w_rows, k, s.ratio);
    channel_log_sum<<<1, kThreads, 0, st>>>(s.ratio, k, s.reduction);
    channel_scales<<<blocks, 256, 0, st>>>(s.ratio, s.reduction, k, kBalanceAlpha, channel_scale);
    check(cudaGetLastError(), "channel scales");
    write_row(1);
    check(cudaGetLastError(), "nvfp4_row_to_int8");
}

void multiply(const int8_t* values, const float* row_scale, const float* channel_scale, const float* x, float* out,
              int64_t rows, int64_t K, int64_t tokens, int64_t ld, bool rescale, int8_t* x8, float* token_scale,
              cublasContext* blas, cudaStream_t st) {
    if (!blas) throw std::runtime_error("fp4 int8 prefill: no cuBLAS handle");
    const int n = static_cast<int>(rows), k = static_cast<int>(K), t = static_cast<int>(tokens);
    quantise_tokens<<<static_cast<unsigned>(t), kThreads, 0, st>>>(x, k, channel_scale, x8, token_scale);
    check(cudaGetLastError(), "quantise_tokens");
    check_blas(cublasSetStream(reinterpret_cast<cublasHandle_t>(blas), st), "cublasSetStream");
    check_blas(cublasSetPointerMode(reinterpret_cast<cublasHandle_t>(blas), CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
    const int alpha = 1, beta = 0;
    // The int32 sums take the place of the FP32 products they become (ld == rows, or the full 2F for the SwiGLU pair).
    check_blas(cublasGemmEx(reinterpret_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha, values,
                            CUDA_R_8I, k, x8, CUDA_R_8I, k, &beta, out, CUDA_R_32I, static_cast<int>(ld),
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx");
    if (rescale) {
        const auto blocks = static_cast<unsigned>((static_cast<std::size_t>(n) * t + 255) / 256);
        rescale_epilogue<<<blocks, 256, 0, st>>>(out, row_scale, token_scale, n, t);
        check(cudaGetLastError(), "rescale_epilogue");
    }
}

void swiglu(const int* c, const float* row_scale_gate, const float* row_scale_up, const float* token_scale, int64_t F,
            int64_t tokens, float* hidden, cudaStream_t st) {
    const auto blocks = static_cast<unsigned>((static_cast<std::size_t>(F) * tokens + 255) / 256);
    swiglu_epilogue<<<blocks, 256, 0, st>>>(c, row_scale_gate, row_scale_up, token_scale, static_cast<int>(F),
                                            static_cast<int>(tokens), hidden);
    check(cudaGetLastError(), "swiglu_epilogue");
}

}  // namespace basalt::prefill::fp4_int8
