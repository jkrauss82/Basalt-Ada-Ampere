// include/basalt/prefill/fp4_int8_prefill.hpp - an NVFP4 matrix's prompt-chunk products read in int8 through
// cuBLAS (the W4A8 route, ported from ninfer's --fast-prefill, df739faf9), for cards below sm_90 where the
// int8 tensor cores outrun the FP16 ones the fp4_dense route runs on.
//
// A matrix is written once per prompt chunk as int8 [rows][K] with one scale a row, the channel scales
// weighing both sides' magnitudes (RMS(x[j]) / RMS(w[j]) to the 0.6th power, from sampled rows of the
// chunk's inputs and of the matrix), and each call quantises its own rows with one scale a token, so a
// chunk multiplied in pieces has the bits of one call. The int32 sums come back as FP32 products in
// place. Quality: ninfer measured perplexity +0.12% over 95,557 tokens against the FP4 route.
//
// Only below sm_90, only for rows > 128, and only for NVFP4 planes (type 45) with no GGUF multiplier.
// BASALT_INT8_PREFILL=0 turns it off. Everything else keeps the fp4_dense route.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

struct cublasContext;

namespace basalt::prefill::fp4_int8 {

/// Whether the route is on for this build: a pre-Blackwell card, not turned off by the environment.
bool enabled();

/// Whether a matrix of `rows` x `K` may take the route (shape only; the caller checks the type).
/// Any row count over 128 works: the sampled rows step through the matrix whatever the count.
bool eligible(int64_t rows, int64_t K);

/// Bytes of the scale scratch for a matrix of `K` columns.
std::size_t scratch_bytes(int64_t K);

/// Writes `w` (NVFP4 planes, `rows` x `K`) as int8 into `values` with `row_scale` [rows] and
/// `channel_scale` [K], the channel scales from up to 2048 sampled rows of `x` ([tokens][K] fp32) and
/// 256 sampled rows of the matrix. `w_scale` is the matrix's device FP32 tensor scale, folded into the
/// row scales. `scratch` is scratch_bytes(K) bytes.
void write_matrix(int8_t* values, float* row_scale, float* channel_scale, void* scratch, const void* w,
                  const float* w_scale, const float* x, int64_t rows, int64_t K, int64_t tokens,
                  cudaStream_t st);

/// out [tokens][ld] = the int8 product of `values` (rows x K) with `x` ([tokens][K] fp32), the sums
/// rescaled in place to FP32 when `rescale`. `x8` is K * tokens bytes and `token_scale` is `tokens`
/// floats of scratch. With `rescale` false the int32 sums stay in `out` (ld must then hold the full
/// matrix, for the SwiGLU epilogue).
void multiply(const int8_t* values, const float* row_scale, const float* channel_scale, const float* x,
              float* out, int64_t rows, int64_t K, int64_t tokens, int64_t ld, bool rescale, int8_t* x8,
              float* token_scale, cublasContext* blas, cudaStream_t st);

/// hidden [tokens][F] = silu(gate) * up from the int32 sums of the gate and up products, `c` [tokens][2F]
/// with ld 2F (gate rows 0 .. F, up rows F .. 2F), each side's row scales and the shared token scales.
void swiglu(const int* c, const float* row_scale_gate, const float* row_scale_up, const float* token_scale,
            int64_t F, int64_t tokens, float* hidden, cudaStream_t st);

}  // namespace basalt::prefill::fp4_int8
