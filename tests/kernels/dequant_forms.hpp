// tests/kernels/dequant_forms.hpp - the FP32 form of dequant_f16's kernel, which the engine does not launch.  The
// BF16 form is the engine's own and comes in from basalt/kernels/dequant_bf16.hpp, so a test can ask for either
// without a second copy of it.
#pragma once

#include "basalt/kernels/dequant_bf16.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The same into FP32.
void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream);

}  // namespace basalt::kernels
