// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// Each warp loads activations for two row tiles and uses the same weight fragments across up to
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order.
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
// below sm_90 there are no tensor copies: the same blocks load weights with plain loads
constexpr bool kTM = BASALT_CUDA_CC >= 90;
// The NVFP4 products dequantize their E2M1 codes and UE4M3 scales to bf16 in registers (narrow_bf16.cuh - below sm_89
// by exact integer reconstruction, where no FP8 / FP4 conversion instruction exists) and multiply on the bf16 tensor
// cores, so these kernels run on sm_80 and newer too: same kernel bodies, shapes-only kernel selection, same mma as
// sm_89, and narrow_bf16_parity proves the pre-Ada and f16 dequant routes bit-identical.
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, kTM>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, kTM>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, kTM>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, kTM>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// Above 8 columns the warp owns matching gate and up tiles. At 17..32 columns one pair per warp
// keeps eight warps working on the 128-row line. The other paired widths use two pairs per warp.
// Short windows through 8 columns split the line across two 64-row blocks.
const Kernel& nvfp4_swiglu_wide(int nt) {
    constexpr int pair_tiles = 4, pair_stages = 2;
    // The paired warps (and their single-float exchange) are a tensor-copy feature: below sm_90 the kernel's
    // gate warps hand rows through a static RS * kRows float buffer, and an RS=128 shape's 32 KiB of static
    // shared beside its 72 KiB of dynamic stages passes an sm_86/89 block's 99 KiB opt-in limit - there the
    // 64-row shapes stand, which is the same kernel body reduced to it and what sm_86 ran before.
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, kTM>(),
                        k2 = kTM ? make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, kTM>()
                                 : make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 1, kTM>(),
                        k4 = kTM ? make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, kTM>()
                                 : make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 2, kTM>(),
                        k8 = kTM ? make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, kTM>()
                                 : make_kernel<F, RS_WG, 2, CH, ST, 4, MW_W, 2, kTM>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
