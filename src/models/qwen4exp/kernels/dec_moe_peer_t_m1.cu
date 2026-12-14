// src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = true (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#if BASALT_CUDA_CC >= 89
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#endif
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
#if BASALT_CUDA_CC >= 89
const void* dm_peer_fn_t_m1() { return (const void*) dm_peer_kernel<false, true, true>; }
#else
// sm_89 or newer only: the tensor-core tiles need the FP8 / FP4 converts; sm_86 falls back to the q0/q1 software path.
const void* dm_peer_fn_t_m1() { return nullptr; }
#endif
}  // namespace basalt::kernels