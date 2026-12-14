// src/models/qwen4exp/kernels/dec_moe_peer_t_m0.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = false (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#if BASALT_CUDA_CC >= 89
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#endif
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
#if BASALT_CUDA_CC >= 89
const void* dm_peer_fn_t_m0() { return (const void*) dm_peer_kernel<false, false, true>; }
int dm_peer_tile_smem() { return kDmTileSmem; }
#else
// The tensor-core tiles run the FP8 / FP4 converts (cvt.*.e4m3x2 and e2m1x2), which need sm_89 or newer. sm_86 builds the
// q0/q1 software path instead: dec_moe_peer_tile_ok() probes this null address, finds it not launchable, and falls back.
const void* dm_peer_fn_t_m0() { return nullptr; }
int dm_peer_tile_smem() { return 0; }
#endif
}  // namespace basalt::kernels