// src/models/qwen4exp/kernels/dec_moe_peer_tile.cu - the peer window kernel on the tensor-core experts (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#if BASALT_CUDA_CC >= 89
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#endif
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
#if BASALT_CUDA_CC >= 89
const void* dm_peer_fn_tile(bool mix) {
    return mix ? (const void*) dm_peer_kernel<true, true> : (const void*) dm_peer_kernel<false, true>;
}
int dm_peer_tile_smem() { return kDmTileSmem; }
#else
// The tensor-core tiles run the FP8 / FP4 converts (cvt.*.e4m3x2 and e2m1x2), which need sm_89 or newer.  A build
// below that returns a null address for the tile builds: dec_moe_peer_tile_ok() probes this null address, finds it
// not launchable, and the window falls back to the q8_1 rows on the rings / mixer / exl3 builds instead.
const void* dm_peer_fn_tile(bool) { return nullptr; }
int dm_peer_tile_smem() { return 0; }
#endif
}  // namespace basalt::kernels
