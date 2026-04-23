// SPDX-License-Identifier: Apache-2.0
//
// A3 plumbing: tile_regs acquire/commit/wait/release only. No copy, no pack,
// no SFPU math, no CB ops. Paired with a writer that drains c_0 directly,
// bypassing compute output.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"

namespace NAMESPACE {
void MAIN {
    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    init_sfpu(tt::CBIndex::c_0, tt::CBIndex::c_16);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
}  // namespace NAMESPACE
