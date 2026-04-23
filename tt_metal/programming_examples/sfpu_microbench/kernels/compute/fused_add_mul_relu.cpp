// SPDX-License-Identifier: Apache-2.0
//
// Fused bf16 chain: out = relu((a + b) * c)
// Inputs: c_0 = a, c_1 = b, c_2 = c. Output: c_16.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_binary_sfpu.h"

namespace NAMESPACE {
void MAIN {
    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    init_sfpu(tt::CBIndex::c_0, tt::CBIndex::c_16);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        cb_wait_front(tt::CBIndex::c_0, 1);
        cb_wait_front(tt::CBIndex::c_1, 1);
        cb_wait_front(tt::CBIndex::c_2, 1);
        copy_tile(tt::CBIndex::c_0, 0, 0);  // a -> DST 0
        copy_tile(tt::CBIndex::c_1, 0, 1);  // b -> DST 1
        copy_tile(tt::CBIndex::c_2, 0, 2);  // c -> DST 2

        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // DST 0 = a + b

        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);  // DST 0 = (a + b) * c

        relu_tile_init();
        relu_tile(0);  // DST 0 = relu(DST 0)

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(tt::CBIndex::c_16, 1);
        pack_tile(0, tt::CBIndex::c_16);
        cb_pop_front(tt::CBIndex::c_0, 1);
        cb_pop_front(tt::CBIndex::c_1, 1);
        cb_pop_front(tt::CBIndex::c_2, 1);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_16, 1);
    }
}
}  // namespace NAMESPACE
