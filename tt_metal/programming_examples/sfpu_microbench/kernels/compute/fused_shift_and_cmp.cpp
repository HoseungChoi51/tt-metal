// SPDX-License-Identifier: Apache-2.0
//
// Fused int32 chain: out = ((x << shamt) & mask) > thresh
// Inputs: c_0 = x, c_1 = shamt, c_2 = mask, c_3 = thresh. Output: c_16.
// All intermediates stay in DST registers across three binary SFPU ops.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/binary_shift.h"
#include "compute_kernel_api/binary_bitwise_sfpu.h"
#include "compute_kernel_api/binary_comp.h"

namespace NAMESPACE {
void MAIN {
    uint32_t n_tiles = get_arg_val<uint32_t>(0);
    init_sfpu(tt::CBIndex::c_0, tt::CBIndex::c_16);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        tile_regs_acquire();
        cb_wait_front(tt::CBIndex::c_0, 1);
        cb_wait_front(tt::CBIndex::c_1, 1);
        cb_wait_front(tt::CBIndex::c_2, 1);
        cb_wait_front(tt::CBIndex::c_3, 1);
        copy_tile(tt::CBIndex::c_0, 0, 0);  // x  -> DST 0
        copy_tile(tt::CBIndex::c_1, 0, 1);  // shamt -> DST 1
        copy_tile(tt::CBIndex::c_2, 0, 2);  // mask -> DST 2
        copy_tile(tt::CBIndex::c_3, 0, 3);  // thresh -> DST 3

        binary_shift_tile_init();
        binary_left_shift_tile<DataFormat::Int32>(0, 1, 0);  // DST 0 = x << shamt

        binary_bitwise_tile_init();
        bitwise_and_binary_tile(0, 2, 0);  // DST 0 = (x << shamt) & mask

        gt_int32_tile_init();
        gt_int32_tile(0, 3, 0);  // DST 0 = DST 0 > thresh

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(tt::CBIndex::c_16, 1);
        pack_tile(0, tt::CBIndex::c_16);
        cb_pop_front(tt::CBIndex::c_0, 1);
        cb_pop_front(tt::CBIndex::c_1, 1);
        cb_pop_front(tt::CBIndex::c_2, 1);
        cb_pop_front(tt::CBIndex::c_3, 1);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_16, 1);
    }
}
}  // namespace NAMESPACE
