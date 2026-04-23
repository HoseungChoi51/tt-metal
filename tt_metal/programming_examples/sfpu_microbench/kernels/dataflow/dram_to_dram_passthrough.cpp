// SPDX-License-Identifier: Apache-2.0
//
// A1 plumbing: reads tiles from DRAM input and writes them straight to DRAM
// output, bypassing any compute-kernel CB path. Measures pure NOC/DRAM cost.

#include <cstdint>

void kernel_main() {
    uint32_t in_addr = get_arg_val<uint32_t>(0);
    uint32_t out_addr = get_arg_val<uint32_t>(1);
    uint32_t n_tiles = get_arg_val<uint32_t>(2);
    uint32_t start_tile = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    const uint32_t tile_size_bytes = get_tile_size(cb_in0);

    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in_buf = TensorAccessor(in_args, in_addr, tile_size_bytes);
    const auto out_buf = TensorAccessor(out_args, out_addr, tile_size_bytes);

    for (uint32_t i = 0; i < n_tiles; ++i) {
        cb_reserve_back(cb_in0, 1);
        uint32_t cb_addr = get_write_ptr(cb_in0);
        noc_async_read_tile(start_tile + i, in_buf, cb_addr);
        noc_async_read_barrier();
        noc_async_write_tile(start_tile + i, out_buf, cb_addr);
        noc_async_write_barrier();
        cb_push_back(cb_in0, 1);
        cb_pop_front(cb_in0, 1);
    }
}
