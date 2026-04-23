// SPDX-License-Identifier: Apache-2.0
//
// Writer variant that reads from c_0 instead of c_16. Used by plumbing A1
// (no compute kernel) and A3 (compute kernel does not produce output tiles).

#include <cstdint>

void kernel_main() {
    uint32_t out_addr = get_arg_val<uint32_t>(0);
    uint32_t n_tiles = get_arg_val<uint32_t>(1);
    uint32_t start_tile = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_src = tt::CBIndex::c_0;
    const uint32_t tile_size_bytes = get_tile_size(cb_src);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_buf = TensorAccessor(out_args, out_addr, tile_size_bytes);

    for (uint32_t i = 0; i < n_tiles; ++i) {
        cb_wait_front(cb_src, 1);
        uint32_t cb_addr = get_read_ptr(cb_src);
        noc_async_write_tile(start_tile + i, out_buf, cb_addr);
        noc_async_write_barrier();
        cb_pop_front(cb_src, 1);
    }
}
