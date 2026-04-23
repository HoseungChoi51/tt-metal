// SPDX-License-Identifier: Apache-2.0
//
// Three-input reader for fused chains that take three tile streams.
// a -> c_0, b -> c_1, c -> c_2.

#include <cstdint>

void kernel_main() {
    uint32_t in0_addr = get_arg_val<uint32_t>(0);
    uint32_t in1_addr = get_arg_val<uint32_t>(1);
    uint32_t in2_addr = get_arg_val<uint32_t>(2);
    uint32_t n_tiles = get_arg_val<uint32_t>(3);
    uint32_t start_tile = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_in2 = tt::CBIndex::c_2;

    constexpr auto in0_args = TensorAccessorArgs<0>();
    constexpr auto in1_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();
    constexpr auto in2_args = TensorAccessorArgs<in1_args.next_compile_time_args_offset()>();
    const auto in0 = TensorAccessor(in0_args, in0_addr, get_tile_size(cb_in0));
    const auto in1 = TensorAccessor(in1_args, in1_addr, get_tile_size(cb_in1));
    const auto in2 = TensorAccessor(in2_args, in2_addr, get_tile_size(cb_in2));

    for (uint32_t i = 0; i < n_tiles; ++i) {
        cb_reserve_back(cb_in0, 1);
        cb_reserve_back(cb_in1, 1);
        cb_reserve_back(cb_in2, 1);
        noc_async_read_tile(start_tile + i, in0, get_write_ptr(cb_in0));
        noc_async_read_tile(start_tile + i, in1, get_write_ptr(cb_in1));
        noc_async_read_tile(start_tile + i, in2, get_write_ptr(cb_in2));
        noc_async_read_barrier();
        cb_push_back(cb_in0, 1);
        cb_push_back(cb_in1, 1);
        cb_push_back(cb_in2, 1);
    }
}
