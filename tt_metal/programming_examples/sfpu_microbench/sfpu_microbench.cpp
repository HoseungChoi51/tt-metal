// SPDX-License-Identifier: Apache-2.0
//
// SFPU microbenchmark driver. One CLI-driven host binary that dispatches to
// many compute-kernel .cpp files via a registry keyed on --op.
//
// Structurally mirrors tt_metal/programming_examples/eltwise_sfpu/eltwise_sfpu.cpp
// with these additions:
//   - registry of ops (plumbing, unary, binary-int, binary-fp, fused)
//   - warmup + measured iterations, batch-finish, per-workload and batched timing
//   - CSV row emission (schema in the sibling plan file)
//   - optional per-op validation against a host reference
//
// NOT implemented in this revision (explicit scope):
//   - --trace mode (trace-capture / replay)
//   - --mode=onchip / --mode=stream (treated as dram for timing)
//   - Tracy device-cycle integration
// These appear as columns in the CSV schema so they can be filled later.

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

using namespace tt;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

// ---------------------------------------------------------------------------
// Registry types
// ---------------------------------------------------------------------------

enum class DType { BF16, INT32, UINT32, UINT16 };

static const char* dtype_name(DType d) {
    switch (d) {
        case DType::BF16: return "bf16";
        case DType::INT32: return "int32";
        case DType::UINT32: return "uint32";
        case DType::UINT16: return "uint16";
    }
    return "?";
}

static DataFormat dtype_to_format(DType d) {
    switch (d) {
        case DType::BF16: return DataFormat::Float16_b;
        case DType::INT32: return DataFormat::Int32;
        case DType::UINT32: return DataFormat::UInt32;
        case DType::UINT16: return DataFormat::UInt16;
    }
    return DataFormat::Float16_b;
}

static uint32_t dtype_element_bytes(DType d) {
    switch (d) {
        case DType::BF16: return 2;
        case DType::INT32: return 4;
        case DType::UINT32: return 4;
        case DType::UINT16: return 2;
    }
    return 2;
}

struct KernelSpec {
    std::string compute_kernel;  // relative path under OVERRIDE_KERNEL_PREFIX; empty for A1 (no compute)
    uint32_t num_inputs = 1;     // 1 for unary, 2 for binary, 3-4 for fused
    DType dtype = DType::BF16;
    std::string op_group;        // "A1", "A2", "A3", "B", "C", "D", "E"
    int phase = 1;
    bool uses_c0_passthrough_writer = false;  // A1, A3
    std::string ref_fn;          // identifier for reference function; "" => skip validation
    float abs_tol = 0.0f;        // tolerance for validation (bf16 ops)
};

static const std::unordered_map<std::string, KernelSpec>& registry() {
    static const std::unordered_map<std::string, KernelSpec> kReg = {
        // Phase 1: plumbing floor
        {"plumbing_a1", {"", 1, DType::BF16, "A1", 1, true,  "",        0.0f}},  // no compute
        {"plumbing_a2", {"sfpu_microbench/kernels/compute/plumbing_a2_copy_pack.cpp", 1, DType::BF16, "A2", 1, false, "identity", 0.0f}},
        {"plumbing_a3", {"sfpu_microbench/kernels/compute/plumbing_a3_regs_only.cpp", 1, DType::BF16, "A3", 1, true,  "",        0.0f}},
        {"unary_exp",   {"sfpu_microbench/kernels/compute/unary_exp.cpp",             1, DType::BF16, "B",  1, false, "exp",    5e-2f}},
        // Phase 2: unary B
        {"unary_sqrt",     {"sfpu_microbench/kernels/compute/unary_sqrt.cpp",     1, DType::BF16, "B", 2, false, "sqrt",     5e-2f}},
        {"unary_relu",     {"sfpu_microbench/kernels/compute/unary_relu.cpp",     1, DType::BF16, "B", 2, false, "relu",     0.0f}},
        {"unary_log",      {"sfpu_microbench/kernels/compute/unary_log.cpp",      1, DType::BF16, "B", 2, false, "log",      5e-2f}},
        {"unary_abs",      {"sfpu_microbench/kernels/compute/unary_abs.cpp",      1, DType::BF16, "B", 2, false, "abs",      0.0f}},
        {"unary_recip",    {"sfpu_microbench/kernels/compute/unary_recip.cpp",    1, DType::BF16, "B", 2, false, "recip",    1e-1f}},
        {"unary_rsqrt",    {"sfpu_microbench/kernels/compute/unary_rsqrt.cpp",    1, DType::BF16, "B", 2, false, "rsqrt",    1e-1f}},
        {"unary_gelu",     {"sfpu_microbench/kernels/compute/unary_gelu.cpp",     1, DType::BF16, "B", 2, false, "gelu",     5e-2f}},
        {"unary_negative", {"sfpu_microbench/kernels/compute/unary_negative.cpp", 1, DType::BF16, "B", 2, false, "negative", 0.0f}},
        // Phase 2: integer C
        {"binary_add_int32",   {"sfpu_microbench/kernels/compute/binary_add_int32.cpp",   2, DType::INT32, "C", 2, false, "add_i32", 0.0f}},
        {"binary_sub_int32",   {"sfpu_microbench/kernels/compute/binary_sub_int32.cpp",   2, DType::INT32, "C", 2, false, "sub_i32", 0.0f}},
        {"binary_mul_int32",   {"sfpu_microbench/kernels/compute/binary_mul_int32.cpp",   2, DType::INT32, "C", 2, false, "mul_i32", 0.0f}},
        {"binary_bitwise_and", {"sfpu_microbench/kernels/compute/binary_bitwise_and.cpp", 2, DType::INT32, "C", 2, false, "and_i32", 0.0f}},
        {"binary_bitwise_or",  {"sfpu_microbench/kernels/compute/binary_bitwise_or.cpp",  2, DType::INT32, "C", 2, false, "or_i32",  0.0f}},
        {"binary_bitwise_xor", {"sfpu_microbench/kernels/compute/binary_bitwise_xor.cpp", 2, DType::INT32, "C", 2, false, "xor_i32", 0.0f}},
        {"binary_shift_left",  {"sfpu_microbench/kernels/compute/binary_shift_left.cpp",  2, DType::INT32, "C", 2, false, "",        0.0f}},
        {"binary_shift_right", {"sfpu_microbench/kernels/compute/binary_shift_right.cpp", 2, DType::INT32, "C", 2, false, "",        0.0f}},
        // binary_cmp_gt / binary_cmp_lt: kernel files exist but upstream tt-metal's
        // ckernel_sfpu_binary_comp.h (Blackhole LLK) fails to compile due to missing
        // sfpi:: namespace qualifiers on SFPSETCC_MOD1_LREG_EQ0 / SFPLOADI_MOD0_USHORT.
        // Excluded from the registry until the upstream header is fixed.
        // {"binary_cmp_gt", ...},
        // {"binary_cmp_lt", ...},
        // Phase 2: FP binary D
        {"binary_fp_add",   {"sfpu_microbench/kernels/compute/binary_fp_add.cpp",   2, DType::BF16, "D", 2, false, "fp_add",   3e-2f}},
        {"binary_fp_sub",   {"sfpu_microbench/kernels/compute/binary_fp_sub.cpp",   2, DType::BF16, "D", 2, false, "fp_sub",   3e-2f}},
        {"binary_fp_mul",   {"sfpu_microbench/kernels/compute/binary_fp_mul.cpp",   2, DType::BF16, "D", 2, false, "fp_mul",   3e-2f}},
        {"binary_fp_div",   {"sfpu_microbench/kernels/compute/binary_fp_div.cpp",   2, DType::BF16, "D", 2, false, "",         0.0f}},
        {"binary_fp_power", {"sfpu_microbench/kernels/compute/binary_fp_power.cpp", 2, DType::BF16, "D", 2, false, "",         0.0f}},
        // Phase 3: fused E
        // NOTE: fused_shift_and_cmp has 4 inputs and is not wired (host only supports num_inputs<=3).
        // The kernel file is kept for a follow-up that adds a 4-input reader.
        {"fused_add_mul_relu",  {"sfpu_microbench/kernels/compute/fused_add_mul_relu.cpp",  3, DType::BF16,  "E", 3, false, "", 0.0f}},
        {"fused_exp_mul_add",   {"sfpu_microbench/kernels/compute/fused_exp_mul_add.cpp",   3, DType::BF16,  "E", 3, false, "", 0.0f}},
        {"fused_softplus",      {"sfpu_microbench/kernels/compute/fused_softplus.cpp",      2, DType::BF16,  "E", 3, false, "", 0.0f}},
    };
    return kReg;
}

// ---------------------------------------------------------------------------
// CLI config
// ---------------------------------------------------------------------------

struct BenchConfig {
    std::string op = "";
    uint32_t n_tiles = 64;
    uint32_t cb_depth = 2;
    int math_approx = 0;
    std::string mode = "dram";
    uint32_t warmup = 3;
    uint32_t iters = 20;
    uint32_t batch = 1;
    std::string core_grid = "1x1";
    int trace = 0;
    int validate = 1;
    std::string out_csv = "";
    int device_id = 0;
    uint32_t seed = 0;
    uint32_t run_index = 0;
    int csv_header = 1;
};

static std::string next_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "Expected argument after " << argv[i] << std::endl;
        std::exit(1);
    }
    return argv[++i];
}

static BenchConfig parse_args(int argc, char** argv) {
    BenchConfig c;
    c.seed = static_cast<uint32_t>(std::time(nullptr));
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if      (a == "--op")            c.op = next_arg(i, argc, argv);
        else if (a == "--n-tiles")       c.n_tiles = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--cb-depth")      c.cb_depth = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--math-approx")   c.math_approx = std::stoi(next_arg(i, argc, argv));
        else if (a == "--mode")          c.mode = next_arg(i, argc, argv);
        else if (a == "--warmup")        c.warmup = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--iters")         c.iters = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--batch")         c.batch = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--core-grid")     c.core_grid = next_arg(i, argc, argv);
        else if (a == "--trace")         c.trace = std::stoi(next_arg(i, argc, argv));
        else if (a == "--validate")      c.validate = std::stoi(next_arg(i, argc, argv));
        else if (a == "--out-csv")       c.out_csv = next_arg(i, argc, argv);
        else if (a == "--device")        c.device_id = std::stoi(next_arg(i, argc, argv));
        else if (a == "--seed")          c.seed = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--run-index")     c.run_index = static_cast<uint32_t>(std::stoul(next_arg(i, argc, argv)));
        else if (a == "--csv-header")    c.csv_header = std::stoi(next_arg(i, argc, argv));
        else if (a == "--help" || a == "-h") {
            std::cout <<
                "Usage: sfpu_microbench --op <name> [options]\n"
                "  --op <name>         required; key into op registry\n"
                "  --n-tiles <N>       default 64\n"
                "  --cb-depth <N>      default 2 (pages per CB)\n"
                "  --math-approx <0|1> default 0\n"
                "  --mode <dram|stream|onchip>  default dram\n"
                "  --warmup <N>        default 3\n"
                "  --iters <N>         default 20\n"
                "  --batch <N>         default 1\n"
                "  --core-grid <WxH>   default 1x1\n"
                "  --trace <0|1>       default 0 (reserved; not implemented)\n"
                "  --validate <0|1>    default 1\n"
                "  --out-csv <path>    default stdout\n"
                "  --device <id>       default 0\n"
                "  --seed <N>          default time-based\n"
                "  --run-index <N>     default 0\n"
                "  --csv-header <0|1>  default 1\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << std::endl;
            std::exit(1);
        }
    }
    if (c.op.empty()) {
        std::cerr << "Missing required --op\n";
        std::exit(1);
    }
    return c;
}

// ---------------------------------------------------------------------------
// Host reference functions for validation
// ---------------------------------------------------------------------------

static std::vector<float> host_ref_unary(const std::string& ref, const std::vector<float>& a) {
    std::vector<float> out(a.size());
    auto apply = [&](auto f) { for (size_t i = 0; i < a.size(); ++i) out[i] = f(a[i]); };
    if      (ref == "identity") apply([](float x){ return x; });
    else if (ref == "exp")      apply([](float x){ return std::exp(x); });
    else if (ref == "sqrt")     apply([](float x){ return std::sqrt(std::max(0.f, x)); });
    else if (ref == "relu")     apply([](float x){ return std::max(0.f, x); });
    else if (ref == "log")      apply([](float x){ return std::log(std::max(1e-6f, x)); });
    else if (ref == "abs")      apply([](float x){ return std::abs(x); });
    else if (ref == "recip")    apply([](float x){ return x == 0.f ? 0.f : 1.f / x; });
    else if (ref == "rsqrt")    apply([](float x){ return x <= 0.f ? 0.f : 1.f / std::sqrt(x); });
    else if (ref == "gelu")     apply([](float x){
        constexpr float kAlpha = 0.044715f;
        constexpr float kSqrt2OverPi = 0.7978845608f;
        return 0.5f * x * (1.f + std::tanh(kSqrt2OverPi * (x + kAlpha * x * x * x)));
    });
    else if (ref == "negative") apply([](float x){ return -x; });
    else return {};
    return out;
}

static std::vector<float> host_ref_binary_fp(const std::string& ref, const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> out(a.size());
    auto apply2 = [&](auto f) { for (size_t i = 0; i < a.size(); ++i) out[i] = f(a[i], b[i]); };
    if      (ref == "fp_add") apply2([](float x, float y){ return x + y; });
    else if (ref == "fp_sub") apply2([](float x, float y){ return x - y; });
    else if (ref == "fp_mul") apply2([](float x, float y){ return x * y; });
    else return {};
    return out;
}

static std::vector<int32_t> host_ref_binary_int(const std::string& ref, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out(a.size());
    auto apply2 = [&](auto f) { for (size_t i = 0; i < a.size(); ++i) out[i] = f(a[i], b[i]); };
    if      (ref == "add_i32") apply2([](int32_t x, int32_t y){ return x + y; });
    else if (ref == "sub_i32") apply2([](int32_t x, int32_t y){ return x - y; });
    else if (ref == "mul_i32") apply2([](int32_t x, int32_t y){ return x * y; });
    else if (ref == "and_i32") apply2([](int32_t x, int32_t y){ return x & y; });
    else if (ref == "or_i32")  apply2([](int32_t x, int32_t y){ return x | y; });
    else if (ref == "xor_i32") apply2([](int32_t x, int32_t y){ return x ^ y; });
    else return {};
    return out;
}

// ---------------------------------------------------------------------------
// Core execution: build program, enqueue, time, validate
// ---------------------------------------------------------------------------

struct RunResult {
    std::vector<uint64_t> per_iter_ns;
    uint64_t first_iter_ns = 0;
    int validation_passed = -1;  // -1 = not checked, 0 = fail, 1 = pass
    float max_abs_err = std::numeric_limits<float>::quiet_NaN();
    float max_rel_err = std::numeric_limits<float>::quiet_NaN();
};

static void parse_grid(const std::string& s, uint32_t& w, uint32_t& h) {
    auto x = s.find('x');
    if (x == std::string::npos) { w = h = 1; return; }
    w = std::stoul(s.substr(0, x));
    h = std::stoul(s.substr(x + 1));
}

static float bf16_roundtrip(float v) { return static_cast<float>(bfloat16(v)); }

static RunResult run_op(const BenchConfig& cfg, const KernelSpec& spec) {
    RunResult rr;

    // --- device + cq ------------------------------------------------------
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(cfg.device_id);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();

    // --- core grid --------------------------------------------------------
    uint32_t gx = 1, gy = 1;
    parse_grid(cfg.core_grid, gx, gy);
    CoreRange all_cores({0, 0}, {gx - 1, gy - 1});
    uint32_t num_cores = gx * gy;

    // --- tile / format ----------------------------------------------------
    constexpr uint32_t elements_per_tile = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT;
    const uint32_t tile_bytes = elements_per_tile * dtype_element_bytes(spec.dtype);
    const DataFormat fmt = dtype_to_format(spec.dtype);

    // For multi-core: round n_tiles up to a multiple of num_cores.
    uint32_t n_tiles = cfg.n_tiles;
    if (num_cores > 1 && (n_tiles % num_cores != 0)) {
        n_tiles = ((n_tiles + num_cores - 1) / num_cores) * num_cores;
    }
    const uint32_t tiles_per_core = n_tiles / num_cores;

    // --- DRAM buffers (one per input + one output) ------------------------
    distributed::DeviceLocalBufferConfig dram_config{.page_size = tile_bytes, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buf_config{.size = static_cast<uint32_t>(tile_bytes * n_tiles)};

    std::vector<std::shared_ptr<distributed::MeshBuffer>> in_bufs;
    in_bufs.reserve(spec.num_inputs);
    for (uint32_t k = 0; k < spec.num_inputs; ++k) {
        in_bufs.push_back(distributed::MeshBuffer::create(buf_config, dram_config, mesh_device.get()));
    }
    auto out_buf = distributed::MeshBuffer::create(buf_config, dram_config, mesh_device.get());

    // --- fill inputs with random data -------------------------------------
    std::mt19937 rng(cfg.seed);
    std::vector<std::vector<uint8_t>> in_host_bytes(spec.num_inputs);
    // Also keep float / int32 views for validation.
    std::vector<std::vector<bfloat16>> in_bf16(spec.dtype == DType::BF16 ? spec.num_inputs : 0);
    std::vector<std::vector<int32_t>>  in_i32(spec.dtype == DType::INT32 ? spec.num_inputs : 0);

    if (spec.dtype == DType::BF16) {
        std::uniform_real_distribution<float> dist(0.1f, 2.0f);
        for (uint32_t k = 0; k < spec.num_inputs; ++k) {
            in_bf16[k].resize(n_tiles * elements_per_tile);
            for (auto& v : in_bf16[k]) v = bfloat16(dist(rng));
        }
    } else if (spec.dtype == DType::INT32) {
        std::uniform_int_distribution<int32_t> dist(-1000, 1000);
        for (uint32_t k = 0; k < spec.num_inputs; ++k) {
            in_i32[k].resize(n_tiles * elements_per_tile);
            for (auto& v : in_i32[k]) v = dist(rng);
        }
    } else {
        std::uniform_int_distribution<uint32_t> dist(0, 65535);
        for (uint32_t k = 0; k < spec.num_inputs; ++k) {
            std::vector<uint32_t> tmp(n_tiles * elements_per_tile);
            for (auto& v : tmp) v = dist(rng);
            in_host_bytes[k].assign(reinterpret_cast<uint8_t*>(tmp.data()),
                                    reinterpret_cast<uint8_t*>(tmp.data()) + tmp.size() * sizeof(uint32_t));
        }
    }

    // Write inputs to device.
    for (uint32_t k = 0; k < spec.num_inputs; ++k) {
        if (spec.dtype == DType::BF16) {
            distributed::EnqueueWriteMeshBuffer(cq, in_bufs[k], in_bf16[k], /*blocking=*/false);
        } else if (spec.dtype == DType::INT32) {
            distributed::EnqueueWriteMeshBuffer(cq, in_bufs[k], in_i32[k], /*blocking=*/false);
        } else {
            distributed::EnqueueWriteMeshBuffer(cq, in_bufs[k], in_host_bytes[k], /*blocking=*/false);
        }
    }

    // --- build program ----------------------------------------------------
    auto build_program = [&]() {
        Program program = CreateProgram();

        // Create CBs: one per input + one output.
        for (uint32_t k = 0; k < spec.num_inputs; ++k) {
            tt::CBIndex cb_idx = static_cast<tt::CBIndex>(static_cast<uint32_t>(tt::CBIndex::c_0) + k);
            CircularBufferConfig cb_cfg =
                CircularBufferConfig(cfg.cb_depth * tile_bytes, {{cb_idx, fmt}}).set_page_size(cb_idx, tile_bytes);
            CreateCircularBuffer(program, all_cores, cb_cfg);
        }
        constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
        CircularBufferConfig cb_out_cfg =
            CircularBufferConfig(cfg.cb_depth * tile_bytes, {{cb_out, fmt}}).set_page_size(cb_out, tile_bytes);
        CreateCircularBuffer(program, all_cores, cb_out_cfg);

        // Reader kernel: 1/2/3-input.
        std::string reader_path;
        std::vector<uint32_t> reader_cta;
        if (spec.num_inputs == 1) {
            reader_path = OVERRIDE_KERNEL_PREFIX "sfpu_microbench/kernels/dataflow/read_tile.cpp";
            TensorAccessorArgs(*in_bufs[0]).append_to(reader_cta);
        } else if (spec.num_inputs == 2) {
            reader_path = OVERRIDE_KERNEL_PREFIX "sfpu_microbench/kernels/dataflow/read_two_tiles.cpp";
            TensorAccessorArgs(*in_bufs[0]).append_to(reader_cta);
            TensorAccessorArgs(*in_bufs[1]).append_to(reader_cta);
        } else if (spec.num_inputs == 3) {
            reader_path = OVERRIDE_KERNEL_PREFIX "sfpu_microbench/kernels/dataflow/read_three_tiles.cpp";
            TensorAccessorArgs(*in_bufs[0]).append_to(reader_cta);
            TensorAccessorArgs(*in_bufs[1]).append_to(reader_cta);
            TensorAccessorArgs(*in_bufs[2]).append_to(reader_cta);
        } else {
            // 4-input fused: reuse three-tile reader + emit a trivial 4th reader? For now, accept 3-input only.
            std::cerr << "Unsupported num_inputs=" << spec.num_inputs << " (4-input fused not wired in this revision)\n";
            std::exit(2);
        }
        KernelHandle reader_kid = CreateKernel(
            program, reader_path, all_cores,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = NOC::RISCV_1_default,
                .compile_args = reader_cta});

        // Writer kernel: standard (reads c_16) or passthrough (reads c_0).
        std::string writer_path;
        std::vector<uint32_t> writer_cta;
        if (spec.uses_c0_passthrough_writer) {
            writer_path = OVERRIDE_KERNEL_PREFIX "sfpu_microbench/kernels/dataflow/write_tile_from_c0.cpp";
        } else {
            writer_path = OVERRIDE_KERNEL_PREFIX "sfpu_microbench/kernels/dataflow/write_tile.cpp";
        }
        TensorAccessorArgs(*out_buf).append_to(writer_cta);
        KernelHandle writer_kid = CreateKernel(
            program, writer_path, all_cores,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .compile_args = writer_cta});

        // Compute kernel (optional — A1 has none).
        std::optional<KernelHandle> compute_kid;
        if (!spec.compute_kernel.empty()) {
            compute_kid = CreateKernel(
                program, OVERRIDE_KERNEL_PREFIX + spec.compute_kernel, all_cores,
                ComputeConfig{
                    .math_fidelity = MathFidelity::HiFi4,
                    .math_approx_mode = cfg.math_approx != 0,
                });
        }

        // Runtime args per core.
        for (uint32_t cy = 0; cy < gy; ++cy) {
            for (uint32_t cx = 0; cx < gx; ++cx) {
                CoreCoord core{cx, cy};
                uint32_t start_tile = (cy * gx + cx) * tiles_per_core;

                // Reader
                std::vector<uint32_t> r_args;
                for (uint32_t k = 0; k < spec.num_inputs; ++k) r_args.push_back(in_bufs[k]->address());
                r_args.push_back(tiles_per_core);
                r_args.push_back(start_tile);
                SetRuntimeArgs(program, reader_kid, core, r_args);

                // Writer
                SetRuntimeArgs(program, writer_kid, core, {out_buf->address(), tiles_per_core, start_tile});

                // Compute
                if (compute_kid.has_value()) {
                    SetRuntimeArgs(program, *compute_kid, core, {tiles_per_core});
                }
            }
        }
        return program;
    };

    distributed::MeshCoordinateRange device_range(mesh_device->shape());

    // Build program + workload ONCE. Every measured enqueue reuses this
    // workload so we are not timing repeated program-build / JIT cost.
    distributed::MeshWorkload workload;
    {
        Program p = build_program();
        workload.add_program(device_range, std::move(p));
    }

    // --- warmup -----------------------------------------------------------
    for (uint32_t w = 0; w < cfg.warmup; ++w) {
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
        distributed::Finish(cq);
    }

    // --- measured ---------------------------------------------------------
    rr.per_iter_ns.reserve(cfg.iters);
    for (uint32_t it = 0; it < cfg.iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.batch <= 1) {
            distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
            distributed::Finish(cq);
        } else {
            for (uint32_t b = 0; b < cfg.batch; ++b) {
                distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
            }
            distributed::Finish(cq);
        }
        auto t1 = std::chrono::steady_clock::now();
        uint64_t elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        if (cfg.batch > 1) elapsed /= cfg.batch;
        rr.per_iter_ns.push_back(elapsed);
        if (it == 0) rr.first_iter_ns = elapsed;
    }

    // --- validate ---------------------------------------------------------
    if (cfg.validate && !spec.ref_fn.empty()) {
        if (spec.dtype == DType::BF16) {
            std::vector<bfloat16> result;
            distributed::EnqueueReadMeshBuffer(cq, result, out_buf, /*blocking=*/true);

            std::vector<float> a_flat;
            a_flat.reserve(in_bf16[0].size());
            for (auto v : in_bf16[0]) a_flat.push_back(static_cast<float>(v));

            std::vector<float> expected;
            if (spec.num_inputs == 1) {
                expected = host_ref_unary(spec.ref_fn, a_flat);
            } else if (spec.num_inputs == 2) {
                std::vector<float> b_flat;
                b_flat.reserve(in_bf16[1].size());
                for (auto v : in_bf16[1]) b_flat.push_back(static_cast<float>(v));
                expected = host_ref_binary_fp(spec.ref_fn, a_flat, b_flat);
            }

            if (!expected.empty()) {
                float max_abs = 0.f, max_rel = 0.f;
                for (size_t i = 0; i < result.size(); ++i) {
                    float got = static_cast<float>(result[i]);
                    float want = bf16_roundtrip(expected[i]);
                    float abs_err = std::abs(got - want);
                    max_abs = std::max(max_abs, abs_err);
                    if (std::abs(want) > 1e-6f) {
                        max_rel = std::max(max_rel, abs_err / std::abs(want));
                    }
                }
                rr.max_abs_err = max_abs;
                rr.max_rel_err = max_rel;
                rr.validation_passed = (max_abs <= spec.abs_tol + 1e-6f) ? 1 : 0;
            }
        } else if (spec.dtype == DType::INT32) {
            std::vector<int32_t> result;
            distributed::EnqueueReadMeshBuffer(cq, result, out_buf, /*blocking=*/true);
            std::vector<int32_t> expected;
            if (spec.num_inputs == 2) {
                expected = host_ref_binary_int(spec.ref_fn, in_i32[0], in_i32[1]);
            }
            if (!expected.empty()) {
                int32_t max_abs = 0;
                for (size_t i = 0; i < result.size(); ++i) {
                    max_abs = std::max<int32_t>(max_abs, std::abs(result[i] - expected[i]));
                }
                rr.max_abs_err = static_cast<float>(max_abs);
                rr.max_rel_err = 0.0f;
                rr.validation_passed = (max_abs == 0) ? 1 : 0;
            }
        }
    }

    mesh_device->close();
    return rr;
}

// ---------------------------------------------------------------------------
// CSV emission
// ---------------------------------------------------------------------------

static uint64_t percentile(std::vector<uint64_t> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = static_cast<size_t>(idx);
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - lo;
    return static_cast<uint64_t>((1.0 - frac) * v[lo] + frac * v[hi]);
}

static std::string iso_utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
    gmtime_r(&t, &tm_buf);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
    return buf;
}

static const char* kCsvHeader =
    "timestamp_utc,commit_sha,arch,device_model,device_id,"
    "op_name,op_group,phase,mode,n_tiles,tile_bytes,cb_depth,"
    "math_approx,data_format,cores,core_grid_x,core_grid_y,"
    "trace_enabled,batch_size,warmup_iters,measured_iters,"
    "first_iter_ns,min_ns,p50_ns,p95_ns,mean_ns,stddev_ns,"
    "tiles_per_sec,bytes_per_sec,"
    "validation_passed,max_abs_err,max_rel_err,"
    "profiler_enabled,run_index,notes\n";

static std::string get_commit_sha() {
    FILE* pipe = popen("git -C /home/chs/TT/tt-metal rev-parse --short HEAD 2>/dev/null", "r");
    if (!pipe) return "unknown";
    char buf[64] = {0};
    if (std::fgets(buf, sizeof(buf), pipe) == nullptr) { pclose(pipe); return "unknown"; }
    pclose(pipe);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s.empty() ? "unknown" : s;
}

static void emit_csv_row(std::ostream& os, const BenchConfig& cfg, const KernelSpec& spec, const RunResult& rr) {
    uint32_t gx = 1, gy = 1; parse_grid(cfg.core_grid, gx, gy);
    uint32_t num_cores = gx * gy;

    uint64_t min_ns = rr.per_iter_ns.empty() ? 0 : *std::min_element(rr.per_iter_ns.begin(), rr.per_iter_ns.end());
    uint64_t p50 = percentile(rr.per_iter_ns, 0.5);
    uint64_t p95 = percentile(rr.per_iter_ns, 0.95);

    double sum = 0.0, sumsq = 0.0;
    for (auto x : rr.per_iter_ns) { sum += x; sumsq += static_cast<double>(x) * x; }
    double mean = rr.per_iter_ns.empty() ? 0.0 : sum / rr.per_iter_ns.size();
    double var = rr.per_iter_ns.empty() ? 0.0 : (sumsq / rr.per_iter_ns.size() - mean * mean);
    double stddev = var > 0 ? std::sqrt(var) : 0.0;

    const uint32_t tile_bytes = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT * dtype_element_bytes(spec.dtype);
    double tiles_per_sec = p50 ? (static_cast<double>(cfg.n_tiles) * 1e9 / p50) : 0.0;
    double bytes_per_sec = (cfg.mode == "onchip") ? 0.0 : (tiles_per_sec * tile_bytes * 2);

    os << iso_utc_now() << ","
       << get_commit_sha() << ","
       << "blackhole" << ","
       << "p150a" << ","
       << cfg.device_id << ","
       << cfg.op << ","
       << spec.op_group << ","
       << spec.phase << ","
       << cfg.mode << ","
       << cfg.n_tiles << ","
       << tile_bytes << ","
       << cfg.cb_depth << ","
       << cfg.math_approx << ","
       << dtype_name(spec.dtype) << ","
       << num_cores << ","
       << gx << ","
       << gy << ","
       << cfg.trace << ","
       << cfg.batch << ","
       << cfg.warmup << ","
       << cfg.iters << ","
       << rr.first_iter_ns << ","
       << min_ns << ","
       << p50 << ","
       << p95 << ","
       << mean << ","
       << stddev << ","
       << tiles_per_sec << ","
       << bytes_per_sec << ","
       << rr.validation_passed << ","
       << (std::isnan(rr.max_abs_err) ? "" : std::to_string(rr.max_abs_err)) << ","
       << (std::isnan(rr.max_rel_err) ? "" : std::to_string(rr.max_rel_err)) << ","
       << 0 << ","  // profiler_enabled
       << cfg.run_index << ","
       << ""        // notes
       << "\n";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    BenchConfig cfg = parse_args(argc, argv);

    const auto& reg = registry();
    auto it = reg.find(cfg.op);
    if (it == reg.end()) {
        std::cerr << "Unknown op: " << cfg.op << "\nAvailable:\n";
        for (const auto& [k, _] : reg) std::cerr << "  " << k << "\n";
        return 1;
    }
    const KernelSpec& spec = it->second;

    RunResult rr;
    try {
        rr = run_op(cfg, spec);
    } catch (const std::exception& e) {
        std::cerr << "run_op threw: " << e.what() << "\n";
        return 2;
    }

    // CSV
    std::ofstream fout;
    std::ostream* os = &std::cout;
    if (!cfg.out_csv.empty() && cfg.out_csv != "/dev/stdout" && cfg.out_csv != "-") {
        fout.open(cfg.out_csv, std::ios::app);
        os = &fout;
    }
    if (cfg.csv_header) {
        (*os) << kCsvHeader;
    }
    emit_csv_row(*os, cfg, spec, rr);

    if (cfg.validate && !spec.ref_fn.empty() && rr.validation_passed == 0) {
        std::cerr << "VALIDATION FAILED: op=" << cfg.op
                  << " max_abs_err=" << rr.max_abs_err << " tol=" << spec.abs_tol << "\n";
        return 3;
    }
    return 0;
}
