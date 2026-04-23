#!/usr/bin/env bash
# Smoke test: run every registered op at n_tiles=4 for one iteration.
# Fails fast on any op that doesn't build or run cleanly.

set -u

export TT_METAL_RUNTIME_ROOT="${TT_METAL_RUNTIME_ROOT:-/home/chs/TT/tt-metal}"
BIN="${SFPU_MICROBENCH_BIN:-${TT_METAL_RUNTIME_ROOT}/build_Release/programming_examples/metal_example_sfpu_microbench}"

if [[ ! -x "${BIN}" ]]; then
    echo "binary not found or not executable: ${BIN}" >&2
    echo "build with: cd /home/chs/TT/tt-metal && ./build_metal.sh --build-programming-examples" >&2
    exit 1
fi

OPS=(
    plumbing_a1 plumbing_a2 plumbing_a3
    unary_exp unary_sqrt unary_relu unary_log unary_abs
    unary_recip unary_rsqrt unary_gelu unary_negative
    binary_add_int32 binary_sub_int32 binary_mul_int32
    binary_bitwise_and binary_bitwise_or binary_bitwise_xor
    binary_shift_left binary_shift_right
    binary_fp_add binary_fp_sub binary_fp_mul
    binary_fp_div binary_fp_power
    fused_add_mul_relu fused_exp_mul_add fused_softplus
)

fails=0
for op in "${OPS[@]}"; do
    if ! "${BIN}" --op "${op}" --n-tiles 4 --iters 1 --warmup 0 --validate 1 \
                  --csv-header 0 --out-csv - >/dev/null 2>/tmp/sfpu_smoke_err; then
        echo "FAIL: ${op}" >&2
        sed 's/^/    /' /tmp/sfpu_smoke_err >&2
        fails=$((fails + 1))
    else
        echo "PASS: ${op}"
    fi
done

echo
if [[ ${fails} -eq 0 ]]; then
    echo "smoke test OK"
    exit 0
else
    echo "smoke test: ${fails} failures"
    exit 1
fi
