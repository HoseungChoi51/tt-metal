#!/usr/bin/env python3
"""Sweep driver for sfpu_microbench.

Iterates a matrix of (op, n_tiles, cb_depth, math_approx, mode, core_grid)
and invokes the C++ binary per config, appending rows to a CSV.
"""

import argparse
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path


os.environ.setdefault("TT_METAL_RUNTIME_ROOT", "/home/chs/TT/tt-metal")

DEFAULT_BIN = Path(os.environ.get(
    "SFPU_MICROBENCH_BIN",
    f"{os.environ['TT_METAL_RUNTIME_ROOT']}/build_Release/programming_examples/metal_example_sfpu_microbench",
))

# Ops grouped by phase (phase 1 is the plumbing floor; phase 2 adds unary+integer+fp-binary;
# phase 3 adds fused chains; phase 4 re-runs phase 2/3 ops at larger core grids).
OPS_BY_PHASE = {
    1: ["plumbing_a1", "plumbing_a2", "plumbing_a3", "unary_exp"],
    2: [
        "unary_exp", "unary_sqrt", "unary_relu", "unary_log", "unary_abs",
        "unary_recip", "unary_rsqrt", "unary_gelu", "unary_negative",
        "binary_add_int32", "binary_sub_int32", "binary_mul_int32",
        "binary_bitwise_and", "binary_bitwise_or", "binary_bitwise_xor",
        "binary_shift_left", "binary_shift_right",
        # binary_cmp_gt / binary_cmp_lt: skipped on Blackhole — upstream LLK header bug
        "binary_fp_add", "binary_fp_sub", "binary_fp_mul",
        "binary_fp_div", "binary_fp_power",
    ],
    3: ["fused_add_mul_relu", "fused_exp_mul_add", "fused_softplus"],
    4: None,  # resolved at runtime from phases 2+3
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--out", type=Path, required=True, help="output CSV path (appended)")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--n-tiles", nargs="+", type=int,
                    default=[1, 4, 16, 64, 256, 1024, 4096])
    ap.add_argument("--cb-depth", nargs="+", type=int, default=[2])
    ap.add_argument("--approx", nargs="+", type=int, default=[0])
    ap.add_argument("--mode", nargs="+", default=["dram"])
    ap.add_argument("--core-grid", nargs="+", default=["1x1"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0x5f3759df)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--validate", type=int, default=1)
    ap.add_argument("--fail-fast", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.bin.exists():
        print(f"binary not found: {args.bin}", file=sys.stderr)
        return 1

    if args.phase == 4:
        ops = OPS_BY_PHASE[2] + OPS_BY_PHASE[3]
    else:
        ops = OPS_BY_PHASE[args.phase]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wrote_header = args.out.exists() and args.out.stat().st_size > 0
    run_idx = 0
    failures = 0

    with args.out.open("a") as fout, tempfile.TemporaryDirectory() as tmpdir:
        for op, n, d, a, m, g in itertools.product(
                ops, args.n_tiles, args.cb_depth, args.approx, args.mode, args.core_grid):
            # Write CSV to a per-invocation temp file to avoid stdout contamination
            # (tt-metal's loguru emits on stdout).
            tmp_csv = Path(tmpdir) / f"run_{run_idx}.csv"
            cmd = [
                str(args.bin),
                "--op", op,
                "--n-tiles", str(n),
                "--cb-depth", str(d),
                "--math-approx", str(a),
                "--mode", m,
                "--core-grid", g,
                "--warmup", str(args.warmup),
                "--iters", str(args.iters),
                "--batch", str(args.batch),
                "--seed", str(args.seed),
                "--device", str(args.device),
                "--validate", str(args.validate),
                "--csv-header", "0" if wrote_header else "1",
                "--run-index", str(run_idx),
                "--out-csv", str(tmp_csv),
            ]
            print(f"[{run_idx}] {op} n={n} cb={d} approx={a} mode={m} grid={g}",
                  file=sys.stderr, flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                failures += 1
                print(f"FAIL op={op} n={n} cb={d} approx={a} mode={m} grid={g}: rc={r.returncode}",
                      file=sys.stderr)
                if args.fail_fast:
                    return 1
                run_idx += 1
                continue

            if tmp_csv.exists():
                fout.write(tmp_csv.read_text())
                fout.flush()
                wrote_header = True
            run_idx += 1

    print(f"sweep complete: {run_idx} runs, {failures} failures", file=sys.stderr)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
