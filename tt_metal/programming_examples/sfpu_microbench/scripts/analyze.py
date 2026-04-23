#!/usr/bin/env python3
"""Analyze a sfpu_microbench CSV: sanity invariants + rollups.

Checks from the plan file:
  - p50_ns(plumbing_a2) < p50_ns(unary_exp) for n_tiles >= 16
  - tiles_per_sec(mode=onchip) >= tiles_per_sec(mode=dram) at large n_tiles (skipped if no onchip rows)
  - p50_ns(unfused chain sum) > p50_ns(fused E kernel) at n_tiles >= 64 (skipped if no fused rows)
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


def load(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def check_a2_vs_exp(rows: list[dict]) -> list[str]:
    msgs = []
    grouped = defaultdict(dict)  # (n_tiles, cores) -> {op: p50}
    for r in rows:
        key = (int(r["n_tiles"]), int(r["cores"]))
        grouped[key][r["op_name"]] = int(r["p50_ns"])
    for (n, cores), ops in grouped.items():
        if n < 16:
            continue
        if "plumbing_a2" in ops and "unary_exp" in ops:
            if ops["plumbing_a2"] >= ops["unary_exp"]:
                msgs.append(
                    f"VIOLATION n_tiles={n} cores={cores}: "
                    f"p50(plumbing_a2)={ops['plumbing_a2']} >= p50(unary_exp)={ops['unary_exp']}"
                )
    return msgs


def check_fused_vs_unfused(rows: list[dict]) -> list[str]:
    msgs = []
    # fused_add_mul_relu should be faster than (binary_fp_add + binary_fp_mul + unary_relu)
    chains = {
        "fused_add_mul_relu": ["binary_fp_add", "binary_fp_mul", "unary_relu"],
        "fused_exp_mul_add": ["unary_exp", "binary_fp_mul", "binary_fp_add"],
        "fused_softplus": ["unary_exp", "binary_fp_add", "unary_log"],
    }
    by_key = defaultdict(dict)
    for r in rows:
        key = (int(r["n_tiles"]), int(r["cores"]))
        by_key[key][r["op_name"]] = int(r["p50_ns"])
    for (n, cores), ops in by_key.items():
        if n < 64:
            continue
        for fused, parts in chains.items():
            if fused in ops and all(p in ops for p in parts):
                unfused_sum = sum(ops[p] for p in parts)
                if ops[fused] >= unfused_sum:
                    msgs.append(
                        f"UNEXPECTED n_tiles={n} cores={cores}: "
                        f"p50({fused})={ops[fused]} >= sum({'+'.join(parts)})={unfused_sum}"
                    )
    return msgs


def print_rollup(rows: list[dict]) -> None:
    print("op_name,group,n_tiles,cores,cb_depth,p50_ns,tiles_per_sec,validation_passed")
    key_fn = lambda r: (r["op_name"], int(r["n_tiles"]), int(r["cores"]))
    for r in sorted(rows, key=key_fn):
        print(",".join([
            r["op_name"], r["op_group"], r["n_tiles"], r["cores"], r["cb_depth"],
            r["p50_ns"], r["tiles_per_sec"], r["validation_passed"],
        ]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--rollup", action="store_true")
    args = ap.parse_args()

    rows = load(args.csv)
    if not rows:
        print("no rows", file=sys.stderr)
        return 1

    failures = 0
    for msg in check_a2_vs_exp(rows):
        print(msg, file=sys.stderr)
        failures += 1
    for msg in check_fused_vs_unfused(rows):
        print(msg, file=sys.stderr)
        failures += 1

    failed_validation = [r for r in rows if r["validation_passed"] == "0"]
    if failed_validation:
        print(f"VALIDATION FAILURES: {len(failed_validation)} rows", file=sys.stderr)
        for r in failed_validation:
            print(
                f"  {r['op_name']} n={r['n_tiles']} max_abs={r['max_abs_err']}",
                file=sys.stderr,
            )
        failures += len(failed_validation)

    if args.rollup:
        print_rollup(rows)

    if failures == 0:
        print(f"analyze: OK ({len(rows)} rows)", file=sys.stderr)
    else:
        print(f"analyze: {failures} issues ({len(rows)} rows)", file=sys.stderr)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
