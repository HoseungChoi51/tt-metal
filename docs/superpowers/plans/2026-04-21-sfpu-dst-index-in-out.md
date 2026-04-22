# SFPU `dst_index_in` / `dst_index_out` Split — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the single `dst_index` parameter in `_llk_math_eltwise_unary_sfpu_params_` into separate `dst_index_in` (read tile) and `dst_index_out` (write tile), enabling compiler-driven fork/join patterns during SFPU fusion (GitHub issue #30298).

**Architecture:** Phase 1 — API change only. `_llk_math_eltwise_unary_sfpu_params_` accepts both indices; hardware is set up using `dst_index_in` (same as today). All existing callers duplicate the single index to preserve existing behaviour. Phase 2 (separate ticket) will implement actual hardware-level separate read/write addressing when `dst_index_in != dst_index_out`.

**Tech Stack:** C++17 (bare-metal kernel), Tensix ISA, sfpi DSL. No build-system changes — new `.h` headers are glob-discovered automatically.

---

## Layer Map

```
Layer 4:  TTNN / models kernels           ttnn/...kernels/compute/  models/demos/...
Layer 3:  Compute API                     tt_metal/hw/inc/api/compute/       <- NO CHANGE (except erf_erfc.h direct call — Task 9)
Layer 2a: CKernels LLK macros             tt_metal/hw/ckernels/{wh,bh}/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h
Layer 2b: CKernels LLK wrapper functions  tt_metal/hw/ckernels/{wh,bh}/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_*.h
Layer 1:  tt-llk (in-tree)                tt_metal/tt-llk/tt_llk_{wh,bh,qsr}/llk_lib/
```

**Key constraint:** Callbacks (`calculate_*` in `ckernel_sfpu_*.h`) do NOT change. The parent `_llk_math_eltwise_unary_sfpu_params_` sets up hardware addressing and calls the callback with only the op-specific `args...`. This is the primary design difference from the old discarded PR.

---

## File Structure

### Files modified (~101 total)

| Group | Files | Change summary |
|-------|-------|----------------|
| A | 3 tt-llk core files | Add `dst_index_out` param; use `dst_index_in` for hardware setup |
| B | 2 macro files (WH + BH) | Internally duplicate `DST_IDX` to `DST_IDX, DST_IDX` |
| C | 39 WH wrapper files | Duplicate `dst_index` in each `_llk_math_eltwise_unary_sfpu_params_` call |
| D | 39 BH wrapper files | Same as C |
| E | 5 TTNN deepseek direct callers | Duplicate `dst_index` in direct calls |
| F | 2 Layer 3 API + example direct callers | `erf_erfc.h` (`idst`) + `tiles_smoothstep.cpp` (`idx_dst0`) |
| G | 4 models/demos deepseek files | Duplicate `dst_index` in direct calls |
| H | 5 tt-llk test files | Duplicate `dst_index` / `tile_idx` in test calls |
| I | 2 doc files | Update code examples |

**NO changes** to: most Layer 3 Compute API files, `ckernel_sfpu_*.h` callback signatures, `_calculate_*_` inner functions in tt-llk.
**Exception**: `tt_metal/hw/inc/api/compute/eltwise_unary/erf_erfc.h` calls `_llk_math_eltwise_unary_sfpu_params_` directly (bypasses macros) and must be updated in Task 9.

---

## Task 1: Update WH tt-llk core

**Files:**
- Modify: `tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h`

- [ ] **Step 1: Read the current file to understand full context**

```
Read: tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h
```

- [ ] **Step 2: Replace the function signature and add second assert**

Change the template function signature from `dst_index` to `dst_index_in, dst_index_out`. Add a second `LLK_ASSERT` for `dst_index_out`. Use `dst_index_in` for `math::set_dst_write_addr` (Phase 1 — hardware still uses single address). All loop bodies and SETRWC sequences remain unchanged.

```cpp
// BEFORE (line 14):
template <typename Callable, typename... Args>
inline void _llk_math_eltwise_unary_sfpu_params_(
    Callable&& sfpu_func, std::uint32_t dst_index, int vector_mode = static_cast<int>(VectorMode::RC), Args&&... args)
{
    LLK_ASSERT((dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index exceeds max dest tiles");

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

// AFTER:
template <typename Callable, typename... Args>
inline void _llk_math_eltwise_unary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in,
    std::uint32_t dst_index_out,
    int vector_mode = static_cast<int>(VectorMode::RC),
    Args&&... args)
{
    LLK_ASSERT((dst_index_in < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index_in exceeds max dest tiles");
    LLK_ASSERT((dst_index_out < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index_out exceeds max dest tiles");

    // Phase 1: hardware addressed from dst_index_in.
    // Phase 2 TODO: add separate write-address setup when dst_index_in != dst_index_out.
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index_in);
```

The rest of the function body (loop over faces, SETRWC calls, clear_dst_reg_addr, etc.) is unchanged.

- [ ] **Step 3: Commit**
```bash
git add tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h
git commit -m "feat(wh): add dst_index_out to _llk_math_eltwise_unary_sfpu_params_"
```

---

## Task 2: Update BH tt-llk core

**Files:**
- Modify: `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_sfpu_params.h`

- [ ] **Step 1: Read the current file**

- [ ] **Step 2: Replace the function signature**

BH calls `_llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(dst_index)` instead of `set_dst_write_addr` directly.

```cpp
// BEFORE (line 14):
template <typename Callable, typename... Args>
inline void _llk_math_eltwise_unary_sfpu_params_(
    Callable&& sfpu_func, std::uint32_t dst_index, int vector_mode = static_cast<int>(VectorMode::RC), Args&&... args)
{
    LLK_ASSERT((dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index exceeds max dest tiles");

    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(dst_index);

// AFTER:
template <typename Callable, typename... Args>
inline void _llk_math_eltwise_unary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in,
    std::uint32_t dst_index_out,
    int vector_mode = static_cast<int>(VectorMode::RC),
    Args&&... args)
{
    LLK_ASSERT((dst_index_in < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index_in exceeds max dest tiles");
    LLK_ASSERT((dst_index_out < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()), "dst_index_out exceeds max dest tiles");

    // Phase 1: hardware addressed from dst_index_in.
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(dst_index_in);
```

Rest of the function body unchanged.

- [ ] **Step 3: Commit**
```bash
git add tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_sfpu_params.h
git commit -m "feat(bh): add dst_index_out to _llk_math_eltwise_unary_sfpu_params_"
```

---

## Task 3: Update Quasar tt-llk core

**Files:**
- Modify: `tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_sfpu_common.h`

Quasar has no `vector_mode` — uses a fixed `NUM_FACES` loop instead.

- [ ] **Step 1: Read the current file**

- [ ] **Step 2: Replace only the `_llk_math_eltwise_unary_sfpu_params_` function (lines ~84-98)**

```cpp
// BEFORE:
template <class F, class... ARGS>
inline void _llk_math_eltwise_unary_sfpu_params_(F&& sfpu_func, std::uint32_t dst_tile_index, ARGS&&... args)
{
    _llk_math_eltwise_unary_sfpu_start_(dst_tile_index);
    for (std::uint32_t face = 0; face < NUM_FACES; face++)
    {
        sfpu_func(static_cast<ARGS&&>(args)...);
        _llk_math_eltwise_unary_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_unary_sfpu_done_();
}

// AFTER:
/**
 * @brief Runs SFPU operation for a tile (default 32x32)
 * @param sfpu_func: SFPU callback (unchanged — does not receive tile indices)
 * @param dst_tile_index_in: tile in destination register to read from
 * @param dst_tile_index_out: tile in destination register to write to
 *   Phase 1: same as dst_tile_index_in. Phase 2 will use it for fork/join.
 * @param args: forwarded to sfpu_func unchanged
 */
template <class F, class... ARGS>
inline void _llk_math_eltwise_unary_sfpu_params_(
    F&& sfpu_func,
    std::uint32_t dst_tile_index_in,
    std::uint32_t dst_tile_index_out,
    ARGS&&... args)
{
    // Phase 1: addressed from dst_tile_index_in.
    _llk_math_eltwise_unary_sfpu_start_(dst_tile_index_in);

    for (std::uint32_t face = 0; face < NUM_FACES; face++)
    {
        sfpu_func(static_cast<ARGS&&>(args)...);
        _llk_math_eltwise_unary_sfpu_inc_dst_face_addr_();
    }

    _llk_math_eltwise_unary_sfpu_done_();
}
```

- [ ] **Step 3: Commit**
```bash
git add tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_sfpu_common.h
git commit -m "feat(qsr): add dst_tile_index_out to _llk_math_eltwise_unary_sfpu_params_"
```

---

## Task 4: Update WH macros file

**Files:**
- Modify: `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h`

The macro *external* signatures do not change (Layer 3 Compute API is unaffected). Only the *internal* `_llk_math_eltwise_unary_sfpu_params_` calls within each macro get a duplicated index.

- [ ] **Step 1: Read the file**

- [ ] **Step 2: Update every macro body — insert duplicate DST_IDX**

The rule is mechanical: in every macro, find `_llk_math_eltwise_unary_sfpu_params_( callback, DST_IDX, ...` and change it to `_llk_math_eltwise_unary_sfpu_params_( callback, DST_IDX, DST_IDX, ...`.

Representative examples:

```cpp
// BEFORE:
#define SFPU_UNARY_NO_PARAM_KERNEL_FN(FN, MODE, APPROXIMATE, DST_IDX) \
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::FN<APPROXIMATE>, DST_IDX, (int)VectorMode::MODE)

// AFTER:
#define SFPU_UNARY_NO_PARAM_KERNEL_FN(FN, MODE, APPROXIMATE, DST_IDX) \
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::FN<APPROXIMATE>, DST_IDX, DST_IDX, (int)VectorMode::MODE)
```

```cpp
// BEFORE:
#define SFPU_TEMPLATE_PARAMS_KERNEL_FN(FN, APPROXIMATE, IS_FP32_DEST_ACC_EN, SCALE_EN, CLAMP_NEGATIVE, ITERATIONS, DST_IDX, VECTOR_MODE, SCALE) \
    _llk_math_eltwise_unary_sfpu_params_(                                                       \
        ckernel::sfpu::FN<APPROXIMATE, IS_FP32_DEST_ACC_EN, SCALE_EN, ITERATIONS, CLAMP_NEGATIVE>, \
        DST_IDX,                                                                                 \
        VECTOR_MODE,                                                                             \
        SCALE)

// AFTER:
#define SFPU_TEMPLATE_PARAMS_KERNEL_FN(FN, APPROXIMATE, IS_FP32_DEST_ACC_EN, SCALE_EN, CLAMP_NEGATIVE, ITERATIONS, DST_IDX, VECTOR_MODE, SCALE) \
    _llk_math_eltwise_unary_sfpu_params_(                                                       \
        ckernel::sfpu::FN<APPROXIMATE, IS_FP32_DEST_ACC_EN, SCALE_EN, ITERATIONS, CLAMP_NEGATIVE>, \
        DST_IDX,                                                                                 \
        DST_IDX,                                                                                 \
        VECTOR_MODE,                                                                             \
        SCALE)
```

Full list of macros to update (all in this file):
`SFPU_COMP_INT32_KERNEL`, `SFPU_COMP_INT32_KERNEL_UNDERSCORE`,
`SFPU_UNARY_ONE_PARAM_KERNEL_FN` (both definitions),
`SFPU_UNARY_ONE_PARAM_KERNEL_EXTRA_PARAM`,
`SFPU_UNARY_ONE_PARAM_KERNEL_DATA_FORMAT_EXTRA_PARAM`,
`SFPU_UNARY_TWO_PARAM_KERNEL_FN`, `SFPU_UNARY_TWO_PARAM_KERNEL_WITH_DST_ACCUM`,
`SFPU_UNARY_THREE_PARAM_KERNEL_FN`, `SFPU_UNARY_THREE_PARAM_KERNEL_WITH_DST_ACCUM`,
`SFPU_UNARY_NO_PARAM_KERNEL_FN`, `SFPU_UNARY_NO_PARAM_KERNEL_FN_ITERATIONS`,
`SFPU_UNARY_NO_PARAM_KERNEL_WITH_TYPE_AND_ITERATIONS`,
`SFPU_UNARY_PARAMS_KERNEL_EXTRA_ARGS`, `SFPU_TEMPLATE_PARAMS_KERNEL_FN`,
`SFPU_UNARY_ONE_PARAM_KERNEL_FN_FLOAT`, `SFPU_UNARY_ONE_PARAM_KERNEL_FN_INT`,
`SFPU_ONE_PARAM_KERNEL`, `SFPU_TWO_PARAM_KERNEL`, `SFPU_TWO_PARAM_KERNEL_ONE_RUNTIME`,
`SFPU_THREE_PARAM_KERNEL_ITER_FIRST`, `SFPU_THREE_PARAM_KERNEL_FP32_FIRST`,
`SFPU_FOUR_PARAM_KERNEL_ITER_FIRST_FN`, `SFPU_FOUR_PARAM_KERNEL_FP32_FIRST_FN`,
`SFPU_FIVE_PARAM_KERNEL_ITER_FIRST_FN`,
`SFPU_UNARY_KERNEL_THREE_TEMPLATE_ARGS_FN`,
`SFPU_ZERO_KERNEL`, `SFPU_ZERO_KERNEL_TYPE`,
`SFPU_UNARY_NO_PARAM_KERNEL_LOG1P_FN`

- [ ] **Step 3: Verify Layer 3 is untouched**
```bash
# No Layer 3 Compute API files should need editing
grep -rn "SFPU_UNARY_NO_PARAM_KERNEL_FN\|SFPU_TEMPLATE_PARAMS_KERNEL_FN" \
    tt_metal/hw/inc/api/compute/ | wc -l
# Count should match pre-change count (no edits to these files)
```

- [ ] **Step 4: Commit**
```bash
git add tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h
git commit -m "feat(wh): duplicate dst_index in sfpu macros for in/out split"
```

---

## Task 5: Update BH macros file

**Files:**
- Modify: `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h`

Identical change to Task 4. The BH macros file has the same macro set with the same bodies.

- [ ] **Step 1: Read the file**

- [ ] **Step 2: Apply identical changes as Task 4**

All 28+ macros: insert `DST_IDX,` as the new second positional argument after the first `DST_IDX` argument in every `_llk_math_eltwise_unary_sfpu_params_` call.

- [ ] **Step 3: Commit**
```bash
git add tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h
git commit -m "feat(bh): duplicate dst_index in sfpu macros for in/out split"
```

---

## Task 6: Update WH wrapper files (39 files)

**Files:**
- Modify: all 39 `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_*.h` files that directly call `_llk_math_eltwise_unary_sfpu_params_` (excluding `macros.h`)

- [ ] **Step 1: Enumerate all call sites**
```bash
grep -rn "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ \
    --include="*.h" | grep -v "macros.h"
# Produces ~39 files with direct calls
```

- [ ] **Step 2: Apply mechanical pattern to every call site**

**Pattern** (the change is the same in every file):

```cpp
// BEFORE — every wrapper calls params with (callback, dst_index, vector_mode, ...):
template <bool APPROXIMATE, bool is_fp32_dest_acc_en>
inline void llk_math_eltwise_unary_sfpu_sigmoid(uint dst_index, int vector_mode = (int)VectorMode::RC) {
    _llk_math_eltwise_unary_sfpu_params_(
        sfpu::calculate_sigmoid<APPROXIMATE, is_fp32_dest_acc_en, 8>, dst_index, vector_mode);
}

// AFTER — duplicate the index:
template <bool APPROXIMATE, bool is_fp32_dest_acc_en>
inline void llk_math_eltwise_unary_sfpu_sigmoid(uint dst_index, int vector_mode = (int)VectorMode::RC) {
    _llk_math_eltwise_unary_sfpu_params_(
        sfpu::calculate_sigmoid<APPROXIMATE, is_fp32_dest_acc_en, 8>, dst_index, dst_index, vector_mode);
}
```

The index variable may be named `dst_index`, `idx`, `idst`, or similar — duplicate whichever variable is present. The wrapper function signature itself does not change.

For files with multiple `_llk_math_eltwise_unary_sfpu_params_` calls (e.g. `llk_math_eltwise_unary_sfpu_topk.h`, `llk_math_eltwise_unary_sfpu_reduce.h`), update each call site individually.

- [ ] **Step 3: Verify all WH calls now pass two index args**
```bash
grep -A2 "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_sigmoid.h
# Expected: shows callback, dst_index, dst_index, vector_mode
```

- [ ] **Step 4: Commit**
```bash
git add tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/
git commit -m "feat(wh): duplicate dst_index in llk wrapper functions for in/out split"
```

---

## Task 7: Update BH wrapper files (39 files)

**Files:**
- Modify: all 39 `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_*.h` files (direct callers, excluding `macros.h`)

- [ ] **Step 1: Enumerate all call sites**
```bash
grep -rn "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ \
    --include="*.h" | grep -v "macros.h"
```

- [ ] **Step 2: Apply identical pattern as Task 6**

Same mechanical change: duplicate the `dst_index` argument. BH wrappers have the same structure as WH wrappers.

- [ ] **Step 3: Commit**
```bash
git add tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/
git commit -m "feat(bh): duplicate dst_index in llk wrapper functions for in/out split"
```

---

## Task 8: Update TTNN deepseek direct callers (5 files)

These files directly `#include "llk_math_eltwise_unary_sfpu_params.h"` and call `_llk_math_eltwise_unary_sfpu_params_` without going through macros or wrapper functions.

**Files:**
- Modify: `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/bias_bcast_sfpu.h`
- Modify: `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/top8_merge_sfpu.h`
- Modify: `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/top8_sfpu.h`
- Modify: `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/top2_sum_sfpu.h`
- Modify: `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/top4_sfpu.h`

- [ ] **Step 1: Read each file and find the exact call**
```bash
grep -n "_llk_math_eltwise_unary_sfpu_params_" \
    ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/*.h
```

- [ ] **Step 2: Apply duplicate-index pattern to each call**

**bias_bcast_sfpu.h** (line 141):
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_add_bias_, input_index, VectorMode::RC_custom);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_add_bias_, input_index, input_index, VectorMode::RC_custom);
```

**top8_merge_sfpu.h** (line 439):
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_top8_merge_<column_idx>, 0, VectorMode::RC_custom);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_top8_merge_<column_idx>, 0, 0, VectorMode::RC_custom);
```

**top2_sum_sfpu.h** (line 159):
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_top2_calculate_top2_, dst_index, VectorMode::RC_custom);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_top2_calculate_top2_, dst_index, dst_index, VectorMode::RC_custom);
```

**top4_sfpu.h** (line 172):
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_calculate_top4_, dst_index, VectorMode::RC_custom);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_calculate_top4_, dst_index, dst_index, VectorMode::RC_custom);
```

**top8_sfpu.h** (line 617):
```cpp
// BEFORE:
inline void _llk_math_top8_tile_(uint32_t tile_index, uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_calculate_top8_tile_, dst_index, VectorMode::RC_custom, tile_index);
}

// AFTER:
inline void _llk_math_top8_tile_(uint32_t tile_index, uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_calculate_top8_tile_, dst_index, dst_index, VectorMode::RC_custom, tile_index);
}
```

- [ ] **Step 3: Commit**
```bash
git add ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/
git commit -m "feat(ttnn): duplicate dst_index in deepseek SFPU direct callers for in/out split"
```

---

## Task 9: Update Layer 3 API and programming example direct callers (2 files)

**Files:**
- Modify: `tt_metal/hw/inc/api/compute/eltwise_unary/erf_erfc.h`
- Modify: `tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp`

Both files bypass the macro layer and call `_llk_math_eltwise_unary_sfpu_params_` directly.

- [ ] **Step 1: Update `erf_erfc.h` (line 66)**

`erfc_tile` is the only function in this file that calls `_llk_math_eltwise_unary_sfpu_params_` directly — `erf_tile` goes through the `SFPU_UNARY_NO_PARAM_KERNEL_FN` macro which is already handled by Task 4/5.

```cpp
// BEFORE (line 66):
ALWI void erfc_tile(uint32_t idst) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(sfpu::calculate_erfc<>, idst, (int)VectorMode::RC));
}

// AFTER:
ALWI void erfc_tile(uint32_t idst) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(sfpu::calculate_erfc<>, idst, idst, (int)VectorMode::RC));
}
```

- [ ] **Step 2: Update `tiles_smoothstep.cpp` (line 59)**

```cpp
// BEFORE (line 59):
inline void my_smoothstep_tiles(uint32_t idx_dst0, float edge0, float edge1, float inv_delta) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(smoothstep_tile_face, idx_dst0, VectorMode::RC, edge0, edge1, inv_delta));
}

// AFTER:
inline void my_smoothstep_tiles(uint32_t idx_dst0, float edge0, float edge1, float inv_delta) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(smoothstep_tile_face, idx_dst0, idx_dst0, VectorMode::RC, edge0, edge1, inv_delta));
}
```

- [ ] **Step 3: Commit**
```bash
git add tt_metal/hw/inc/api/compute/eltwise_unary/erf_erfc.h
git add tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp
git commit -m "feat(api): duplicate dst_index in erf_erfc and smoothstep example for in/out split"
```

---

## Task 10: Update models/demos deepseek direct callers (4 files)

**Files:**
- Modify: `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_add_rsqrt.h`
- Modify: `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_deepseek_moe_gate_topk_single_face.h`
- Modify: `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_deepseek_moe_gate_topk_single_face.h`
- Modify: `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/sdpa.h`

- [ ] **Step 1: Find all call sites**
```bash
grep -rn "_llk_math_eltwise_unary_sfpu_params_" models/demos/deepseek_v3_b1/
```

- [ ] **Step 2: Read each file and apply the duplicate-index pattern**

For each of the call sites found: read the surrounding context to identify the index variable, then insert a duplicate as the new second positional argument (before the `VectorMode` or `vector_mode` argument).

- [ ] **Step 3: Commit**
```bash
git add models/demos/deepseek_v3_b1/
git commit -m "feat(models): duplicate dst_index in deepseek v3 SFPU callers for in/out split"
```

---

## Task 11: Update tt-llk test files (5 files)

**Files:**
- Modify: `tt_metal/tt-llk/tests/sources/quasar/sfpu_nonlinear_quasar_test.cpp`
- Modify: `tt_metal/tt-llk/tests/sources/quasar/sfpu_rsqrt_quasar_test.cpp`
- Modify: `tt_metal/tt-llk/tests/sources/quasar/sfpu_square_quasar_test.cpp`
- Modify: `tt_metal/tt-llk/tests/sources/quasar/sfpu_square_trisc3_quasar_test.cpp`
- Modify: `tt_metal/tt-llk/tests/sources/topk_test.cpp`

- [ ] **Step 1: Find all call sites**
```bash
grep -n "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/tt-llk/tests/sources/quasar/*.cpp \
    tt_metal/tt-llk/tests/sources/topk_test.cpp
```

- [ ] **Step 2: Update Quasar test calls (no vector_mode)**

Quasar params signature: `(callback, dst_tile_index_in, dst_tile_index_out, ...args)`. No `vector_mode`.

Example from `sfpu_square_quasar_test.cpp`:
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(
    ckernel::sfpu::_calculate_square_, params.DST_INDEX + i, num_sfpu_iterations);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(
    ckernel::sfpu::_calculate_square_, params.DST_INDEX + i, params.DST_INDEX + i, num_sfpu_iterations);
```

Example from `sfpu_nonlinear_quasar_test.cpp` (apply to all ~8 calls):
```cpp
// BEFORE:
_llk_math_eltwise_unary_sfpu_params_(_calculate_exp_<true>, tile_idx, num_sfpu_iterations);
// AFTER:
_llk_math_eltwise_unary_sfpu_params_(_calculate_exp_<true>, tile_idx, tile_idx, num_sfpu_iterations);
```

- [ ] **Step 3: Update WH/BH topk_test.cpp calls (has vector_mode)**

```cpp
// BEFORE (line ~340, and similar at lines ~353, ~365, ~376):
_llk_math_eltwise_unary_sfpu_params_(
    ckernel::sfpu::calculate_bitonic_topk_phases_steps<APPROX, is_fp32_dest_acc_en, TOPK_STABLE_SORT>,
    dst_index,
    vector_mode,
    TOPK_SORT_DIRECTION, end_phase, start_phase, end_step, start_step);

// AFTER:
_llk_math_eltwise_unary_sfpu_params_(
    ckernel::sfpu::calculate_bitonic_topk_phases_steps<APPROX, is_fp32_dest_acc_en, TOPK_STABLE_SORT>,
    dst_index,
    dst_index,
    vector_mode,
    TOPK_SORT_DIRECTION, end_phase, start_phase, end_step, start_step);
```

Apply the same `dst_index, dst_index` duplication to all 4 call sites in `topk_test.cpp`.

- [ ] **Step 4: Commit**
```bash
git add tt_metal/tt-llk/tests/sources/quasar/ tt_metal/tt-llk/tests/sources/topk_test.cpp
git commit -m "feat(tests): duplicate dst_index in sfpu test calls for in/out split"
```

---

## Task 12: Update documentation examples (2 files)

**Files:**
- Modify: `docs/source/tt-metalium/tt_metal/examples/custom_sfpi_smoothstep.rst`
- Modify: `docs/source/tt-metalium/tt_metal/examples/custom_sfpi_add.rst`

- [ ] **Step 1: Update `custom_sfpi_smoothstep.rst`**

Read the file first. At line ~198, find the `my_smoothstep_tile` code block and update:

```cpp
// BEFORE:
inline void my_smoothstep_tile(uint32_t idx_dst0, float edge0, float edge1, float inv_delta) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(
        smoothstep_tile_face,
        idx_dst0,
        VectorMode::RC,
        edge0, edge1, inv_delta));
}

// AFTER:
inline void my_smoothstep_tile(uint32_t idx_dst0, float edge0, float edge1, float inv_delta) {
    MATH(_llk_math_eltwise_unary_sfpu_params_(
        smoothstep_tile_face,
        idx_dst0,  // dst_index_in: tile to read from
        idx_dst0,  // dst_index_out: tile to write to (same for standard unary ops)
        VectorMode::RC,
        edge0, edge1, inv_delta));
}
```

Also update the prose at line ~210 to mention the new second index argument.

- [ ] **Step 2: Update `custom_sfpi_add.rst`**

At line ~209, update the description line:
```rst
// BEFORE:
*  ``_llk_math_eltwise_unary_sfpu_params_``: For functions with one input tile (e.g., ``sin``, ``exp``).

// AFTER:
*  ``_llk_math_eltwise_unary_sfpu_params_``: For functions with one input tile (e.g., ``sin``, ``exp``).
   The second and third positional arguments are ``dst_index_in`` and ``dst_index_out``; pass the same value
   for standard in-place unary ops.
```

- [ ] **Step 3: Commit**
```bash
git add docs/source/tt-metalium/tt_metal/examples/custom_sfpi_smoothstep.rst
git add docs/source/tt-metalium/tt_metal/examples/custom_sfpi_add.rst
git commit -m "docs: update sfpu examples for dst_index_in/out parameter split"
```

---

## Task 13: Final verification

tt-llk is in-tree — no submodule bump needed. Verify the key invariants hold.

- [ ] **Step 1: Verify only the expected Layer 3 Compute API file was modified**
```bash
git diff HEAD -- tt_metal/hw/inc/api/compute/
# Expected: only erf_erfc.h shows a diff (the erfc_tile direct call)
# All other Layer 3 Compute API files must be untouched
```

- [ ] **Step 2: Verify no callback signatures were changed**
```bash
git diff HEAD -- "*.h" | grep "^+.*void calculate_" | head
# Expected: no output — callbacks are untouched
```

- [ ] **Step 3: Verify all direct call sites now pass two index args**
```bash
# Count remaining single-index calls — should be zero after all tasks complete
grep -rn "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/ckernels/ ttnn/ models/demos/deepseek_v3_b1/ tt_metal/tt-llk/tests/ \
    tt_metal/hw/inc/api/compute/ tt_metal/programming_examples/ \
    --include="*.h" --include="*.cpp" | grep -v "macros.h" | grep -v "dst_index_in" | head
# Expected: no output
```

---

## Self-Review

### Spec Coverage Check

| Requirement | Covered by |
|-------------|-----------|
| `_llk_math_eltwise_unary_sfpu_params_` accepts `dst_index_in` and `dst_index_out` | Tasks 1, 2, 3 |
| Backward compat — all existing callers get same-tile behaviour | Tasks 4–12 (duplicate index) |
| Wormhole B0 supported | Tasks 1, 4, 6 |
| Blackhole supported | Tasks 2, 5, 7 |
| Quasar supported | Task 3 |
| TTNN deepseek kernels compile | Task 8 |
| Layer 3 API + programming example direct callers | Task 9 |
| models/demos deepseek kernels compile | Task 10 |
| tt-llk tests still pass | Task 11 |
| Docs updated | Task 12 |
| Layer 3 Compute API — only `erf_erfc.h` changed (direct caller) | Verified in Task 13 |
| Callbacks (`calculate_*`) unchanged | Design decision — no task needed |

### Placeholder Scan

No TBD/TODO left in code examples within this plan. Phase 2 work (hardware-level SFPU read/write address separation when `dst_index_in != dst_index_out`) is acknowledged via a comment in Tasks 1-3 and is intentionally a follow-up ticket.

### Type Consistency

- WH/BH params: `(Callable&&, uint32_t dst_index_in, uint32_t dst_index_out, int vector_mode, Args&&...)`
- QSR params: `(F&&, uint32_t dst_tile_index_in, uint32_t dst_tile_index_out, ARGS&&...)`
- All call sites duplicate a `uint`/`uint32_t` variable consistently; no int/uint mismatch.
- Callbacks called as `sfpu_func(args...)` — indices never appear in callback invocations (by design).
