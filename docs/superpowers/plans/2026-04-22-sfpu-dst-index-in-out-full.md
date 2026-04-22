# SFPU Unary `dst_index_in` / `dst_index_out` Full Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `_llk_math_eltwise_unary_sfpu_params_` actually support different `dst_index_in` and `dst_index_out` so the SFPU reads input from one destination tile and writes output to another — enabling compiler-driven fork/join fusion patterns (GitHub issue #30298).

**Architecture:** Follow the existing binary SFPU pattern exactly. The params function sets the hardware base address to 0 and passes `(dst_index_in, dst_index_out)` as the first two arguments to every callback. Each callback uses `sfpi::dst_reg[dst_index_in * 32]` to read and `sfpi::dst_reg[dst_index_out * 32]` to write. Existing callers already pass `dst_index, dst_index` (same tile for backward compat), so all existing ops remain in-place by default.

**Reference:** `_llk_math_eltwise_binary_sfpu_params_` (WH/BH) — already implemented correctly with this exact pattern using `dst_index_in0`, `dst_index_in1`, `dst_index_out`. Binary callbacks receive tile indices and use `sfpi::dst_reg[idx * 32]`.

**Tech Stack:** C++17, sfpi DSL, Tensix ISA. Three architectures: Wormhole B0 (WH), Blackhole (BH), Quasar (QSR).

---

## Key Constant

Every callback that moves from relative (`dst_reg[0]`) to absolute (`dst_reg[n * 32]`) addressing must use:

```cpp
constexpr uint SFP_DST_TILE_ROWS = 32;  // sfpi rows per 32x32 tile
```

This matches the binary callback convention (`dst_tile_size_sfpi = 32`).

---

## Layer Map

```
Layer 1 params:  tt_metal/tt-llk/tt_llk_{wh,bh}/llk_lib/llk_math_eltwise_unary_sfpu_params.h
                 tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_sfpu_common.h

Layer 2 outer:   tt_metal/hw/ckernels/{wh,bh}/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h
  — direct sfpi:  calculate_abs(), calculate_sigmoid(), etc.
  — thin wrapper: calculate_square() → _calculate_square_(), etc.

Layer 2 inner:   tt_metal/tt-llk/tt_llk_{wh,bh}/common/inc/sfpu/ckernel_sfpu_*.h
                 tt_metal/tt-llk/tt_llk_quasar/common/inc/sfpu/ckernel_sfpu_*.h
  Contains _calculate_*_() implementations
```

**Callback calling convention after this plan:**
```
params calls:   sfpu_func(dst_index_in, dst_index_out, extra_args...)
outer receives: (uint dst_index_in, uint dst_index_out, extra_args...)
inner receives: (uint dst_index_in, uint dst_index_out, extra_args...)
```

---

## File Count

| Group | Files | Change |
|-------|-------|--------|
| WH params | 1 | Change start to 0, pass indices to callback |
| BH params | 1 | Same |
| QSR params | 1 | Same |
| WH inner callbacks | 52 | Add `(uint in, uint out)`, change `dst_reg[0]` addressing |
| BH inner callbacks | 52 | Same (different ADDR_MODs but same sfpi transformation) |
| QSR inner callbacks | 14 | Convert to sfpi DSL |
| WH outer callbacks | ~90 | Direct sfpi: update addressing. Thin wrappers: add+forward params |
| BH outer callbacks | ~98 | Same |

---

## Task 1: Amend WH params — pass indices to callback

**File:** `tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h`

This amends commit `3553b24` (already has `dst_index_in`/`dst_index_out` signature). Change:
1. `set_dst_write_addr(dst_index_in)` → `set_dst_write_addr(0)` (base = 0, like binary)
2. Remove the Phase 1 TODO comment
3. Pass `(dst_index_in, dst_index_out, args...)` to `sfpu_func` in every branch

- [ ] **Step 1: Read the current file**

```
Read: tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h
```

- [ ] **Step 2: Apply the change**

```cpp
// BEFORE (current Phase 1 state):
    LLK_ASSERT(..., "dst_index_in exceeds max dest tiles");
    LLK_ASSERT(..., "dst_index_out exceeds max dest tiles");

    // Phase 1: hardware addressed from dst_index_in.
    // Phase 2 TODO: add separate write-address setup when dst_index_in != dst_index_out.
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index_in);
    math::set_addr_mod_base();
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    VectorMode mode = static_cast<VectorMode>(vector_mode);
    if (mode == VectorMode::R) {
        for (int face = 0; face < 2; face++) {
            std::forward<Callable>(sfpu_func)(std::forward<Args>(args)...);
            ...
        }
    } else if (mode == VectorMode::C) {
        for (int face = 0; face < 2; face++) {
            std::forward<Callable>(sfpu_func)(std::forward<Args>(args)...);
            ...
        }
    } else if (mode == VectorMode::RC) {
        for (int face = 0; face < 4; face++) {
            std::forward<Callable>(sfpu_func)(std::forward<Args>(args)...);
            ...
        }
    } else {
        std::forward<Callable>(sfpu_func)(std::forward<Args>(args)...);
    }

// AFTER:
    LLK_ASSERT(..., "dst_index_in exceeds max dest tiles");
    LLK_ASSERT(..., "dst_index_out exceeds max dest tiles");

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    math::set_addr_mod_base();
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    VectorMode mode = static_cast<VectorMode>(vector_mode);
    if (mode == VectorMode::R) {
        for (int face = 0; face < 2; face++) {
            std::forward<Callable>(sfpu_func)(dst_index_in, dst_index_out, std::forward<Args>(args)...);
            ...
        }
    } else if (mode == VectorMode::C) {
        for (int face = 0; face < 2; face++) {
            std::forward<Callable>(sfpu_func)(dst_index_in, dst_index_out, std::forward<Args>(args)...);
            ...
        }
    } else if (mode == VectorMode::RC) {
        for (int face = 0; face < 4; face++) {
            std::forward<Callable>(sfpu_func)(dst_index_in, dst_index_out, std::forward<Args>(args)...);
            ...
        }
    } else {
        std::forward<Callable>(sfpu_func)(dst_index_in, dst_index_out, std::forward<Args>(args)...);
    }
```

- [ ] **Step 3: Amend the existing commit**

```bash
git add tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib/llk_math_eltwise_unary_sfpu_params.h
git commit --amend --no-edit
```

---

## Task 2: Amend BH params — pass indices to callback

**File:** `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_sfpu_params.h`

Amends commit `e885fbc`. BH uses `_llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(dst_index_in)`.

- [ ] **Step 1: Read the current file**

- [ ] **Step 2: Apply the change**

```cpp
// BEFORE:
    // Phase 1: hardware addressed from dst_index_in.
    // Phase 2 TODO: ...
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(dst_index_in);
    // ...
    // In every loop body:
    std::forward<Callable>(sfpu_func)(std::forward<Args>(args)...);

// AFTER:
    _llk_math_eltwise_unary_sfpu_start_<DST_SYNC_MODE>(0);
    // ...
    // In every loop body:
    std::forward<Callable>(sfpu_func)(dst_index_in, dst_index_out, std::forward<Args>(args)...);
```

All four call sites of `sfpu_func` (R, C, RC, default branches) get the same `dst_index_in, dst_index_out` prepended.

- [ ] **Step 3: Amend the existing commit**

```bash
git add tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_sfpu_params.h
git commit --amend --no-edit
```

---

## Task 3: Amend QSR params — pass indices to callback

**File:** `tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_sfpu_common.h`

Amends commit `6284a28`. Quasar has no `vector_mode`. Uses `_llk_math_eltwise_unary_sfpu_start_(dst_tile_index_in)`.

- [ ] **Step 1: Read the current file**

- [ ] **Step 2: Apply the change**

```cpp
// BEFORE:
template <class F, class... ARGS>
inline void _llk_math_eltwise_unary_sfpu_params_(
    F&& sfpu_func, std::uint32_t dst_tile_index_in, std::uint32_t dst_tile_index_out, ARGS&&... args)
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

// AFTER:
template <class F, class... ARGS>
inline void _llk_math_eltwise_unary_sfpu_params_(
    F&& sfpu_func, std::uint32_t dst_tile_index_in, std::uint32_t dst_tile_index_out, ARGS&&... args)
{
    _llk_math_eltwise_unary_sfpu_start_(0);
    for (std::uint32_t face = 0; face < NUM_FACES; face++)
    {
        sfpu_func(dst_tile_index_in, dst_tile_index_out, static_cast<ARGS&&>(args)...);
        _llk_math_eltwise_unary_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_unary_sfpu_done_();
}
```

- [ ] **Step 3: Amend the existing commit**

```bash
git add tt_metal/tt-llk/tt_llk_quasar/llk_lib/llk_math_eltwise_unary_sfpu_common.h
git commit --amend --no-edit
```

---

## Task 4: Update WH inner callbacks — `tt_llk_wormhole_b0/common/inc/sfpu/`

**Directory:** `tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/` (52 files)

These are the `_calculate_*_` inner implementations. They currently use either sfpi DSL or raw ISA. The transformation rule:

### For sfpi-DSL callbacks (most common):

```cpp
// BEFORE — every function that reads/writes dst_reg[0]:
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_something_()
{
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        // ... compute result ...
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// AFTER — add (uint dst_index_in, uint dst_index_out) as FIRST params:
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_something_(uint dst_index_in, uint dst_index_out)
{
    constexpr uint SFP_DST_TILE_ROWS = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[dst_index_in * SFP_DST_TILE_ROWS];
        // ... compute result (unchanged) ...
        sfpi::dst_reg[dst_index_out * SFP_DST_TILE_ROWS] = result;
        sfpi::dst_reg++;
    }
}
```

### For raw-ISA callbacks that use `TTI_SFPLOAD/SFPSTORE` + `sfpi::dst_reg++`:

Convert the load/store to sfpi DSL. Example — `_calculate_square_`:

```cpp
// BEFORE:
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_square_()
{
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        sfpi::dst_reg++;
    }
}

// AFTER: Convert SFPLOAD/SFPSTORE to sfpi DSL, keep the SFPMUL as raw ISA:
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_square_(uint dst_index_in, uint dst_index_out)
{
    constexpr uint SFP_DST_TILE_ROWS = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[dst_index_in * SFP_DST_TILE_ROWS];
        sfpi::dst_reg[dst_index_out * SFP_DST_TILE_ROWS] = val * val;
        sfpi::dst_reg++;
    }
}
// Note: TTI_SFPMUL can be replaced with sfpi `val * val` since sfpi compiles to SFPMUL.
```

### For approximation-mode callbacks using SFPLOADMACRO (e.g., `_calculate_exponential_<true>`):

SFPLOADMACRO encodes both load+store in a single pipelined instruction. These cannot use relative indexing. Keep the hardware counter pre-set approach:

```cpp
// BEFORE:
template <bool APPROXIMATION_MODE, bool SCALE_EN, int ITERATIONS, bool CLAMP_NEGATIVE, bool is_fp32_dest_acc_en>
void _calculate_exponential_(const std::uint16_t exp_base_scale_factor)
{
    if constexpr (!APPROXIMATION_MODE) {
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat val = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = ...;
            sfpi::dst_reg++;
        }
    } else {
        // SFPLOADMACRO variant with hardcoded offsets 0,2,4,6,...
        TTI_SFPLOADMACRO(0, 0, 3, 0); // offset 0
        // ...
    }
}

// AFTER:
template <bool APPROXIMATION_MODE, bool SCALE_EN, int ITERATIONS, bool CLAMP_NEGATIVE, bool is_fp32_dest_acc_en>
void _calculate_exponential_(uint dst_index_in, uint dst_index_out, const std::uint16_t exp_base_scale_factor)
{
    if constexpr (!APPROXIMATION_MODE) {
        constexpr uint SFP_DST_TILE_ROWS = 32;
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat val = sfpi::dst_reg[dst_index_in * SFP_DST_TILE_ROWS];
            sfpi::dst_reg[dst_index_out * SFP_DST_TILE_ROWS] = ...;
            sfpi::dst_reg++;
        }
    } else {
        // SFPLOADMACRO variant: in/out tile MUST be equal (hardware limitation).
        // Pre-set the hardware counter to the correct tile position.
        // ASSERT(dst_index_in == dst_index_out) would be ideal but not available at runtime.
        // The hardware counter was reset to 0 by set_dst_write_addr(0) in the params function.
        // Restore it to the tile base for this SFPLOADMACRO sequence:
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 0, 0, dst_index_in * SFP_DST_TILE_ROWS, p_setrwc::SET_D);
        // ... rest of SFPLOADMACRO sequence unchanged ...
    }
}
```

Wait — SETRWC takes a compile-time immediate for the increment, not a runtime value. Use `math::set_dst_write_addr_raw(dst_index_in * 32)` or equivalent if available, OR keep the SFPLOADMACRO callbacks as a special case where `dst_index_in` must equal `dst_index_out` and the params function needs adjustment. See the note below.

> **NOTE on SFPLOADMACRO callbacks**: The approximation-mode exponential (and any other callback using `TTI_SFPLOADMACRO` with fixed sub-offsets) cannot support `dst_index_in != dst_index_out` in the current implementation. These callbacks use a hardware macro pipeline that encodes both load-from and store-to in a single instruction stream. For these callbacks:
> - Add `(uint dst_index_in, uint dst_index_out)` to the signature (for API consistency)
> - Call `math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index_in)` at the top of the callback body to restore the hardware counter to the tile base (since params now sets it to 0)
> - The SFPLOADMACRO sequence itself is unchanged

For the SFPLOADMACRO case specifically, the `_calculate_exponential_` inner function body for `APPROXIMATION_MODE=true` adds:

```cpp
// At the top of the APPROXIMATION_MODE branch, before the SFPLOADMACRO sequence:
math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index_in);
TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
```

This works because `math::set_dst_write_addr` is already called in the params function (with 0), so calling it again with `dst_index_in` inside the callback overrides it to the right tile. The SFPLOADMACRO then addresses from the correct base. For in==out (the existing use case), this is equivalent to the old behavior.

- [ ] **Step 1: Enumerate all files with `dst_reg[0]` pattern**

```bash
grep -l "dst_reg\[0\]\|dst_reg\+\+" \
    tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/ckernel_sfpu_*.h
```

- [ ] **Step 2: Apply transformation to each file**

For each file found, an agent should:
1. Read the file
2. Identify all `_calculate_*_` functions
3. Add `(uint dst_index_in, uint dst_index_out)` as first parameters
4. For sfpi-DSL: add `constexpr uint SFP_DST_TILE_ROWS = 32;` inside the loop, change `dst_reg[0]` reads to `dst_reg[dst_index_in * SFP_DST_TILE_ROWS]`, writes to `dst_reg[dst_index_out * SFP_DST_TILE_ROWS]`
5. For TTI_SFPLOAD/SFPSTORE with `sfpi::dst_reg++`: convert load to sfpi DSL, convert store to sfpi DSL
6. For SFPLOADMACRO: add `math::set_dst_write_addr` call at top, keep rest unchanged

- [ ] **Step 3: Commit**

```bash
git add tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/
git commit -m "feat(wh-llk): add dst_index_in/out to inner _calculate_*_ callbacks"
```

---

## Task 5: Update BH inner callbacks — `tt_llk_blackhole/common/inc/sfpu/`

**Directory:** `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/` (52 files)

Identical transformation rules as Task 4. BH files differ in ADDR_MOD constants (uses ADDR_MOD_7 where WH uses ADDR_MOD_3) but the sfpi DSL transformation is the same.

- [ ] **Step 1: Enumerate files**

```bash
grep -l "dst_reg\[0\]\|dst_reg\+\+" \
    tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_*.h
```

- [ ] **Step 2: Apply identical transformation as Task 4**

Same rules: add `(uint dst_index_in, uint dst_index_out)`, `SFP_DST_TILE_ROWS = 32`, update addressing.

For BH-specific SFPLOADMACRO callbacks: same pre-set approach as WH.

- [ ] **Step 3: Commit**

```bash
git add tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/
git commit -m "feat(bh-llk): add dst_index_in/out to inner _calculate_*_ callbacks"
```

---

## Task 6: Update Quasar inner callbacks

**Directory:** `tt_metal/tt-llk/tt_llk_quasar/common/inc/sfpu/` (14 files)

Quasar callbacks use `TTI_SFPLOAD/SFPSTORE` with `_incr_counters_<SFP_ROWS>()` for advancement (not `sfpi::dst_reg++`). Convert to sfpi DSL using `dst_reg[idx * SFP_DST_TILE_ROWS]`.

Quasar `SFP_ROWS = 2` (2 hardware rows per sfpi operation, vs WH's 1), so the tile size in sfpi rows may differ. Verify `SFP_DST_TILE_ROWS` by checking how many `_incr_counters_<SFP_ROWS>()` calls per tile (NUM_FACES × iterations_per_face × SFP_ROWS = tile rows in sfpi units).

For the 14 Quasar files, example transformation for `ckernel_sfpu_square.h`:

```cpp
// BEFORE:
inline void _calculate_square_(const int iterations)
{
    for (int d = 0; d < iterations; d++) {
        _calculate_square_sfp_rows_<false>();
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();
    }
}
// And _calculate_square_sfp_rows_:
inline void _calculate_square_sfp_rows_()
{
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, 0);
}

// AFTER — use sfpi DSL to support absolute indexing:
inline void _calculate_square_(uint dst_tile_index_in, uint dst_tile_index_out, const int iterations)
{
    constexpr uint SFP_DST_TILE_ROWS = 32; // verify for Quasar (NUM_FACES * SFP_ROWS * iterations_per_face)
    for (int d = 0; d < iterations; d++) {
        sfpi::vFloat val = sfpi::dst_reg[dst_tile_index_in * SFP_DST_TILE_ROWS];
        sfpi::dst_reg[dst_tile_index_out * SFP_DST_TILE_ROWS] = val * val;
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();
    }
}
```

> **Note on SFP_DST_TILE_ROWS for Quasar**: Verify the correct value by checking: `NUM_FACES * NUM_SFP_ITERATIONS * SFP_ROWS`. For Quasar, if `NUM_FACES=4`, `iterations=8`, `SFP_ROWS=2`, then 4*8*2=64... or check how `set_dst_write_addr<Tile32x32>(1)` is offset from `set_dst_write_addr<Tile32x32>(0)` in hardware. Use the same value as binary sfpu if available.

- [ ] **Step 1: Enumerate files with SFPLOAD/SFPSTORE patterns**

```bash
grep -l "TTI_SFPLOAD\|TTI_SFPSTORE\|_calculate_" \
    tt_metal/tt-llk/tt_llk_quasar/common/inc/sfpu/ckernel_sfpu_*.h
```

- [ ] **Step 2: Verify SFP_DST_TILE_ROWS constant for Quasar**

Check if there is a `dst_tile_size_sfpi` or similar constant defined elsewhere in Quasar. If not, verify by examining how the hardware counter advances per tile in the params function `_llk_math_eltwise_unary_sfpu_start_(1)` vs `start_(0)`.

- [ ] **Step 3: Apply conversion to all 14 files**

For each file: add `(uint dst_tile_index_in, uint dst_tile_index_out)` as first params to each `_calculate_*_` function, convert TTI_SFPLOAD to sfpi DSL reads, convert TTI_SFPSTORE to sfpi DSL writes, keep `_incr_counters_`.

- [ ] **Step 4: Commit**

```bash
git add tt_metal/tt-llk/tt_llk_quasar/common/inc/sfpu/
git commit -m "feat(qsr-llk): add dst_tile_index_in/out to Quasar _calculate_*_ callbacks"
```

---

## Task 7: Update WH outer callbacks — `hw/ckernels/wormhole_b0/...`

**Directory:** `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h` (~90 files)

Two sub-types:

### 7a: Direct sfpi implementations (e.g., `calculate_abs`, `calculate_sigmoid`)

These directly implement the loop using sfpi DSL. Update like Task 4.

```cpp
// BEFORE:
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_abs() {
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[0];
        dst_reg[0] = sfpi::abs(v);
        dst_reg++;
    }
}

// AFTER:
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_abs(uint dst_index_in, uint dst_index_out) {
    constexpr uint SFP_DST_TILE_ROWS = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[dst_index_in * SFP_DST_TILE_ROWS];
        dst_reg[dst_index_out * SFP_DST_TILE_ROWS] = sfpi::abs(v);
        dst_reg++;
    }
}
```

### 7b: Thin wrappers that call inner `_calculate_*_` functions (e.g., `calculate_square`, `calculate_exponential`)

These just forward the call. Add `(uint dst_index_in, uint dst_index_out)` to their signature and pass through:

```cpp
// BEFORE:
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_square() {
    _calculate_square_<APPROXIMATION_MODE, ITERATIONS>();
}

// AFTER:
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_square(uint dst_index_in, uint dst_index_out) {
    _calculate_square_<APPROXIMATION_MODE, ITERATIONS>(dst_index_in, dst_index_out);
}
```

For thin wrappers where the inner function has ADDITIONAL parameters (e.g., `calculate_exponential` takes `scale_factor`):

```cpp
// BEFORE:
void calculate_exponential(const uint exp_base_scale_factor) {
    _calculate_exponential_<APPROX, SCALE_EN, ITER, CLAMP, fp32>(exp_base_scale_factor);
}

// AFTER:
void calculate_exponential(uint dst_index_in, uint dst_index_out, const uint exp_base_scale_factor) {
    _calculate_exponential_<APPROX, SCALE_EN, ITER, CLAMP, fp32>(dst_index_in, dst_index_out, exp_base_scale_factor);
}
```

- [ ] **Step 1: Enumerate all WH outer callback files**

```bash
grep -rn "^inline void calculate_\|^void calculate_\|^template.*\n.*inline void calculate_" \
    tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h | head -50
```

- [ ] **Step 2: Apply transformation to all ~90 files**

Use an agent to process all files in the directory. For each `calculate_*` function:
- Add `uint dst_index_in, uint dst_index_out` as the FIRST two parameters
- If the function body uses `dst_reg[0]`: change to `dst_reg[dst_index_in * 32]` / `dst_reg[dst_index_out * 32]`
- If the function body calls an inner `_calculate_*_()`: pass `dst_index_in, dst_index_out` as first args

- [ ] **Step 3: Commit**

```bash
git add tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/
git commit -m "feat(wh): add dst_index_in/out to outer unary sfpu calculate_*() callbacks"
```

---

## Task 8: Update BH outer callbacks — `hw/ckernels/blackhole/...`

**Directory:** `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h` (~98 files)

Identical transformation to Task 7. BH and WH outer callbacks have the same structure (different ADDR_MODs in raw ISA, same sfpi DSL).

- [ ] **Step 1: Enumerate files**

```bash
grep -l "^inline void calculate_\|dst_reg\[0\]" \
    tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h
```

- [ ] **Step 2: Apply identical transformation as Task 7**

- [ ] **Step 3: Commit**

```bash
git add tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/
git commit -m "feat(bh): add dst_index_in/out to outer unary sfpu calculate_*() callbacks"
```

---

## Task 9: Verify macro/wrapper/TTNN caller chain is intact

The macros (`llk_math_eltwise_unary_sfpu_macros.h`) call `_llk_math_eltwise_unary_sfpu_params_(callback, DST_IDX, DST_IDX, mode, extra_args...)`. The params function now calls `callback(DST_IDX, DST_IDX, extra_args...)`. The callbacks now accept `(uint in, uint out, extra_args...)`. This chain should compile correctly.

The Layer 2 wrapper functions (e.g., `llk_math_eltwise_unary_sfpu_sigmoid(uint dst_index, ...)`) call `_llk_math_eltwise_unary_sfpu_params_(calculate_sigmoid<...>, dst_index, dst_index, vector_mode)`. These do NOT change.

- [ ] **Step 1: Verify all macro files unchanged**

```bash
git diff HEAD -- tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h
git diff HEAD -- tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h
# Expected: no changes since the original Phase 1 macros commit
```

- [ ] **Step 2: Verify Layer 3 + TTNN + models chain**

```bash
# These files already have dst_index, dst_index from Phase 1 -- no further change needed
grep -n "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/inc/api/compute/eltwise_unary/erf_erfc.h \
    tt_metal/programming_examples/custom_sfpi_smoothstep/kernels/compute/tiles_smoothstep.cpp
# Expected: both show the duplicated index pattern (e.g., idst, idst or idx_dst0, idx_dst0)
```

- [ ] **Step 3: Verify no remaining single-index calls across the whole repo**

```bash
# This grep looks for calls where the callback is followed by a single index before a VectorMode/mode arg
# After all changes, ALL callbacks accept (in, out, extra...) so this is just a compile check
grep -rn "_llk_math_eltwise_unary_sfpu_params_" \
    tt_metal/hw/ckernels/ ttnn/ models/demos/deepseek_v3_b1/ \
    tt_metal/tt-llk/tests/ tt_metal/hw/inc/api/compute/ \
    tt_metal/programming_examples/ \
    --include="*.h" --include="*.cpp" | grep -v "macros.h" | wc -l
# Record the count — should match pre-change count (no callers added/removed)
```

---

## Task 10: Final verification and clean-up

- [ ] **Step 1: Verify callback signatures are consistent across WH, BH, QSR**

All `calculate_*` and `_calculate_*_` functions should now have `(uint dst_index_in, uint dst_index_out)` as their first two parameters (before any template-deduced `Args...`):

```bash
grep -rn "^inline void calculate_\|^void calculate_\|sfpi_inline.*calculate_" \
    tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/ckernel_sfpu_sigmoid.h \
    tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_sigmoid.h
# Expected: both show (uint dst_index_in, uint dst_index_out) as first params
```

- [ ] **Step 2: Verify Layer 2 wrapper files are unchanged**

```bash
git diff HEAD -- tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/llk_math_eltwise_unary_sfpu_sigmoid.h
# Expected: only the _llk_math_eltwise_unary_sfpu_params_ call line changed (from Phase 1)
# The wrapper function signature `llk_math_eltwise_unary_sfpu_sigmoid(uint dst_index, ...)` is UNCHANGED
```

- [ ] **Step 3: Verify Layer 3 Compute API untouched (except erf_erfc.h)**

```bash
git diff origin/main -- tt_metal/hw/inc/api/compute/ | grep "^diff --git"
# Expected: only erf_erfc.h appears
```

- [ ] **Step 4: Confirm commit history is clean**

```bash
git log --oneline nstamatovic/issue_30298 --not origin/main
# Expected: amended commits for Tasks 1-3 + new commits for Tasks 4-9
```

---

## Self-Review

### Spec Coverage Check

| Requirement | Covered by |
|-------------|-----------|
| Unary op can read from tile N and write to tile M (N≠M) | Tasks 1-8: params pass indices, callbacks use `dst_reg[idx * 32]` |
| Follows binary SFPU pattern exactly | Architecture decision — binary is the reference |
| Backward compat — existing callers (same index) unchanged | All existing callers pass `dst_index, dst_index`; behavior identical |
| WH, BH, QSR all supported | Tasks 1/4/5/7, 2/5/8, 3/6 |
| SFPLOADMACRO callbacks (approx exp etc.) handled | Task 4 NOTE: uses `set_dst_write_addr` inside callback body; in==out for approx mode |
| Tests still pass | Tests use `tile_idx, tile_idx` (same tile) — no behavior change |
| Docs/examples updated | Phase 1 already done |

### Placeholder Scan

No TBD or TODO left except:
- The SFPLOADMACRO limitation (approx callbacks require in==out) is a known hardware limitation documented in Task 4's NOTE, not a placeholder.
- The Quasar `SFP_DST_TILE_ROWS` verification step is explicit in Task 6.

### Type Consistency

- All functions use `uint dst_index_in, uint dst_index_out` (not `std::uint32_t` — matches the binary callback convention `const uint dst_index_in0`)
- `SFP_DST_TILE_ROWS = 32` defined locally in each callback body, matching binary's `dst_tile_size_sfpi = 32`
- Params function still uses `std::uint32_t` for the parameter declaration (unchanged from Phase 1 commits)
- Callbacks receive `uint` (passed via `Args...` forwarding which strips the `std::uint32_t` to `uint` — both are `unsigned int`, this is fine)
