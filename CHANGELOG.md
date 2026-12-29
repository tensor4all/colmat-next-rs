# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the crates follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases are tagged
`<crate>-v<version>`.

## [Unreleased]

### Added

- Probes of the per-call fixed cost (#100; class F of tensor4all-meta
  `docs/design/colmat-benchmark-probes.md`, proposed in this trial). Feature `probe-counters`
  (off by default; without it nothing is compiled and the hooks are empty inline functions):
  `colmat_primitives::probe::record` returns what the calling thread did during a closure, per
  primitive the plan builds, scratch queries and runs (prechecked ones apart) of
  `GenericBackend` and `NativeBackend`, wherever they are called from, the entries' stack checks,
  the runs' plan checks, the driver plan builds (`LltPlan`, `LuPlan`) and the team dispatches
  (`colmat_base::probe`). F1, `crates/colmat-core/tests/probe_counts.rs`, in CI: for LLT and LU
  (`f64`, `c64`; n = 64, 256, 1024; one thread and a team of 4) the driver plan asks at most 16
  plans and queries whatever n (5 for LLT, 6 for LU on one thread), the entry checks its stack
  once, the products and solves below it run prechecked, the plans and queries stay within 3 per
  run, and the driver's own calls within 5 per panel; it fails on the revision before #96 (1475
  plans in LLT's query at n = 1024, 3773 stack checks). F2, `probes/f2` (local, not in CI): the
  time of one call of each primitive at orders 1 to 32, split into plan, scratch query, stack
  check, run and glue, next to colmat-rs's matching entries, and the drivers' fixed cost
  predicted as `Σ calls × per-call cost`.
- `colmat-primitives`, `colmat-kernels`, `colmat-lapack`, `colmat-core` (#101; probes S2 and D,
  `kernel-selection.md` §5.6 and §11.11, proposed in this trial): the opt-in `tuning` feature
  (off by default; zero cost and no behaviour change when off). All tuning environment variables
  are parsed once through a single entry point (`colmat_primitives::tuning::TuningConfig::from_env`,
  cached in a process-wide `OnceLock` on first use; `with_config` provides a thread-local scoped
  override for single-binary sweeps and tests). Honours `COLMAT_FORCE_KERNEL=<primitive>:<kernel>[,...]`
  (`gemm`: `generic`, `nano_gemm`, `t4a_gemm`, `x86_avx2`, `x86_avx512`; `gemmt`: `recursive`,
  `x86_avx2`, `x86_avx512`; `trsm`: `staged`, `in_place`; `potrf_leaf`: `simd`, `scalar`;
  `swap_rows`: `default`; `lu_leaf`: `simd`, `scalar`) and the driver constants
  `COLMAT_LLT_LEAF`, `COLMAT_LLT_BLOCK`, `COLMAT_LU_LEAF`, `COLMAT_LU_LOOKAHEAD_PANEL` and
  `COLMAT_LU_LOOKAHEAD_MIN_WIDTH`. Invalid syntax, unknown names, duplicates, out-of-range
  integers and kernels unsupported on the running host are reported as `TuningError` (and panic on
  automatic initialization), never silently ignored. `colmat-lapack` gains `trace-plans`
  (`Primitive::Llt` recording `LltPlan`, `Primitive::Lu` recording `LuPlan` with `leaf_width`,
  `lookahead_panel` and `lookahead_min_width`), and `LeafPlan`/`LuLeafPlan` record their active
  kernel under `tuning` so every overridden value that ran is visible in `trace-plans`.
- `colmat-lapack` (#83, step 3 (c), proposed in this trial): `llt_in_place_with_plan` and
  `lu_in_place_with_plan` factor on an `LltPlan` / `LuPlan` the caller built once, for many
  matrices of one shape, column stride and parallelism; the plan and its scratch bound are not
  rebuilt at every call. They panic before `a` is written when `a`, its column stride or `par`
  is not the plan's, and give the bits of `llt_in_place` / `lu_in_place`, which now build their
  plan and run the same code. `LuPlan` records whether the recursion may look ahead. Measured on
  an Apple M1 Pro on `Par::Seq`, the plan built outside the timed region: 5–8 % less time for LU
  `f64` at orders 16 and 32, 1–2 % at 64, 2 % for LLT `f64` at 64, nothing measurable from 128
  up. This is not enough to reach #83's ±5 % against colmat-rs at those orders.
- `colmat-lapack` (#88; #54 stage 3): the LU factorization with partial pivoting
  (`lu::lu_in_place`, `lu_in_place_scratch`) and its solve (`lu_solve_in_place`,
  `lu_solve_in_place_scratch`), ported from colmat-rs's recursion (`45a5be2`,
  `linalg/lu/partial_pivoting/factor.rs` and `solve.rs`) on the backend's `lu_leaf`, `swap_rows`,
  `trsm` and `matmul`. As the maintainer decided on #88: column-major only (a row-major `a`
  panics before it is written); `LuInfo { transposition_count }` only, rank truncation left for
  later; the widths of the trailing update, the swap stage and the look-ahead are colmat-rs's
  formulas on `colmat-base`'s `Rates::gemm_mac` and `Rates::lu_swap`. The scratch follows #87:
  the concurrent chunks and the look-ahead panel take regions of the caller-backed stack, and the
  query and the run size them from the same `ParShape`; nothing allocates. What changed in this
  trial is listed in the module documentation (`colmat_lapack::lu`): the primitives in place of
  colmat-rs's inline code, `usize` transpositions (#78), and widths decided from `Par`'s shape. `colmat-base` gains `ParShape::narrowed`, the shape of the part of a `Par` that
  `with_width` hands a region. `parity/lu` checks the bits of the factor, the permutation and the
  transposition count against colmat-rs (`f64`, `f32`; orders 256, 512, 1024; `Par::Seq` and a
  team of 4), in CI's `parity` job. The tests (`crates/colmat-lapack/tests/lu.rs` on
  `GenericBackend`, `crates/colmat-core/tests/lu.rs` on `NativeBackend`) check `P·A - L·U` and
  the solve's residual against their bounds, `|L| ≤ 1` (`√2` complex), the permutation and its
  parity, singular and NaN columns, teams of 2 to 8 with the same bits twice, and the look-ahead
  on and off.
- `colmat-primitives`, `colmat-kernels` (#78; #54 stage 3, #60 step 4): the leaf of the LU
  factorization with partial pivoting (`lu_leaf`) as a backend primitive, the second of the two
  LU primitives approved on #78. `Backend<T>` gains `lu_leaf_plan(LuLeafCall, ParShape)`,
  `lu_leaf_scratch`, `lu_leaf_estimate`, `lu_leaf_run` and `lu_leaf_run_alloc`; `LuLeafCall`
  holds the shape, the panel `start..end` and the strides. A run factors the columns
  `start..end` of `a` in place and writes `trans[..end - start]` as `usize` offsets. The pivot is
  the first row of the largest `abs1`; a NaN is never chosen, and a zero or NaN column gives
  offset 0. The pivot row is swapped across every column of `a`. An exactly zero pivot leaves its
  column unscaled, and a subnormal pivot divides elementwise after an exact rescaling. The update
  is one fused multiply-add of the scalar's SIMD provider on every kernel. The run returns the
  number of nonzero offsets, on the calling thread. `colmat_primitives::lu` ports colmat-rs's
  scalar leaf (`45a5be2`) with the update spelled as that multiply-add, as the maintainer asked on
  #78 (colmat-rs used a rank-one `matmul`). `GenericBackend` runs it for every scalar, without
  staging. `NativeBackend` runs colmat-rs's SIMD leaf (`leaf_step_simd`) for `f32` and `f64` on
  a column-major panel and the scalar leaf otherwise. A row-major panel is staged into a
  column-major buffer of the plan's scratch, taken uninitialised (#79), where colmat-rs used a
  zero-filled heap `Vec`. The conformance suite checks it (`lu_leaf_*`):
  - `P·A = L·U` within `c·ε·|L|·|U|`;
  - the other columns swapped exactly;
  - the same `trans` and bits on 16 layouts and three entries;
  - the pivot rules (ties in every lane position, NaN, zero column, subnormal pivot);
  - reproducibility, the plan and validation.

  `colmat-kernels` checks that its leaf has the generic leaf's bits, and `colmat-core`'s
  `no_alloc` checks the native leaf. `colmat-core` re-exports `LuLeafCall` and `lu`;
  `trace::Primitive` gains `LuLeaf`.

- `colmat-primitives`, `colmat-kernels` (#78; #54 stage 3, #60 step 4): the row transpositions
  of the LU factorization (`swap_rows`) as a backend primitive, the first of the two LU
  primitives approved on #78. `Backend<T>` gains `swap_rows_plan(SwapRowsCall, ParShape)`,
  `swap_rows_scratch`, `swap_rows_estimate`, `swap_rows_run` and `swap_rows_run_alloc`. A run
  swaps row `j` of `mat` with row `j + trans[j]`, for `j` in order, on every column, with
  `trans` as `usize` offsets (the LU driver will convert colmat-rs's index type). It takes no
  scratch. On a team the columns are split over the participants of `par`; the driver chooses
  that width, as colmat-rs's `swap_stage_width` did, and the plan's estimate reports the serial
  time at the `lu_swap` rate. An offset past the last row panics before the first swap.
  `colmat_primitives::swap` ports colmat-rs's `apply_transpositions` and `swap_elems` (`45a5be2`),
  with the walk chosen by the plan from the strides: whole rows for a row-major `mat`
  (tensor4all/faer#314), a column at a time otherwise. Both backends run that kernel, and
  `swap::swap_rows` is the entry without a plan of its own. The conformance suite checks it bit
  for bit against the swaps applied one at a time (`swap_rows_*`: 16 layouts, three entries,
  teams of 2 to 8, the plan, validation), and `colmat-core`'s `no_alloc` checks the native
  backend on `Par::Seq` and on teams. `colmat-core` re-exports `SwapRowsCall` and `swap`;
  `trace::Primitive` gains `SwapRows`.

- `colmat-lapack` (#75; #54 stage 2, #60 step 5): a new crate of LAPACK-level routines generic
  over the backend (`kernel-selection.md` §11.3), with the Cholesky factorization:
  `cholesky::llt_in_place` factors the lower triangle of a column-major `a` in place on any
  `B: Backend<T>` (`L·Lᴴ = A + E` with the leaf's dynamic regularization;
  `LltInfo { dynamic_regularization_count }` and `LltError::NonPositivePivot { index }` as in
  colmat-rs; a row-major `a` panics, as the maintainer decided on #75), and
  `cholesky::llt_solve_in_place` solves `A·X = B` with the factor; each has a scratch query
  (§11.10). The factorization is colmat-rs's right-looking recursion
  (`cholesky_recursion_right_looking`) on the backend's `potrf_leaf`, `trsm` and `gemmt`, with
  colmat-rs's blocking as a driver constant (`LltBlocking`: leaves of 32 and blocks of 64 for
  `f64`/`c64`, colmat-rs#192; 64 and 128 otherwise). `parity/llt` checks that the `f64` and
  `f32` factors have the bits of colmat-rs `55bf149f` at the orders 256, 512 and 1024, on one
  thread and a team of 4; CI runs it on x86-64 (`parity`). With the leaf's fix (#74,
  tensor4all/colmat-rs#332), a regularized factorization above the leaf width is finite. Checked
  on `GenericBackend` (`colmat-lapack`'s tests) and `NativeBackend` (`colmat-core`'s
  `tests/cholesky.rs`, and `no_alloc`). CI's feature checks, the Miri job and the mutants job
  take the crate.
- `colmat-primitives`, `colmat-kernels` (#60 step 5; #54 stage 2): the leaf of the Cholesky
  factorization (`potrf_leaf`) as a backend primitive, which the Cholesky driver will call on
  its diagonal blocks. `Backend<T>` gains `potrf_leaf_plan(PotrfLeafCall, ParShape)`,
  `potrf_leaf_scratch`, `potrf_leaf_estimate`, `potrf_leaf_run` and `potrf_leaf_run_alloc`;
  `PotrfLeafCall` holds the strides of `a`, so that a plan may choose by them. A run factors
  the lower triangle of `a` in place, `L·Lᴴ = A + E`, with colmat-rs's dynamic regularization
  (`potrf::Regularization { epsilon, delta }`): it returns the number of replaced pivots
  (`LeafInfo`) or the first pivot that is not positive (`NonPositivePivot`), and reads and
  writes the lower triangle only. `colmat_primitives::potrf` ports colmat-rs's SIMD leaf
  (`simd_cholesky_row_batch`) and its scalar fallback for LLT only (as decided on #60), with
  the regularized diagonal set to `sqrt(delta)` (tensor4all/colmat-rs#332: colmat-rs leaves
  `d / sqrt(delta)` there). `GenericBackend` runs it without staging; `NativeBackend`'s plans
  copy a leaf of order at most 64 that is not column-major into a buffer of the plan's
  scratch (colmat-rs#192), where colmat-rs used a per-thread buffer. The conformance suite
  checks it (`potrf_leaf_*`, with a per-case margin `PotrfLeafBound` like `TrsmBound`), and
  `backend_conformance_tests!` takes `potrf_leaf_bound: <expr>;`. `colmat-core` re-exports
  `PotrfLeafCall` and `potrf`.
- `colmat-primitives` (#60): the margin `c` of the conformance suite's residual bound for the
  triangular solve is a value per case, `conformance::TrsmBound`, instead of a constant. The
  default stays `2·(n + 2)` for every case. A backend documented to need a larger bound on
  some cases adds each exception with its reason (`TrsmBound::with_exception`, chosen by a
  `TrsmCase`) and passes the bound to `trsm_matches_the_reference_with` and
  `trsm_is_within_the_bound_across_widths_with`, or to `backend_conformance_tests!` as
  `trsm_bound: <expr>;`. An exception can only raise `c`, and the checks print how many cases
  each exception covered, so the bound is never loosened silently. The existing checks and the
  macro's existing form are unchanged. `trsm_residual` (hidden) takes the margin.
- `colmat-primitives`, `colmat-kernels`, `colmat-core` (#66; #54 stage 1, #60 step 4): the
  triangular solve (`trsm`), with which Cholesky solves its panels: `B ← op(A)⁻¹·B` in place,
  from the left, with `A` lower or upper triangular and its diagonal read or taken as ones.
  `Backend<T>` gains `trsm_plan(TrsmCall, ParShape)`, `trsm_scratch`, `trsm_estimate`,
  `trsm_run` and `trsm_run_alloc` on a lower triangle; `TrsmCall` holds the strides of `B`, so
  that a plan may choose by them. The driver
  (`colmat_primitives::trsm::{trsm, trsm_with_conj, trsm_with_scratch, trsm_scratch}`, with a
  `Triangular` of `Lower`, `UnitLower`, `Upper` or `UnitUpper`, and the same entries in
  `colmat_core::linalg::trsm` on the default backend) reaches an upper triangle by reversing
  the rows and columns of `A` and the rows of `B`. `trsm::{SolvePlan, run_solve}` port
  colmat-rs's recursion (`solve_*lower_triangular_in_place_imp` and its base cases) over any
  backend's product, with its flat split and halving of many right-hand sides, and the parts
  that run side by side each taking their own part of the stack. `GenericBackend` runs it as
  it is; `NativeBackend`'s plans also stage a right-hand side whose column stride crowds one
  L1 set into a buffer of the plan's scratch (§12 row 16), where colmat-rs used a per-thread
  buffer. The conformance suite checks it (`trsm_*`) by its componentwise residual, with NaN
  wherever the solve must not read.
- `colmat-primitives`, `colmat-kernels`, `colmat-core` (#66; #54 stage 1, #60 step 4): the
  triangular-output product (`gemmt`), the `herk`/`syrk` update of Cholesky's trailing matrix:
  `dst ← [dst +] α·op(lhs)·op(rhs)` on a triangle of a square `dst` only, with the diagonal or
  without it. `Backend<T>` gains `gemmt_plan(GemmtCall, ParShape)`, `gemmt_scratch`,
  `gemmt_estimate`, `gemmt_run` and `gemmt_run_alloc` on the lower triangle; the driver
  (`colmat_primitives::gemmt::{gemmt, gemmt_with_conj, gemmt_with_scratch, gemmt_scratch}`, and
  the same entries in `colmat_core::linalg::gemmt` on the default backend) reaches the upper
  triangle by transposing, and handles empty and depth-zero calls. `gemmt::{RecursivePlan,
  run_recursive}` port colmat-rs's recursion (`mat_x_mat_into_lower_impl_unchecked`) over any
  backend's product, with the products that run side by side each taking its own part of the
  stack, so the plan's scratch covers the whole recursion; `GenericBackend` runs it, and so
  does `NativeBackend` except on x86-64 with AVX2 and FMA or AVX-512F, where it calls
  `t4a-private-gemm-x86` into the triangle (`DstKind::Lower`) and, on a team, cuts the triangle
  into column ranges of equal area as colmat-rs does (§12 row 30). The conformance suite checks
  it like the product (`gemmt_*`), including that nothing outside the triangle, which starts as NaN, is read or written, and
  its macro is renamed `backend_conformance_tests!`.

### Changed

- `colmat-primitives`, `colmat-kernels`, `colmat-lapack` (#83, step 3 option (b), proposed in
  this trial; option 1 as the maintainer decided on #83): the stack is checked once per
  factorization, at the driver's public entry. `Backend` gains `gemm_run_prechecked`,
  `gemmt_run_prechecked` and `trsm_run_prechecked`, for a caller that has checked the plan's
  scratch; they may write the output before a short stack panics. Their defaults call the
  checked methods, so `GenericBackend` and other backends are unchanged: an additive,
  minor-version API change. The `# Panics` contracts of `gemm_run`, `gemmt_run` and `trsm_run`
  are unchanged. `NativeBackend` overrides the `gemmt` and `trsm` ones without the stack check;
  its `gemm_run` repeats no query, so its `gemm_run_prechecked` runs the same body and only adds
  a `debug_assert!` that the stack holds the plan's bound (#98 review). `matmul_prechecked` and
  `trsm_prechecked` are new entries without the check, and `run_solve_prechecked` and
  `run_recursive_prechecked` are the recursions without it. `llt_in_place`, `lu_in_place_with` and the recursions of `gemmt` and
  `trsm` call these after their own entry has checked a bound. Every skipped check is a
  `debug_assert!`. Without `debug_assertions`, a short stack passed straight to a prechecked
  entry panics inside the call, possibly after part of the output is written. The bits are
  unchanged (`gemm_run_prechecked_matches_run`, `gemmt_run_prechecked_matches_run` and
  `trsm_run_prechecked_matches_run` in the conformance suite, each also on a stack 1 KiB larger
  than the plan's scratch; `parity/llt`, `parity/lu`), and `gemm_run_checks_its_inputs` checks
  that `gemm_run_prechecked` still panics on an empty stack. Measured on an Apple M1 Pro on `Par::Seq`: 6–10 % less time for LU `f64` at orders 16 to 64,
  and 4–6 % for LLT `f64` at 48 to 128. This is not enough to reach #83's ±5 % against
  colmat-rs at those orders.
- `colmat-primitives` (#83, step 3 option (a)): `matmul_with_scratch` builds the GEMM plan once.
  It sizes the stack check from that plan and runs the same plan; before, the check and the run
  each built their own. The result and the scratch it asks for are unchanged. Measured on an
  Apple M1 Pro on one thread with colmat-benchmark's `driver-bench`: the LLT and LU drivers
  (which call it for every nested product) take 2–4 % less time for `f64` at orders 48 to 256.
  This is not enough to reach #83's ±5 % against colmat-rs at those orders.
- `colmat-primitives` (#90; #79 item 6; the follow-up of #89): the Cholesky leaf initialises
  nothing it does not read. The staged path no longer sets the strictly upper part of each
  batch's diagonal block to zero: since #89 the kernel neither reads nor writes it. The pivots'
  square roots are taken from the scratch uninitialised; a small holder (`Roots`) writes them in
  column order, drops only the ones written (for a real type with a destructor) and reads a
  root only after it is written. Its read is unchecked, as a check there cost up to 10 % of a
  leaf of order 16 on an Apple M1 Pro; the order is stated at each read. The arithmetic is
  unchanged, so the factor keeps its bits (`parity/llt`, the conformance suite). No measurable
  speed-up is claimed: the LLT driver's time on `f64` and `c64` at orders 8 to 128 stays within
  the timer's resolution (42 ns) to three of its ticks of `main`, and removing the unused fill
  alone shows the same differences, which are of the code layout.
- `colmat-base`, `colmat-primitives` (#86, fixes 3–4): the conformance helpers do less work
  per check, for Miri. `trsm_residual` sums only the terms of row `i` inside the triangle (the
  others were zeros it skipped, so the sums keep their order and their bits), and the solve's
  check reads each column of the solution from its buffer once, not once per term.
  `Strided::assert_padding_untouched` walks the view's slots in increasing runs and checks the
  gaps between them as slices, instead of marking every slot of the buffer in a mask; strides
  whose lines interleave fall back to sorting the offsets. Its message is unchanged. A new test
  writes each slot of the buffer in turn, on the 16 layouts and on padded, interleaved and
  negative strides, and checks that the slots outside the view, and only those, are flagged.
- `colmat-base` (#86, fixes 1–2): the bound checks of the per-element accessors (`at`/`at_mut`
  of matrices, columns and rows, `ptr_inbounds_at`, `MatRef::row`/`col`, `checked_idx`,
  `unchecked_idx` and their `_inc` forms, and the comparisons of `Idx`/`IdxInc` with `Dim`)
  test their condition first and run the same `equator` assertion only when it fails, through
  the crate-local `hot_assert!`/`hot_debug_assert!`. equator 0.6.0 builds the parts of its
  message before it tests the condition, which Miri runs on every passing check. The panic
  message is unchanged. `Mat::clone` reads each source column as a slice, and `==` compares
  columns as slices when both sides have row stride 1; the strided case keeps the per-element
  loop. Both call `Clone`/`PartialEq` on the same elements in the same order as before. New tests
  check the messages against those `main` printed, `==` on contiguous, padded and strided views
  (NaN, signed zeros, the calls made), and `clone` of padded columns, its order and its unwinding.
- `colmat-base`, `colmat-primitives`, `colmat-kernels`, `colmat-lapack`, `colmat-core` (#79,
  stage 1; breaking): scratch queries return `ScratchReq` instead of `StackReq`, as specified
  in `tensor4all-meta` `docs/design/numa-workspace-v1.md` §6.1 and agreed on #79. This applies
  to every family of `Backend<T>` and to the drivers' queries (`matmul_scratch`,
  `gemmt_scratch`, `trsm_scratch`, `llt_in_place_scratch`, `llt_solve_in_place_scratch` and
  the `colmat-core` entries).
  - **`ScratchReq` and its helpers.** `ScratchReq` (in `colmat_base::workspace`) holds three
    classes: `shared` (once per invocation), `per_domain` (once per L3 domain; empty until
    GEMM's team-driven entry) and `per_member` (once per participant). Its helpers are
    `EMPTY`, `new`, `shared`, `per_member`, and `or` and `and`, which compose each class on
    its own.
  - **The caller-backed route (§6.3).** `caller_backed(width)` gives the stack that route
    takes. It holds `shared`, then `per_domain` once, then `per_member` once per participant,
    each in its own region on a 64-byte boundary. `region_bytes`, `carve`, `take_region` and
    `CallerBacked::split` cut that stack.
  - **The runs.** The run entries keep their signatures. `stack` now holds the plan's
    `ScratchReq` caller-backed at the plan's estimate width, and a run uses at most that many
    participants. A participant runs its tiles one after the other in its own `per_member`
    slot. The drivers take their scratch caller-backed at the degree of their `Par`.
  - **Changes to `Backend<T>`.**
    - `gemm_scratch` takes `max_domain_width` now, so that GEMM's team-driven entry does not
      change the signature a second time. It has no effect in stage 1.
    - The defaults of the `*_run_alloc` entries allocate the caller-backed stack.
  - **The classes of the existing buffers.**
    - The leaves' buffers are `per_member`: the POTRF leaf's roots and staging buffer, and
      the LU leaf's staging buffer.
    - The POTRF leaf's staging buffer is taken uninitialised (item 6, option (a) on #79). The
      copy writes the lower triangle. The kernel reads the strictly upper part of each
      batch's diagonal block, and only that part is set to zero, before the kernel runs; the
      whole buffer was zero-filled before.
    - The packed product's packing memory is `per_member`, sized for the largest tile.
    - The matrix-vector partial sums are `shared`.
    - The TRSM staging buffer is `shared`.
    - Children that run at once (the TRSM flat split, the joins of GEMMT and TRSM) each get a
      region of their own: `shared` added up, `per_member` the largest.
  - **Memory.** The product's request no longer grows with its tiles. It was one part per
    tile, and is now one slot per participant that runs a tile (`TilePlan::members`, also the
    product's estimate width). A TRSM of many right-hand sides on a team of `w`, on a backend
    that asks a fixed amount per tile, now reserves at most `w + 1` tiles; #72 had capped it
    at `2·w`.
  - **New helpers in `colmat-base`.**
    - `utils::thread::for_each_with_scratch` and `for_each_scratch_bytes` deal items with one
      part of a scratch per participant.
    - `utils::team::for_each_child_with_scratch` and `dealt_bytes` are the same on a team.
  - **Conformance suite.** The new check `runs_on_the_scratch_of_its_estimate_width` covers
    GEMM, GEMMT and TRSM on `Par::Seq` and teams of 2 to 6:
    - a stack caller-backed at the plan's estimate width serves the run;
    - a larger stack gives the same bits;
    - a stack one participant short panics before the output changes.
- `colmat-base`, `colmat-primitives`, `colmat-kernels`, `colmat-lapack` (#79, stage 2, first part;
  breaking; proposed in this trial): on a team with a workspace (a token of a reserved
  `threadteam::Team`), the tiles of a `t4a-gemm` product take their packing memory from the
  workspace, where each participant holds its own. On `Par::Seq` and on a team of a plain pool
  nothing changes, and all routes give the same bits. Needs `threadteam` 0.7.5 and
  `t4a-private-gemm-x86` 0.1.34.
  - **`ParShape::Team` has a third field,** `Option<TeamWorkspace>`: what the workspace of the
    token offers one participant. `Par::shape` sets it. `ParShape::team(n)` means no workspace,
    which asks for the larger stack. A plan made for a token without a workspace panics on a
    token with one, and the other way round. New: `TeamWorkspace`, `ParShape::with_workspace`,
    `workspace` and `has_workspace`.
  - **`ScratchReq` has a fourth class,** `workspace` (`WorkspaceScratch`: `per_member`, and
    `per_domain`, empty for now), set with `with_workspace`. It is no part of the caller-backed
    stack. New in `colmat_base::workspace`: `reserve_workspace`, which an entry calls before any
    output is written, and `with_member_slot`.
  - **Temporary: over the cap.** A product whose slots do not fit the cap of the workspace takes
    the caller's stack, and its memory loses the placement. This is decided from sizes, for each
    product. The feature `probe-counters` counts the products on each route
    (`Counts::workspace_splits`, `over_cap_splits`).
  - **Temporary: x86-64.** `t4a-private-gemm-x86` finds its own memory on a team with a workspace:
    thread-local buffers that grow, and so allocate, with the first product and a larger one later.
  - **Memory that stays.** The slots stay with the team after a call. An LU whose scratch bound
    is over the cap leaves the workspace filled up to it. `Team::clear_workspace` gives the memory
    back, and `Team::set_workspace_limit` sets the cap.
  - **Allocations.** The first call on a new team with a workspace allocates the workspace's
    tables; a call whose slots are ready allocates nothing.

- `colmat-base` (#60, step 1): a new crate holds what backends and drivers share: the views and
  `zip!`, layout copies, `Par`/`ParShape` and the team operations, the cost model, the workspace
  and the host probe (`host`), moved from `colmat-core` without changes to their code. The host
  probe moved too because the cost model reads it (`HostClass::detect`). `colmat-core` keeps the
  matrix product and its kernel hook and re-exports `colmat-base`, so `colmat_core::...` paths
  are unchanged. `colmat-base`'s `test-support` feature (not an API) gives the tests of
  `colmat-core` the strided test matrices and the team gate and counters they used. CI checks
  `colmat-base`'s feature combinations, runs Miri over it, runs Kani on it, and mutates it with the
  tests of the whole workspace.
- `colmat-primitives`, `colmat-kernels` (#60, step 2; absorbs #59): the kernels are a backend
  passed to the driver, not a provider named by the scalar. `ComplexField::Kernels`,
  `GenericKernels`, `NativeKernels`, the `Gemm<T>` hook and `KernelField` are removed.
  `colmat-primitives` holds the `Backend<T>` trait, with the matrix product as a plan, scratch,
  estimate and run family (`gemm_plan(GemmCall, ParShape)`, `gemm_scratch`, `gemm_estimate`,
  `gemm_run`, `gemm_run_alloc`, each taking `&self`), `GenericBackend`, the team split a backend
  may plan with (`split::TilePlan`), and the driver (`matmul::{matmul, matmul_with_conj,
  matmul_with_scratch, matmul_scratch}`, each taking the backend first). `colmat-kernels` holds
  `NativeBackend` for `f32`, `f64`, `c32` and `c64`, whose `GemmPlan` records the path
  (`GemmPath`), the width and the tile grid. A plan's width is the one the product took at run
  time before, now computed from the `ParShape`, so every product runs on the same kernel, width
  and tiles, bit for bit (a test-only copy of the previous path checks this: a few shapes at
  widths 1, 2 and 4 on every pull request, every shape at widths 1 to 8 nightly as
  `heavy_planned_product_is_mains_*`). The scratch of a
  team product covers the plan's width only, so `matmul_scratch` can only shrink. `gemm_run`
  panics, before writing, when `par` is not of the plan's `ParShape` or the views are not of its
  call. The plan names the backend, not the kernel of each tile, which `t4a-gemm` and
  `t4a-private-gemm-x86` still choose themselves.
- `colmat-core` (#60, step 2): keeps the entries `linalg::matmul::{matmul, matmul_with_conj,
  matmul_with_scratch, matmul_scratch}`, now on the scalar's default backend
  (`DefaultBackend`, implemented for `f32`, `f64`, `c32` and `c64` on `NativeBackend`; proposed
  in this trial, an open question of #60). Their signatures keep their arguments; the bound is
  `T: DefaultBackend` instead of `T: KernelField`. It re-exports `colmat-base`, the backend
  items of `colmat-primitives` and `colmat-kernels`'s backend. The matrix-product tests moved
  to `colmat-kernels`.
- `colmat-primitives` (#60, step 3): the conformance suite of `Backend<T>` (feature
  `conformance`, proposed in this trial), which a backend runs in its own tests through
  `gemm_conformance_tests!` (since renamed `backend_conformance_tests!`). It checks the result
  against a reference summed in `f64` within the error bound, on 16 layouts of each operand, both accumulations and every conjugation, through
  `gemm_run` with exactly the plan's scratch, `gemm_run_alloc` and the driver; run-to-run
  reproducibility at `Par::Seq` and teams of 2 to 8; the bound across widths; that a plan is a
  function of its call and `ParShape`; and that `gemm_run` panics before writing on another
  call, another `ParShape` or an empty stack. Running on the given members only and allocating
  nothing beyond the scratch are not checked. A scalar takes part through
  `conformance::Scalar`, implemented for `f32`, `f64`, `c32` and `c64`. `GemmPlan` must now be
  `Eq`. The suite runs on `GenericBackend` (`colmat-primitives`'s `tests/conformance.rs`) and on
  `NativeBackend` (`colmat-kernels`); the matrix-product tests of `colmat-kernels` that it
  replaces are removed, and those particular to the native backend or the driver stay.

- `colmat-core` (#55): `host::info()` returns a `HostInfo`, decided once per process: the x86-64
  features (`avx2_fma`, `avx512f`), the aarch64 ones (`neon`, `fcma`, and SME for `f64` and
  `f32` through `t4a-gemm`'s `HasAppleSme`), the cache sizes `t4a-gemm` blocks for, and the
  cost model's `HostClass`, derived from those fields. The kernel entry (`x86_instr`, the SME
  probe in the scratch query) and `HostClass::detect` read it instead of running their own
  detection, so they cannot disagree. No product changes its kernel or its width.
- `colmat-core` (#53): the rounding contract of a product on a team is run-to-run
  reproducibility (the same binary, host class, call and team width give the same bits), not
  bitwise equality with `Par::Seq`. On an Apple M4 or later `t4a-gemm` may take NEON for a tile
  where the whole product takes SME, which is kept because it is faster
  (`docs/design/kernel-selection.md` §5.3, §5.5, in #52). The rustdoc of `matmul_with_scratch`
  and the design record say so. `team_result_is_bitwise_seq` is replaced by
  `team_result_is_reproducible_per_width_*` (two calls at each width 1-8, through both entries)
  and `team_result_is_within_the_bound_of_seq_*` (every width against the reference bound,
  printing how many elements differ from `Par::Seq`), for `f64`, `f32` and `c64`, with #50's
  shapes and shapes that cross the SME gate.
- Tests (#37): the matrix-product tests also run the four native types through
  `generic::gemm_generic`, the product of a scalar that names `GenericKernels`, against the
  reference, and check that its team result is bitwise `Par::Seq`. These are new tests; the
  library code did not change. Before them, only the weekly Miri jobs ran that path, on one
  thread, where the native types fall back to it. Depth 0 is left out: the driver handles it and
  never passes it to a hook.
- CI (#37): a weekly, report-only line-coverage job (`coverage.yml`; see `CONTRIBUTING.md`).
- CI (#37): the coverage job fixes the property tests' seed (`PROPTEST_RNG_SEED=20261120`), so
  that its number does not move between runs of one commit (`docs/coverage.md`).
- CI (#37): the coverage job fails below a floor of 58.9 % of lines (`--fail-under-lines`), set
  below the `ubuntu-latest` baseline of 8484 or 8488 lines; it still does not gate merges, and it
  uploads `lcov.info` also when it fails (`docs/coverage.md`).
- CI (#37): the coverage job uploads its per-line report (`lcov.info`) as the artifact
  `lcov-<run id>-<attempt>`, kept 14 days, to find the lines that still move between runs of one
  commit on `ubuntu-latest` (`docs/coverage.md`).
- Dependencies (#34): `t4a-private-gemm-x86` comes from its crates.io release 0.1.30, the one
  with `gemm_with_stack`, instead of a git revision (the same commit, `d518bab`). `t4a-gemm` and
  `t4a-gemm-common` stay pinned by git revision until their release.
- `colmat-core` (#34): `matmul_with_scratch` takes the packing memory of the packed native
  products (`f32`, `f64`, `c32`, `c64`) from its stack as well, through the `gemm_with_stack`
  entries of `t4a-gemm` and `t4a-private-gemm-x86`, so it allocates nothing from the first call
  on; `matmul_scratch` now asks for that memory. On x86-64 it is about twice the L3 size per
  participant for every such product above `16^3` multiply-adds, as the rustdoc says. `matmul`
  and `matmul_with_conj` keep the kernels' thread-locals through a new provided method,
  `Gemm::gemm_alloc`. Both kernels are pinned by git revision until their releases (TODOs in
  the workspace `Cargo.toml`). Work log: `docs/worklogs/2026-11-25-native-with-stack.md`.
- Licence (#29): MIT is the chosen licence, not a placeholder; `README.md`, `NOTICE`, the
  workspace `Cargo.toml` and the design record say so.
- CI (#31): the two Miri jobs of `heavy-tests.yml` run weekly (Sunday 18:00 UTC) instead of
  nightly; `heavy` and `kani` stay nightly, and `workflow_dispatch` still runs every job. The
  failure report runs after both schedules. `CONTRIBUTING.md` states what this costs.
- `colmat-core` (#28): a product on a team cuts its output into the grid of
  `utils::partition::tile_grid`, as colmat-rs's `gemm_tiled` did, instead of columns or rows only;
  a tall product no longer packs the whole `lhs` on every participant (`f64` `4096 x 64 x 64` on
  width 2: 1.26x colmat-rs before, 0.99x after). Above the size of `depth_split`, the
  column-major matrix-vector product on a team splits its depth instead of its rows, with the
  partial sums in the caller's scratch (`matmul_scratch` now asks for them). Its result then
  rounds differently from `Par::Seq`, the same on every call of the same width (design record §5,
  "Rounding on a team").

### Fixed

- `colmat-primitives` (#89, option (i)): the Cholesky leaf's SIMD kernel no longer reads or
  writes above the diagonal of a column-major `a`, as its contract and the Cholesky driver's
  state. The kernel, ported from colmat-rs `45a5be2`, updated and scaled rows `start..n` of
  every column of a row batch, so for the batch's own columns it overwrote the strictly upper
  part of the batch's diagonal block (`4 · lanes` rows) with intermediate values. A column `j`
  of the batch now runs on rows `j..n`. Each entry's chain of fused multiply-adds is unchanged,
  so the factor keeps its bits. The staging buffer still fills that block; dropping the fill is
  a later change (#90, under "Changed").
  - The checks of the leaf (`potrf_leaf_*` in the conformance suite) and of the driver
    (`colmat-lapack`'s tests) put a finite sentinel of about `10^18` above the diagonal and
    compare its bits afterwards, instead of a NaN that had to stay NaN: arithmetic on a NaN
    gives a NaN, which hid the writes. A read that reached the lower triangle would show in the
    residual. With the old kernel, both checks now fail.
- CI and tests (#84): the weekly Miri jobs finish within their 60-minute limit again. On
  2026-12-06 both ran out of time: the tests added since 2026-11-29 (trsm, the Cholesky leaf and
  driver, `swap_rows`) had grown them past it.
  - Under Miri, the tests of the triangular solve and the triangular product run the smallest
    case of each path they cover, instead of the larger one they run natively: a solve the plan
    stages has 16 rows and 24 columns 4 KiB apart (instead of 40 and 30), in the conformance suite,
    in `colmat-kernels`' `the_staged_solve_is_bitwise_the_in_place_one` and in `colmat-core`'s
    `trsm` test; `colmat-core`'s `gemmt` and `matmul` tests use a triangle of order 17 and shapes
    of at most 17 rows (the native product runs the generic kernels under Miri at every size).
  - `the_staged_solve_is_bitwise_the_in_place_one` draws each right-hand side afresh and compares
    the `n` rows the solve writes, instead of cloning and comparing the whole `4 KiB x k` buffer,
    which took most of its time under Miri.
  - `heavy-tests.yml` runs each aliasing model in three jobs (the `f64` half of `colmat-kernels`'
    conformance suite, the rest of `colmat-kernels`, and the other crates with the doctests), which
    together run every test the single job ran.
- `colmat-traits`: `std` now turns on `pulp/x86-v3` (runtime-detected AVX2/FMA dispatch on
  x86-64; a no-op elsewhere), and the separate `x86-v3` feature is removed (breaking). Every crate
  above forwards its `std` to `colmat-traits/std`, so a build of `colmat-base`,
  `colmat-primitives`, `colmat-kernels` or `colmat-lapack` alone no longer runs its SIMD loops
  without AVX2/FMA on x86-64. This replaces `colmat-core`'s `x86-v3` feature (#76, #75), which
  covered `colmat-core` only. CI's `deny` job checks the `pulp` features of all six crates (#77).
- `colmat-primitives` (#72): the plan scratch of `trsm`'s flat split of many right-hand sides
  sized each job's part for a sub-team of every width up to the region's, at every level of a
  nested split. With the fixed per-tile request of `t4a-private-gemm-x86` (about twice the L3
  size), that reached tens of gigabytes on x86-64 (`64 x 2000` on a team of 8), and `main`'s
  `test` job aborted on the allocation from #70 on. Each part is now sized for the two widths
  the even fork of `for_each_with_par` hands out (`width / parts`, rounded down or up), so a
  team of `w` reserves at most `2·(w - 1)` tiles of product scratch (`w` where the widths
  divide evenly). The scratch stays exact: the run cuts the stack with the same function.
- `colmat-core` (#45): a product of depth above 512 on a team whose tiles are at most `64 x 64`
  (`f64` `257 x 3 x 513`, widths 2-8) rounded differently from `Par::Seq`. `t4a-gemm` cut the
  depth into chunks by the shape of each call; it is pinned to `745c4a7`, which contains
  tensor4all/t4a-gemm#25, and `team_result_is_bitwise_seq` checks two such shapes at widths 2-8
  (it fails with the previous pin). The rustdoc of `matmul_with_scratch` and the design record
  state that the equality needs the kernel's blocking not to depend on the tile's shape.
- Tests (#41): the team checks of `tests/no_alloc.rs` wait until the pool members have stopped
  allocating (four quiet 50 ms windows in a row) instead of a fixed 50 ms, so a loaded macOS host
  no longer counts a member's one-time set-up against the call. Under twice as many spinning
  threads as CPUs, failures went from 16 in 200 runs to 1 in 200.
- `colmat-traits` (#26): on NEON, `NativeSimd`'s full pair loads and stores (the registers of
  `Complex<f32>`/`Complex<f64>`) are one `vld2q`/`vst2q` on memory instead of a deinterleave
  through a stack copy. The path is chosen from the register's size (16 bytes, NEON enabled at
  compile time), not the instruction set's identity; Miri and other targets keep the previous
  path. On an Apple M1 Pro the complex axpy now runs at the speed of the hand-written NEON loop
  (it took 1.43-1.48x), and `c64`/`c32` column-major matrix-vector products went from 1.58-1.76x
  colmat-rs `71337cdc` to 1.09-1.16x, rank-one updates from 1.32-1.42x to 0.88x.

- CI (#21): the nightly `kani` job runs on `ubuntu-24.04-arm`. On x86-64 it could not build:
  `pulp`'s build script emits global assembly there, which Kani does not support.
- Tests (#21): under Miri, `lower_area_parts_keeps_every_part_non_empty` skips the 2048 and 4096
  blocks and the 1024 block with `align = 1` (about 28k instead of 2.8M `lower_area_split` calls),
  so the nightly Miri jobs finish within their 60-minute limit.
- `colmat-traits` (#10): complex `sqrt` no longer loses the smaller component when `|im| ≪ |re|`
  (Kahan's method), and complex `recip` no longer flushes to zero for `|z|` near the overflow
  threshold. Both defects were inherited from colmat-rs.
- `colmat-core` (#14): the soundness defects inherited from colmat-rs and recorded in #12.
  `Mat::resize_with` and `Mat::truncate` drop each element once when a closure or a `drop` panics;
  the triangular `zip!` iterations stay in bounds for every shape and layout, and the upper
  triangle of a wide matrix with reversed rows no longer skips the columns `j >= nrows`; casts
  between permutation shapes panic for `One` instead of reinterpreting its zero-sized index;
  `Array`'s range indexing is checked. API changes: `ZipEq::new_unchecked` is an `unsafe fn`, and
  `Array::as_mut` returns a slice borrowed from the array.

### Added

- `colmat-primitives` (#59, #60): the `trace-plans` feature (off by default, forwarded by
  `colmat-kernels` and `colmat-core`) and `trace`: `trace::record(f)` returns the plans the
  backends ran on the calling thread during `f`, each with its primitive and its plan,
  type-erased (`TracedPlan::plan::<P>()`); a backend records with `trace::note`.

- `colmat-core` and `colmat-traits` (#23): the matrix product and its kernel hook (P1).
  - `colmat-traits`: `ComplexField::Kernels` names a scalar's kernel provider (S2):
    `GenericKernels` or `NativeKernels`.
  - `colmat-core`:
    - `kernels::Gemm<T>` is the hook and `KernelField` the bound the drivers ask for;
    - `linalg::matmul` has `matmul_with_scratch`, `matmul_scratch`, `matmul_with_conj` and
      `matmul` (the last two allocate the scratch per call, as their rustdoc says), with the
      driver ported from colmat-rs `71337cdc`;
    - `utils::simd` is ported onto `SimdLayout`/`SimdField`, and `Accum` comes with it.
  - The generic kernels (matrix-vector, rank-one, the vertical and horizontal micro-kernels)
    run for every scalar and split the output, never the depth, on a team (changed by #28).
  - The native kernels of `f32`, `f64`, `c32` and `c64`: `nano-gemm` up to `16^3`
    multiply-adds, then `t4a-gemm`, or `t4a-private-gemm-x86` on x86-64 with AVX2/FMA or
    AVX-512F. `apple-sme` is a default feature with runtime detection; AMX is not enabled.
  - Known gap: the packed native products allocate on a thread's first call (`t4a-gemm` also
    above L2), until tensor4all/t4a-gemm#21 and tensor4all/t4a-private-gemm-x86#14.
    `matmul_with_scratch`'s rustdoc and the no-allocation test say so.
  - Work log: `docs/worklogs/2026-11-23-colmat-core-matmul.md`.

- `colmat-core` (#20): the execution layer, ported from colmat-rs `71337cdc` and restructured. `Par`
  and `ParShape`; the team skeletons (`utils::thread`: `join_raw`, `join_sized`, `split`,
  `with_width`, `for_each`, `for_each_with_par`) and the route onto a threadteam team
  (`utils::team`, feature `threadteam`, default on); the cost model (`utils::cost`, the width rules
  public); the static partitions (`utils::partition`, public, on every target); the caller-owned
  workspace (`workspace`: `temp_mat_*`, the `@alloc` arms of `mat!`/`col!`/`row!`, `stack_mat!`)
  and the in-place permutations. The item loops deal a `utils::thread::Producer` of this crate
  instead of a rayon iterator; `MatRef::par_col_chunks`/`par_row_chunks` and their `_mut` forms
  return one. `layout::copy_across_layouts` is public and takes `Par`. A call that takes scratch
  checks the stack before it writes; an integration test counts allocations across the team.
  Kani harnesses for the split arithmetic. Work log:
  `docs/worklogs/2026-11-21-colmat-core-execution-layer.md`.
- `colmat-traits` (#20): `CostWeight` and `ComplexField::COST` (S3, optional, default `f64`'s), the
  scalar's weight against `f64` for compute- and memory-bound kernel families, which replaces the
  identity test of colmat-rs's `Rate::of`.

- `colmat-core` (#17, trial): Kani proof harnesses (`src/kani_proofs.rs`) for the row ranges of the
  triangular `zip!` iterations (every size), the index casts and permutation invariant, and
  `MatRef::split_at`; a nightly `kani` job in `heavy-tests.yml`. The triangular row ranges are now
  the pure functions `zip::triangular_lower_ncols`/`triangular_lower_rows` (the upper triangle uses
  them with the transposed layout), and the crate's `concat!` macro is defined last in `lib.rs`, so it
  no longer shadows `core::concat!` inside the crate. Work log:
  `docs/worklogs/2026-11-21-kani-trial.md`.

- CI (#16): the nightly Miri run covers the doctests too and runs a second time under Tree Borrows.
  `colmat-core` gains layout-exhaustive tests (`src/exhaustive_tests.rs`): every shape up to a small
  size in 16 strided layouts, for the view reads, mutable splits and submatrices, the layout copies
  and two-operand `zip!`, checking each element and the padding around the view.

- `colmat-core` (#12): matrix views (`Mat`, `MatRef`, `MatMut`, `Col`, `Row`, `Diag`, `Perm`), `zip!`
  iteration and serial layout copies, ported from colmat-rs without rayon and without the `linalg`
  dependency. Every unsafe block carries a `// SAFETY:` comment; property tests check the views
  against a reference offset model. The review found soundness defects inherited from colmat-rs,
  recorded in `docs/worklogs/2026-11-20-colmat-core-views-port.md` and fixed in #14.
- `NOTICE`: the provenance and licence of the code ported from colmat-rs and faer.

- Repository scaffolding: agent and contribution rules, CI, and the design-record layout.
- `colmat-traits` (#6): `ComplexField`/`RealField` with scalar arithmetic only, `Precision`
  (`eps`, `safe_min`, `safe_max`), and SIMD providers split from the scalar trait (`SimdLayout`,
  `SimdField`, `SimdPairs`; `NoSimd`, `NativeSimd`, `ComplexSimd`). Ported from colmat-rs `faer-traits`.
- `colmat-traits` tests (#8): property tests (proptest) for every provider and for the scaled complex functions, an
  explicit AVX2/FMA pass on x86-64, and weekly mutation testing. They found two defects inherited from colmat-rs
  (`sqrt` cancellation, `recip` underflow near overflow), recorded in `docs/worklogs/2026-11-20-colmat-traits-test-strength.md`.
- Workspace setup: MSRV 1.89, pinned toolchain 1.96.0, rustfmt and lint configuration, Miri in the
  nightly heavy tests.
