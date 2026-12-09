# LU parity with colmat-rs

The LU driver of `colmat-lapack` (#88) is a port of colmat-rs's partial-pivoting LU
(`linalg/lu/partial_pivoting/factor.rs` at `45a5be2`). This directory checks that the two give the
same bits:

- `colmat-rs/`: a binary on colmat-rs at `55bf149f`, the commit of the LLT check (`../llt`), whose
  LU code is that of `45a5be2` apart from its tests; in its own workspace with its own
  `Cargo.lock`;
- `crates/colmat-core/examples/lu_parity.rs`: the same cases on this repository's driver, on
  `NativeBackend`;
- `check.sh`: runs both and fails when a line differs.

Each line is a hash (FNV-1a) of the bits of the whole factor followed by the permutation, and the
transposition count, for a fixed matrix whose entries a hash spreads over `[-1, 1]` (so that most
columns swap rows), in `f64` and `f32`, at the orders 256, 512 and 1024, on `Par::Seq` and on a
team of 4. CI runs it on x86-64 (`parity` in `.github/workflows/ci.yml`).

```bash
parity/lu/check.sh
```

Not compared:

- **`c64` and `c32`**: as for the LLT (#74), this repository's complex SIMD provider orders its
  fused multiply-adds differently from colmat-rs's native complex kernels.
- **Rectangular matrices and the solve**: the tests of `crates/colmat-lapack/tests/lu.rs` check
  them against residual bounds.
- **Hosts where colmat-rs takes another kernel**: as for the LLT, the check was run on an Apple M1
  Pro, which has no SME.
