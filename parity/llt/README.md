# LLT parity with colmat-rs

The Cholesky driver of `colmat-lapack` (#75) is a port of colmat-rs's LLT, and the maintainer
asked, on #75, for its bit-identity with colmat-rs to be checked in the repository. This directory
holds that check:

- `colmat-rs/`: a binary on colmat-rs at `55bf149f` (the fix of tensor4all/colmat-rs#332), in its
  own workspace with its own `Cargo.lock`, so that colmat-rs builds with the dependencies it ships
  with;
- `crates/colmat-core/examples/llt_parity.rs`: the same cases on this repository's driver, on
  `NativeBackend`;
- `check.sh`: runs both and fails when a line differs.

Each line is a hash (FNV-1a) of the bits of the factor's lower triangle, for a fixed, diagonally
dominant matrix, in `f64` and `f32`, at the orders 256, 512 and 1024, on `Par::Seq` and on a team
of 4. CI runs it on x86-64 (`parity` in `.github/workflows/ci.yml`).

```bash
parity/llt/check.sh
```

Not compared:

- **`c64` and `c32`**: this repository's complex SIMD provider orders its fused multiply-adds
  differently from colmat-rs's native complex kernels, so the bits differ (#74).
- **A regularized factorization**: colmat-rs before `55bf149f` wrote another diagonal
  (tensor4all/colmat-rs#332); the residual checks of `crates/colmat-lapack/tests` cover it.
- **Hosts where colmat-rs takes another kernel**: colmat-rs's `std` feature turns on the Apple SME
  kernels of its `gemm`, chosen at run time on hosts with SME. The check was run on an Apple M1
  Pro, which has none.
