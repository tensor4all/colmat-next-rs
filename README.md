# colmat-next-rs

Next-generation colmat development.

**Status: trial.** This repository is a trial of building the next-generation colmat design as a
new codebase. Whether development continues here or inside
[colmat-rs](https://github.com/tensor4all/colmat-rs) has not been decided; that decision belongs to
the colmat maintainers. Until then, the design references are
[#2](https://github.com/tensor4all/colmat-next-rs/issues/2) and `tensor4all-meta`
[`docs/design/next-generation-dense-linear-algebra.md`](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/next-generation-dense-linear-algebra.md),
and nothing in this repository overrides them.

No crate is published from this repository. The workspace has five crates so far:

- [`colmat-traits`](crates/colmat-traits): the scalar contract (arithmetic and precision, S0) and
  optional SIMD providers (S1), proposed in this trial for #2 (#6).
- [`colmat-base`](crates/colmat-base): matrix views (`Mat`, `Col`, `Row`, `Diag`, `Perm`), `zip!`
  iteration and layout copies, ported from colmat-rs without rayon (#12), and the execution layer
  (`Par`, the team operations on threadteam, the cost model, the caller-owned workspace, #20) with
  the host probe (#55). It is the crate that backends and drivers share (#60).
- [`colmat-primitives`](crates/colmat-primitives): the backend trait of the BLAS-like primitives
  (`Backend<T>`, the matrix product, its triangular-output variant, the triangular solve, the Cholesky leaf, and the LU row swaps and leaf so far), the generic backend, the matrix-product driver
  over any backend, and the conformance suite a backend runs in its tests (#60).
- [`colmat-kernels`](crates/colmat-kernels): the native backend of `f32`, `f64`, `c32` and `c64`
  (`nano-gemm`, `t4a-gemm`, `t4a-private-gemm-x86`; #23, #60).
- [`colmat-lapack`](crates/colmat-lapack): the LAPACK-level routines, generic over the backend:
  the Cholesky factorization and its solve so far (#75).
- [`colmat-core`](crates/colmat-core): the matrix product on each scalar's default backend
  (`DefaultBackend`, proposed in this trial), re-exporting the crates below it.

## Background

[colmat-rs](https://github.com/tensor4all/colmat-rs) is a pure-Rust dense and sparse linear algebra
library for scientific and HPC work, a fork of [faer](https://codeberg.org/sarah-quinones/faer). #2
(copied from the archived tensor4all/t4a-faer#415) discusses a next generation of its dense linear
algebra: coarse-grained primitives, a scalar-dependent cost model, a candidate `colmat-core` split,
and xprec (`Df64`) support. The `tensor4all-meta` design document above records that discussion,
with status "design under review".

## Working in this repository

- Contributors: read [`CONTRIBUTING.md`](CONTRIBUTING.md); agents start from [`AGENTS.md`](AGENTS.md).
- Design notes: [`docs/design/`](docs/design/README.md).

## License

MIT; see [`LICENSE`](LICENSE). The maintainers chose MIT over a dual MIT/Apache-2.0 license
(#29), since the code ported from faer and colmat-rs is MIT only. Ported code keeps its upstream
notices; see [`NOTICE`](NOTICE) and [`REPOSITORY_RULES.md`](REPOSITORY_RULES.md).
