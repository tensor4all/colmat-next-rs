//! The native backend of colmat-next (trial): [`NativeBackend`], the kernels colmat-rs uses for
//! `f32`, `f64`, `c32` and `c64` (`nano-gemm`, `t4a-gemm`, `t4a-private-gemm-x86`).
//!
//! Step 2 of the backend boundary (#60, `docs/design/kernel-selection.md` §11.3, §11.6): the
//! kernels of #23, moved from `colmat-core` and offered as a value implementing
//! `colmat-primitives`'s [`Backend`](colmat_primitives::Backend). The host probe stays in
//! `colmat-base` for now, since the cost model reads it.
//!
//! # Plans
//!
//! [`GemmPlan`] records the path ([`GemmPath`]), the team width and the tile grid. It does not
//! record the kernel of each tile. `t4a-gemm` chooses between NEON and SME on Apple M4 and later,
//! and `t4a-private-gemm-x86` among its tile shapes, by their own gates on each call; the plan
//! names the backend only, and does not copy those gates. Whether those crates should take a
//! chosen kernel instead is an open question of #52 (§10).
//!
//! [`GemmtPlan`] (the triangular-output product, #66) records its path ([`GemmtPath`]): on
//! x86-64, `t4a-private-gemm-x86` into the triangle, with the number of column ranges of equal
//! area a team cuts it into; elsewhere, the recursion of `colmat-primitives` over this backend's
//! product.
//!
//! The triangular solve (#66) has no plan of its own here: it is `colmat-primitives`'s
//! [`SolvePlan`](colmat_primitives::trsm::SolvePlan), made to stage a right-hand side whose
//! column stride crowds one L1 set (`kernel-selection.md` §12 row 16).
//!
//! The Cholesky leaf (#60 step 5) has no plan of its own here either: it is
//! [`LeafPlan`](colmat_primitives::potrf::LeafPlan), made to stage a leaf of order at most 64
//! that is not column-major (colmat-rs#192).
//!
//! The row transpositions (#78) have no plan of their own here either: they are
//! [`SwapPlan`](colmat_primitives::swap::SwapPlan), and both backends run the same kernel (a swap
//! moves bits only).
//!
//! The LU leaf (#78) runs on [`LuLeafPlan`](colmat_primitives::lu::LuLeafPlan), made to stage
//! a row-major panel; its column-major kernel is colmat-rs's SIMD leaf for `f32` and `f64` and
//! the scalar leaf of [`colmat_primitives::lu`] for `c32` and `c64` (`native/lu.rs`).
//!
//! # Provenance
//!
//! The kernel calls are ported from colmat-rs at `71337cdc` (`faer/src/linalg/matmul/mod.rs`;
//! the triangular-output kernel and its area split from `faer/src/linalg/matmul/triangular.rs`
//! at `45a5be2`), a
//! fork of faer (<https://codeberg.org/sarah-quinones/faer>). faer is Copyright (c) 2026 sarah
//! quiñones el kazdadi; the modifications in colmat-rs are Copyright (c) tensor4all
//! contributors; both are distributed under the MIT licence, whose text is in this crate's
//! `LICENSE-faer` (see also `NOTICE`).
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(non_snake_case)]
#![warn(rustdoc::broken_intra_doc_links)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

// The views, the execution layer and their macros, reached as `crate::...` by the tests.
#[allow(unused_imports)]
use colmat_base::*;

mod native;

pub use native::{GemmPath, GemmPlan, GemmtPath, GemmtPlan, NativeBackend};
