//! The backend of the BLAS-like primitives for colmat-next (trial): the [`Backend`] trait, the
//! generic backend ([`GenericBackend`]), and the matrix-product driver over any backend
//! ([`matmul`]).
//!
//! Step 2 of the backend boundary (#60, `docs/design/kernel-selection.md` §11.6): a backend is a
//! value passed to the drivers, not a type the scalar names, so a third party can replace the
//! kernels of `f64` without a scalar type of its own. The trait holds the matrix product, its
//! triangular-output variant, the triangular solve (#66), the Cholesky leaf, and the row transpositions and the leaf of the LU factorization (#78) so far; level-2 and the other level-3
//! primitives join it as #54 reaches them. The native backend
//! of `f32`, `f64`, `c32` and `c64` is in `colmat-kernels`, and the entries on each scalar's
//! default backend are in `colmat-core`.
//!
//! - [`backend`]: the trait, its contract, the call and the estimate;
//! - [`generic`]: [`GenericBackend`] and the generic kernels;
//! - [`split`]: the team split of a product, which a backend may use for its plan;
//! - [`lu`]: the leaf of the LU factorization with partial pivoting: its contract, and the
//!   kernels every backend of this repository runs (`colmat-kernels` adds the SIMD leaf);
//! - [`matmul`]: the driver;
//! - [`gemmt`]: the triangular-output product (`herk`/`syrk`): its driver, and the recursion over
//!   any backend's product;
//! - [`potrf`]: the leaf of the Cholesky factorization: its contract, and the kernel every
//!   backend of this repository runs;
//! - [`swap`]: the row transpositions of the LU factorization (`swap_rows`): their contract,
//!   and the kernel every backend of this repository runs;
//! - [`trsm`]: the triangular solve: its driver, and the recursion over any backend's product;
//! - `trace` (feature `trace-plans`): the plans that ran;
//! - `probe` (feature `probe-counters`): the call counters of the per-call fixed cost;
//! - `tuning` (feature `tuning`): run-time overrides for kernel selection and driver constants (#101);
//! - `conformance` (feature `conformance`): the conformance suite a backend runs in its tests.
//!
//! # Provenance
//!
//! The generic kernels and the driver are ported from colmat-rs at `71337cdc`
//! (`faer/src/linalg/matmul/mod.rs`), a fork of faer (<https://codeberg.org/sarah-quinones/faer>).
//! faer is Copyright (c) 2026 sarah quiñones el kazdadi; the modifications in colmat-rs are
//! Copyright (c) tensor4all contributors; both are distributed under the MIT licence, whose text
//! is in this crate's `LICENSE-faer` (see also `NOTICE`). Each module states what it ports and
//! what was changed.
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(non_snake_case)]
#![warn(rustdoc::broken_intra_doc_links)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

// The views, the execution layer and their macros, reached as `crate::...` by the ported code.
#[allow(unused_imports)]
use colmat_base::*;

pub mod backend;
#[cfg(feature = "conformance")]
pub mod conformance;
pub mod gemmt;
pub mod generic;
pub mod lu;
pub mod matmul;
pub mod potrf;
#[cfg(feature = "probe-counters")]
pub mod probe;
#[doc(hidden)]
pub mod probe_hooks;
pub mod split;
pub mod swap;
#[cfg(feature = "trace-plans")]
pub mod trace;
pub mod trsm;
#[cfg(feature = "tuning")]
pub mod tuning;

pub use backend::{
	Backend, Estimate, GemmCall, GemmtCall, LuLeafCall, PotrfLeafCall,
	SwapRowsCall, TrsmCall,
};
pub use generic::GenericBackend;
