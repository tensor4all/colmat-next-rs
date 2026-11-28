//! The matrix product of colmat-next (trial) and its kernel hook.
//!
//! [`linalg::matmul`] is the driver, which hands the packed products to the
//! scalar's kernel provider through the [`kernels::Gemm`] hook (#23, design
//! record §5 "Kernel hooks"), with the generic kernels for every scalar and
//! the native ones for `f32`, `f64`, `c32` and `c64`.
//!
//! The views, the execution layer and the host probe are in `colmat-base`
//! (step 1 of the backend boundary, #60), re-exported here unchanged, so
//! `colmat_core::Mat`, `colmat_core::Par` and the other paths keep working.
//!
//! # Provenance
//!
//! The product is ported from colmat-rs at `71337cdc` (`faer/src/linalg/matmul/mod.rs`), a fork
//! of faer (<https://codeberg.org/sarah-quinones/faer>). faer is Copyright (c) 2026 sarah quiñones
//! el kazdadi; the modifications in colmat-rs are Copyright (c) tensor4all contributors; both are
//! distributed under the MIT licence, whose text is in this crate's `LICENSE-faer` (see also
//! `NOTICE`). Each module states what it ports and what was changed.
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(non_snake_case)]
#![warn(rustdoc::broken_intra_doc_links)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[doc(no_inline)]
pub use colmat_base::*;

pub mod kernels;
pub mod linalg;
#[cfg(feature = "trace-plans")]
pub mod trace;
