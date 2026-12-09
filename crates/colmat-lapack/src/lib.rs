//! LAPACK-level routines of colmat-next (trial), generic over the backend of the primitives
//! (#60, `docs/design/kernel-selection.md` §11.3): a routine takes the backend as a value
//! (`&B` with `B: Backend<T>`) and composes its primitives, so a third-party backend runs every
//! routine of this crate.
//!
//! - [`cholesky`]: the Cholesky factorization and its solve (#75; #54 stage 2).
//! - [`lu`]: the LU factorization with partial pivoting and its solve (#88; #54 stage 3).
//!
//! # Provenance
//!
//! Ported from colmat-rs at `45a5be2`, a fork of faer (<https://codeberg.org/sarah-quinones/faer>).
//! faer is Copyright (c) 2026 sarah quiñones el kazdadi; the modifications in colmat-rs are
//! Copyright (c) tensor4all contributors; both are distributed under the MIT licence, whose text
//! is in this crate's `LICENSE-faer` (see also `NOTICE`).
#![cfg_attr(not(feature = "std"), no_std)]

pub mod cholesky;
pub mod lu;
