//! The default entries of colmat-next (trial): the matrix product and its triangular-output
//! variant on each scalar's default backend ([`DefaultBackend`]).
//!
//! The layers below are re-exported here, so `colmat_core::...` paths reach all of them:
//!
//! - `colmat-base` (re-exported at the root): the views, the execution layer and the host probe
//!   (step 1 of #60);
//! - `colmat-primitives` ([`backend`], [`generic`], [`split`], `trace` with the feature
//!   `trace-plans`, and `tuning` with the feature `tuning`): the [`Backend`] trait, the generic
//!   backend and the driver over any backend (step 2 of #60);
//! - `colmat-kernels` ([`NativeBackend`] and its plan): the native backend of `f32`, `f64`, `c32`
//!   and `c64`.
//!
//! [`linalg::matmul`], [`linalg::gemmt`] and [`linalg::trsm`] hold the entries on the default
//! backend; `colmat-primitives`'s [`matmul`](colmat_primitives::matmul),
//! [`gemmt`](colmat_primitives::gemmt) and [`trsm`](colmat_primitives::trsm) hold the same
//! entries for a backend the caller passes.
//! How the facade picks the default backend of a scalar is an open question of #60;
//! [`DefaultBackend`] is the answer proposed in this trial.
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(rustdoc::broken_intra_doc_links)]

#[doc(no_inline)]
pub use colmat_base::*;

#[cfg(feature = "trace-plans")]
#[doc(no_inline)]
pub use colmat_primitives::trace;
#[cfg(feature = "tuning")]
#[doc(no_inline)]
pub use colmat_primitives::tuning;
#[doc(no_inline)]
pub use colmat_primitives::{
	Backend, Estimate, GemmCall, GemmtCall, GenericBackend, LuLeafCall,
	PotrfLeafCall, SwapRowsCall, TrsmCall, backend, generic, lu, potrf, split,
	swap,
};

#[doc(no_inline)]
pub use colmat_kernels::{
	GemmPath, GemmPlan, GemmtPath, GemmtPlan, NativeBackend,
};

mod default_backend;
pub mod linalg;

pub use default_backend::DefaultBackend;
