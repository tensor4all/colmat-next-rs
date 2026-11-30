//! The conformance suite (`colmat_primitives::conformance`, #60 step 3) on [`GenericBackend`],
//! for the four native scalars. `colmat-kernels` runs it on its `NativeBackend`.
//!
//! Not run under Miri: there the native backend plans the generic path for every native type
//! (`colmat-kernels`, `native.rs`), so its suite already runs these kernels in the scheduled
//! Miri jobs (`heavy-tests.yml`), within their limit (#21).
#![cfg(not(miri))]

use colmat_primitives::GenericBackend;
use colmat_primitives::backend_conformance_tests;
use colmat_traits::{c32, c64};

backend_conformance_tests!(GenericBackend; on_f64: f64, on_f32: f32, on_c64: c64, on_c32: c32);
