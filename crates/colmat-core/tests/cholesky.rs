//! The Cholesky driver of `colmat-lapack` (#75) on `NativeBackend`, for the four native scalars:
//! the checks `colmat-lapack` runs on `GenericBackend` (`crates/colmat-lapack/tests/common`),
//! here, since `colmat-lapack` does not depend on `colmat-kernels`.
#![cfg(not(miri))]

#[path = "../../colmat-lapack/tests/common/mod.rs"]
mod common;

use colmat_core::{NativeBackend, c32, c64};

macro_rules! on {
	($($module:ident: $T:ty),+) => {$(
		mod $module {
			use super::*;
			#[test]
			fn factors() {
				common::factors::<$T, _>(&NativeBackend);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			fn factors_on_teams() {
				common::factors_on_teams::<$T, _>(&NativeBackend);
			}
			#[test]
			fn regularizes() {
				common::regularizes::<$T, _>(&NativeBackend);
			}
			#[test]
			fn solves() {
				common::solves::<$T, _>(&NativeBackend);
			}
			#[test]
			fn rejects_a_row_major_matrix() {
				common::rejects_a_row_major_matrix::<$T, _>(&NativeBackend);
			}
			#[test]
			fn scratch_bound_holds_the_walk() {
				common::scratch_bound_holds_the_walk::<$T, _>(&NativeBackend);
			}
			#[test]
			fn with_plan_matches_the_entry() {
				common::with_plan_matches_the_entry::<$T, _>(&NativeBackend);
			}
			#[test]
			fn with_plan_rejects_another_plan() {
				common::with_plan_rejects_another_plan::<$T, _>(&NativeBackend);
			}
			#[test]
			fn scratch_is_a_function_of_its_inputs() {
				common::scratch_is_a_function_of_its_inputs::<$T, _>(&NativeBackend);
			}
		}
	)+};
}

on!(on_f64: f64, on_f32: f32, on_c64: c64, on_c32: c32);
