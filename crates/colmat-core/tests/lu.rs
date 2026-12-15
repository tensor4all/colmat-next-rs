//! The LU driver of `colmat-lapack` (#88) on `NativeBackend`, for the four native scalars: the
//! checks `colmat-lapack` runs on `GenericBackend` (`crates/colmat-lapack/tests/lu_common`), here,
//! since `colmat-lapack` does not depend on `colmat-kernels`.
#![cfg(not(miri))]

#[path = "../../colmat-lapack/tests/lu_common/mod.rs"]
mod lu_common;

use colmat_core::{NativeBackend, c32, c64};

macro_rules! on {
	($($module:ident: $T:ty),+) => {$(
		mod $module {
			use super::*;
			#[test]
			fn factors() {
				lu_common::factors::<$T, _>(&NativeBackend);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			fn factors_on_teams() {
				lu_common::factors_on_teams::<$T, _>(&NativeBackend);
			}
			#[test]
			fn solves() {
				lu_common::solves::<$T, _>(&NativeBackend);
			}
			#[test]
			fn rejects_its_wrong_inputs() {
				lu_common::rejects_its_wrong_inputs::<$T, _>(&NativeBackend);
			}
			#[test]
			fn scratch_bound_holds_the_walk() {
				lu_common::scratch_bound_holds_the_walk::<$T, _>(&NativeBackend);
			}
			#[test]
			fn with_plan_matches_the_entry() {
				lu_common::with_plan_matches_the_entry::<$T, _>(&NativeBackend);
			}
			#[test]
			fn with_plan_rejects_another_plan() {
				lu_common::with_plan_rejects_another_plan::<$T, _>(&NativeBackend);
			}
			#[test]
			fn scratch_is_a_function_of_its_inputs() {
				lu_common::scratch_is_a_function_of_its_inputs::<$T, _>(&NativeBackend);
			}
		}
	)+};
}

on!(on_f64: f64, on_f32: f32, on_c64: c64, on_c32: c32);
