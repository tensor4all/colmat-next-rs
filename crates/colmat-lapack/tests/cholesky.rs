//! The Cholesky driver (#75) on `GenericBackend`, for the four native scalars. `colmat-core`
//! runs the same checks (`common`) on `NativeBackend`.
#![cfg(not(miri))]

mod common;

use colmat_primitives::GenericBackend;
use colmat_traits::{c32, c64};

macro_rules! on {
	($($module:ident: $T:ty),+) => {$(
		mod $module {
			use super::*;
			#[test]
			fn factors() {
				common::factors::<$T, _>(&GenericBackend);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			fn factors_on_teams() {
				common::factors_on_teams::<$T, _>(&GenericBackend);
			}
			#[test]
			fn regularizes() {
				common::regularizes::<$T, _>(&GenericBackend);
			}
			#[test]
			fn solves() {
				common::solves::<$T, _>(&GenericBackend);
			}
			#[test]
			fn rejects_a_row_major_matrix() {
				common::rejects_a_row_major_matrix::<$T, _>(&GenericBackend);
			}
			#[test]
			fn scratch_bound_holds_the_walk() {
				common::scratch_bound_holds_the_walk::<$T, _>(&GenericBackend);
			}
			#[test]
			fn with_plan_matches_the_entry() {
				common::with_plan_matches_the_entry::<$T, _>(&GenericBackend);
			}
			#[test]
			fn with_plan_rejects_another_plan() {
				common::with_plan_rejects_another_plan::<$T, _>(&GenericBackend);
			}
			#[test]
			fn scratch_is_a_function_of_its_inputs() {
				common::scratch_is_a_function_of_its_inputs::<$T, _>(&GenericBackend);
			}
		}
	)+};
}

on!(on_f64: f64, on_f32: f32, on_c64: c64, on_c32: c32);
