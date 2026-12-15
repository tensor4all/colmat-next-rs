//! The LU driver (#88) on `GenericBackend`, for the four native scalars. `colmat-core` runs the
//! same checks (`lu_common`) on `NativeBackend`.
#![cfg(not(miri))]

mod lu_common;

use colmat_primitives::GenericBackend;
use colmat_traits::{c32, c64};

macro_rules! on {
	($($module:ident: $T:ty),+) => {$(
		mod $module {
			use super::*;
			#[test]
			fn factors() {
				lu_common::factors::<$T, _>(&GenericBackend);
			}
			#[cfg(feature = "threadteam")]
			#[test]
			fn factors_on_teams() {
				lu_common::factors_on_teams::<$T, _>(&GenericBackend);
			}
			#[test]
			fn solves() {
				lu_common::solves::<$T, _>(&GenericBackend);
			}
			#[test]
			fn rejects_its_wrong_inputs() {
				lu_common::rejects_its_wrong_inputs::<$T, _>(&GenericBackend);
			}
			#[test]
			fn scratch_bound_holds_the_walk() {
				lu_common::scratch_bound_holds_the_walk::<$T, _>(&GenericBackend);
			}
			#[test]
			fn with_plan_matches_the_entry() {
				lu_common::with_plan_matches_the_entry::<$T, _>(&GenericBackend);
			}
			#[test]
			fn with_plan_rejects_another_plan() {
				lu_common::with_plan_rejects_another_plan::<$T, _>(&GenericBackend);
			}
			#[test]
			fn scratch_is_a_function_of_its_inputs() {
				lu_common::scratch_is_a_function_of_its_inputs::<$T, _>(&GenericBackend);
			}
		}
	)+};
}

on!(on_f64: f64, on_f32: f32, on_c64: c64, on_c32: c32);
