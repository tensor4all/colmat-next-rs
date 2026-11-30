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

/// The margin of the triangular solve's residual bound, per case (#60).
mod trsm_bound {
	use colmat_base::Conj;
	use colmat_primitives::GenericBackend;
	use colmat_primitives::conformance::{
		TrsmBound, TrsmCase, trsm_matches_the_reference_with, trsm_residual,
	};
	use colmat_primitives::trsm::Triangular;
	use std::panic::{AssertUnwindSafe, catch_unwind};

	/// A case of order `n` on `width`, lower and conjugated.
	fn case(n: usize, width: usize) -> TrsmCase {
		TrsmCase::new(n, 3, Triangular::Lower, Conj::Yes, width)
	}

	#[test]
	fn the_default_is_2_n_plus_2() {
		for n in [0, 1, 40, 300] {
			let (c, reason) = TrsmBound::default().c(&case(n, 1));
			assert!(
				c == 2.0 * (n as f64 + 2.0) && c == TrsmBound::default_c(n)
			);
			assert!(reason.is_none());
		}
	}

	#[test]
	fn an_exception_raises_c_on_its_cases_only() {
		let bound = TrsmBound::default()
			.with_exception("large orders", |case| {
				(case.n > 128).then_some(4.0 * (case.n as f64 + 2.0))
			})
			.with_exception("teams", |case| {
				(case.width > 1).then_some(3.0 * (case.n as f64 + 2.0))
			});
		assert!(bound.c(&case(10, 1)) == (24.0, None));
		assert!(bound.c(&case(10, 4)) == (36.0, Some("teams")));
		// the first exception that applies is taken
		assert!(bound.c(&case(200, 4)) == (808.0, Some("large orders")));
	}

	#[test]
	#[should_panic(expected = "below the default")]
	fn an_exception_cannot_lower_c() {
		let bound =
			TrsmBound::default().with_exception("tighter", |_| Some(1.0));
		let _ = bound.c(&case(10, 1));
	}

	#[test]
	#[should_panic(expected = "needs its reason")]
	fn an_exception_needs_its_reason() {
		let _ = TrsmBound::default().with_exception(" ", |_| None);
	}

	/// The residual is held to the margin it is given.
	#[test]
	fn the_residual_takes_the_margin() {
		// `1·x = 1` with `x` off by about 100 ε: within a margin of 200, not of the default 6
		let x = 1.0 + 100.0 * f64::EPSILON;
		let at = |c| {
			trsm_residual::<f64>(
				Triangular::Lower,
				Conj::No,
				1,
				|_, _| 1.0,
				|_| x,
				1.0,
				0,
				c,
			)
		};
		let (res, bound) = at(TrsmBound::default_c(1));
		assert!(res > bound, "{res} <= {bound}");
		let (res, bound) = at(200.0);
		assert!(res <= bound, "{res} > {bound}");
	}

	/// The checks ask the bound for the margin of their cases: an exception that is not a valid
	/// one stops them.
	#[test]
	fn the_checks_ask_the_bound() {
		let bound =
			TrsmBound::default().with_exception("invalid", |_| Some(0.0));
		let r = catch_unwind(AssertUnwindSafe(|| {
			trsm_matches_the_reference_with::<f64, _>(&GenericBackend, &bound)
		}));
		assert!(r.is_err());
		#[cfg(feature = "threadteam")]
		{
			let r = catch_unwind(AssertUnwindSafe(|| {
				colmat_primitives::conformance::trsm_is_within_the_bound_across_widths_with::<
					f64,
					_,
				>(&GenericBackend, &bound)
			}));
			assert!(r.is_err());
		}
	}
}
