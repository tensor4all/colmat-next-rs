//! Call counters for the per-call fixed cost (feature `probe-counters`, off by default; #100,
//! design in tensor4all-meta `docs/design/colmat-benchmark-probes.md`, class F1; proposed in this
//! trial).
//!
//! [`record`] runs a closure and returns, with its result, what the calling thread did
//! meanwhile ([`Counts`]):
//!
//! - per primitive, the plan builds, scratch queries and runs of the backends of this repository
//!   ([`GenericBackend`](crate::GenericBackend) and `colmat-kernels`' `NativeBackend`), wherever
//!   they are called from: a driver, or the backend's own recursion (a solve querying the
//!   scratch of its products, say);
//! - the stack checks of the public entries, the plan checks of the runs and the driver plan
//!   builds, counted by hooks in this crate and in `colmat-lapack`;
//! - the team dispatches (`colmat_base::probe`).
//!
//! Only the calling thread counts: what the members of a team do inside a region is not seen.
//! A backend outside this repository counts nothing of its own unless it calls the hooks.
//! The counts are deterministic for a given call, host and build, so a test can assert them
//! without timing. Without the feature this module is not compiled and the hooks compile to
//! nothing.
//!
//! ```
//! use colmat_primitives::GenericBackend;
//! use colmat_primitives::matmul::matmul;
//! use colmat_primitives::probe::record;
//! use colmat_base::{Accum, Mat, Par};
//!
//! let a = Mat::<f64>::zeros(4, 4);
//! let mut c = Mat::<f64>::zeros(4, 4);
//! let product = || matmul(&GenericBackend, &mut c, Accum::Replace, &a, &a, 1.0, Par::Seq);
//! let ((), counts) = record(product);
//! assert_eq!(counts.plans.gemm, 1);
//! assert_eq!(counts.runs.gemm, 1);
//! ```

use crate::probe_hooks::Op;
use core::cell::Cell;
use core::ops::{Add, Sub};

/// One count per primitive of [`Backend`](crate::Backend).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PerPrimitive {
	/// The matrix product.
	pub gemm: u64,
	/// The triangular-output product.
	pub gemmt: u64,
	/// The triangular solve.
	pub trsm: u64,
	/// The leaf of the Cholesky factorization.
	pub potrf_leaf: u64,
	/// The row transpositions of the LU factorization.
	pub swap_rows: u64,
	/// The leaf of the LU factorization.
	pub lu_leaf: u64,
}

impl PerPrimitive {
	/// The sum over the primitives.
	#[inline]
	pub fn total(&self) -> u64 {
		self.gemm
			+ self.gemmt
			+ self.trsm
			+ self.potrf_leaf
			+ self.swap_rows
			+ self.lu_leaf
	}

	/// The count of `op`.
	pub(crate) fn of(&mut self, op: Op) -> &mut u64 {
		match op {
			Op::Gemm => &mut self.gemm,
			Op::Gemmt => &mut self.gemmt,
			Op::Trsm => &mut self.trsm,
			Op::PotrfLeaf => &mut self.potrf_leaf,
			Op::SwapRows => &mut self.swap_rows,
			Op::LuLeaf => &mut self.lu_leaf,
		}
	}

	fn zip(self, other: Self, f: impl Fn(u64, u64) -> u64) -> Self {
		Self {
			gemm: f(self.gemm, other.gemm),
			gemmt: f(self.gemmt, other.gemmt),
			trsm: f(self.trsm, other.trsm),
			potrf_leaf: f(self.potrf_leaf, other.potrf_leaf),
			swap_rows: f(self.swap_rows, other.swap_rows),
			lu_leaf: f(self.lu_leaf, other.lu_leaf),
		}
	}
}

impl Add for PerPrimitive {
	type Output = Self;
	fn add(self, other: Self) -> Self {
		self.zip(other, u64::wrapping_add)
	}
}

impl Sub for PerPrimitive {
	type Output = Self;
	fn sub(self, other: Self) -> Self {
		self.zip(other, u64::wrapping_sub)
	}
}

/// What the calling thread did during a [`record`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Counts {
	/// The backend's plan builds (`*_plan`).
	pub plans: PerPrimitive,
	/// The backend's scratch queries (`*_scratch`).
	pub scratch_queries: PerPrimitive,
	/// The backend's runs (`*_run`, `*_run_alloc`, `*_run_prechecked`).
	pub runs: PerPrimitive,
	/// Of [`Counts::runs`], those through `*_run_prechecked`.
	pub prechecked_runs: PerPrimitive,
	/// The stack checks of the public entries (an asserted `MemStack::can_hold`).
	pub stack_checks: u64,
	/// The plan checks of the runs (views and parallelism against the plan).
	pub plan_checks: u64,
	/// The driver plan builds (`LltPlan`, `LuPlan`).
	pub driver_plans: u64,
	/// The products split over a team whose tiles took their slots from its workspace.
	pub workspace_splits: u64,
	/// Those on such a team whose slots do not fit the cap of the workspace: their tiles took
	/// the caller's stack and lost the placement (#79, temporary).
	pub over_cap_splits: u64,
	/// The team dispatches (`colmat_base::probe::dispatches`).
	pub dispatches: u64,
}

impl Sub for Counts {
	type Output = Self;
	fn sub(self, other: Self) -> Self {
		Self {
			plans: self.plans - other.plans,
			scratch_queries: self.scratch_queries - other.scratch_queries,
			runs: self.runs - other.runs,
			prechecked_runs: self.prechecked_runs - other.prechecked_runs,
			stack_checks: self.stack_checks.wrapping_sub(other.stack_checks),
			plan_checks: self.plan_checks.wrapping_sub(other.plan_checks),
			driver_plans: self.driver_plans.wrapping_sub(other.driver_plans),
			workspace_splits: self
				.workspace_splits
				.wrapping_sub(other.workspace_splits),
			over_cap_splits: self
				.over_cap_splits
				.wrapping_sub(other.over_cap_splits),
			dispatches: self.dispatches.wrapping_sub(other.dispatches),
		}
	}
}

std::thread_local! {
	/// The running totals of this thread; [`record`] returns a difference of two readings.
	static TOTALS: Cell<Counts> = const {
		Cell::new(Counts {
			plans: ZERO,
			scratch_queries: ZERO,
			runs: ZERO,
			prechecked_runs: ZERO,
			stack_checks: 0,
			plan_checks: 0,
			driver_plans: 0,
			workspace_splits: 0,
			over_cap_splits: 0,
			dispatches: 0,
		})
	};
}

const ZERO: PerPrimitive = PerPrimitive {
	gemm: 0,
	gemmt: 0,
	trsm: 0,
	potrf_leaf: 0,
	swap_rows: 0,
	lu_leaf: 0,
};

/// The totals of this thread so far.
fn totals() -> Counts {
	let mut counts = TOTALS.try_with(Cell::get).unwrap_or_default();
	counts.dispatches = colmat_base::probe::dispatches();
	counts
}

/// Applies `f` to the totals of this thread.
#[inline]
pub(crate) fn note(f: impl FnOnce(&mut Counts)) {
	let _ = TOTALS.try_with(|totals| {
		let mut counts = totals.get();
		f(&mut counts);
		totals.set(counts);
	});
}

/// Runs `f`, and returns its result with what this thread counted meanwhile. Records nest: an
/// inner one's counts are in the outer one's too.
pub fn record<R>(f: impl FnOnce() -> R) -> (R, Counts) {
	let before = totals();
	let out = f();
	(out, totals() - before)
}
