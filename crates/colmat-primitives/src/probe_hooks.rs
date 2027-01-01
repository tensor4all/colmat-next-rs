//! The hooks of `probe` (#100): called by the backends of this repository, the
//! entries of this crate and the drivers above it. Each compiles to nothing without the feature
//! `probe-counters`. Not an API.

/// A primitive of [`Backend`](crate::Backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
	/// The matrix product.
	Gemm,
	/// The triangular-output product.
	Gemmt,
	/// The triangular solve.
	Trsm,
	/// The leaf of the Cholesky factorization.
	PotrfLeaf,
	/// The row transpositions of the LU factorization.
	SwapRows,
	/// The leaf of the LU factorization.
	LuLeaf,
}

/// Counts one plan build of `op` (a backend's `*_plan`).
#[inline(always)]
pub fn note_plan(op: Op) {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| *c.plans.of(op) += 1);
	let _ = op;
}

/// Counts one scratch query of `op` (a backend's `*_scratch`).
#[inline(always)]
pub fn note_scratch(op: Op) {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| *c.scratch_queries.of(op) += 1);
	let _ = op;
}

/// Counts one run of `op` (a backend's `*_run`, `*_run_alloc` or `*_run_prechecked`).
#[inline(always)]
pub fn note_run(op: Op) {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| *c.runs.of(op) += 1);
	let _ = op;
}

/// Counts one run of `op` through `*_run_prechecked`, besides its [`note_run`].
#[inline(always)]
pub fn note_prechecked(op: Op) {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| *c.prechecked_runs.of(op) += 1);
	let _ = op;
}

/// Counts one stack check: a public entry asserting that its stack holds its scratch.
#[inline(always)]
pub fn note_stack_check() {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| c.stack_checks += 1);
}

/// Counts one plan check: a run asserting that its views and parallelism are those of its plan.
#[inline(always)]
pub fn note_plan_check() {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| c.plan_checks += 1);
}

/// Counts one driver plan build (`LltPlan`, `LuPlan`).
#[inline(always)]
pub fn note_driver_plan() {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| c.driver_plans += 1);
}

/// Counts one product split over a team with a workspace: its tiles on the slots of the
/// workspace, or, over the cap, on the caller's stack.
#[inline(always)]
pub fn note_split_slots(workspace: bool) {
	#[cfg(feature = "probe-counters")]
	crate::probe::note(|c| {
		*(if workspace {
			&mut c.workspace_splits
		} else {
			&mut c.over_cap_splits
		}) += 1
	});
	let _ = workspace;
}
