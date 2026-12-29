//! F1 of the per-call fixed cost (#100; tensor4all-meta `docs/design/colmat-benchmark-probes.md`,
//! class F1; proposed in this trial): the calls the LLT and LU drivers make on `NativeBackend`,
//! counted by `colmat_primitives::probe`, not timed, so the test runs on any host.
//!
//! - The driver plan (its scratch bound) asks the backend for at most [`PLAN_QUERIES`] plans
//!   and as many scratch queries, whatever the order: before #96 the query walked the recursion,
//!   1475 plans for LLT at n = 1024 (`∝ n²`), 819 for LU.
//! - The factorization checks its stack once, at the public entry, and every product and solve
//!   below it runs prechecked (#98); before #98 every nested entry checked its own, 3773 checks
//!   for LLT at n = 1024.
//! - The backend builds at most [`PLANS_PER_RUN`] plans, and asks at most as many scratch
//!   queries, per run, plus [`PER_CALL`]: a guard against a nested entry querying its subtree
//!   again, which multiplies them by the depth. Not what tells #96 apart (2.7 plans per run for
//!   LLT at n = 1024 before it, 1.0 after; LU plans the leaves and swaps of both halves, so 2.3
//!   at n = 64 today): the two items above are.
//! - The driver's own calls (leaves, panel solves, trailing updates, row swaps) are at most
//!   [`RUNS_PER_PANEL`] per panel, a panel being a leaf run.
//!
//! The products the native solve and triangular product run in their own recursion are not
//! bounded per panel: they are about `(n / 32)²` (3710 for LLT at n = 1024), and each costs one
//! plan, one scratch query and one plan check. F2 times them; here they only enter the per-run
//! bound.
//!
//! Only the calling thread counts: on a team, what the members run inside a region is not seen.
//! Measured on the M1 Pro (n = 64, 256, 1024; one thread and a team of 4); the bounds leave
//! room for another host's dispatch costs, which change the team's widths.
#![cfg(all(feature = "probe-counters", not(miri)))]

use colmat_base::{Mat, Par};
use colmat_core::{NativeBackend, c64};
use colmat_lapack::cholesky::{LltPlan, llt_in_place};
use colmat_lapack::lu::{LuPlan, lu_in_place};
use colmat_primitives::Backend;
use colmat_primitives::potrf::Regularization;
use colmat_primitives::probe::{Counts, record};
use colmat_traits::ComplexField;
use dyn_stack::{MemBuffer, MemStack};

/// The orders: panels from 2 (LLT) or 8 (LU) to 32 or 128.
const ORDERS: [usize; 3] = [64, 256, 1024];
/// Plan builds, or scratch queries, of the driver plan, whatever the order (measured: 5 for LLT
/// and 6 for LU on one thread, 7 and 13 on a team of 4).
const PLAN_QUERIES: u64 = 16;
/// Plan builds, or scratch queries, per run (measured: at most 2.4, for LU at n = 64).
const PLANS_PER_RUN: f64 = 3.0;
/// Plan builds, or scratch queries, of a call whatever its runs.
const PER_CALL: f64 = 16.0;
/// The driver's runs per panel (measured: 3 for LLT, 4 for LU, at most).
const RUNS_PER_PANEL: u64 = 5;

/// `f` on `Par::Seq` (width 1) or a team of `width`.
fn on_width<R>(width: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
	if width == 1 {
		return f(Par::Seq);
	}
	#[cfg(feature = "threadteam")]
	{
		colmat_base::utils::team::with_team(width, f)
	}
	#[cfg(not(feature = "threadteam"))]
	{
		unreachable!("a team of {width} without threadteam")
	}
}

fn widths() -> &'static [usize] {
	if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	}
}

/// An `n x n` matrix with a dominant diagonal: positive definite when `T` is real and the
/// matrix symmetric, which the lower triangle the Cholesky factorization reads makes it.
fn dominant<T: ComplexField>(n: usize) -> Mat<T> {
	Mat::from_fn(n, n, |i, j| {
		let x = if i == j {
			2.0 * n as f64
		} else {
			((i * 7 + j * 13) % 17) as f64 / 17.0
		};
		T::from_f64_impl(x)
	})
}

#[track_caller]
fn check_plan(what: &str, n: usize, width: usize, counts: &Counts) {
	let ctx = format!("{what} plan, n = {n}, width {width}: {counts:?}");
	assert_eq!(counts.driver_plans, 1, "{ctx}");
	assert!(counts.plans.total() <= PLAN_QUERIES, "{ctx}");
	assert!(counts.scratch_queries.total() <= PLAN_QUERIES, "{ctx}");
	assert_eq!(counts.runs.total(), 0, "{ctx}");
}

#[track_caller]
fn check_run(what: &str, n: usize, width: usize, counts: &Counts, panels: u64) {
	let ctx = format!("{what} n = {n}, width {width}: {counts:?}");
	assert!(panels > 0, "{ctx}");
	assert_eq!(counts.driver_plans, 1, "one driver plan, {ctx}");
	assert_eq!(counts.stack_checks, 1, "one stack check, {ctx}");
	let runs = counts.runs.total();
	let bound = PLANS_PER_RUN * runs as f64 + PER_CALL;
	assert!(
		counts.plans.total() as f64 <= bound,
		"plan builds over {bound}, {ctx}"
	);
	assert!(
		counts.scratch_queries.total() as f64 <= bound,
		"scratch queries over {bound}, {ctx}"
	);
	let driver = runs - counts.runs.gemm;
	assert!(
		driver <= RUNS_PER_PANEL * panels,
		"driver runs over {RUNS_PER_PANEL} per panel, {ctx}"
	);
	// every product and solve trusts the entry's check
	assert_eq!(counts.prechecked_runs.gemmt, counts.runs.gemmt, "{ctx}");
	assert_eq!(counts.prechecked_runs.trsm, counts.runs.trsm, "{ctx}");
}

fn llt<T: ComplexField>()
where
	NativeBackend: Backend<T>,
{
	for &width in widths() {
		for n in ORDERS {
			let mut a = dominant::<T>(n);
			let counts = on_width(width, |par| {
				let (plan, counts) = record(|| {
					LltPlan::new::<T, _>(
						&NativeBackend,
						n,
						a.col_stride(),
						par.shape(),
					)
				});
				check_plan("LLT", n, width, &counts);
				let mut buf =
					MemBuffer::new(plan.scratch().caller_backed(width));
				let (info, counts) = record(|| {
					llt_in_place(
						&NativeBackend,
						a.as_mut(),
						Regularization::default(),
						par,
						MemStack::new(&mut buf),
					)
				});
				info.expect("positive definite");
				counts
			});
			check_run("LLT", n, width, &counts, counts.runs.potrf_leaf);
		}
	}
}

fn lu<T: ComplexField>()
where
	NativeBackend: Backend<T>,
{
	for &width in widths() {
		for n in ORDERS {
			let mut a = dominant::<T>(n);
			let mut perm = vec![0usize; n];
			let mut perm_inv = vec![0usize; n];
			let counts = on_width(width, |par| {
				let (plan, counts) = record(|| {
					LuPlan::new::<T, _>(
						&NativeBackend,
						n,
						n,
						a.col_stride(),
						par.shape(),
					)
				});
				check_plan("LU", n, width, &counts);
				let mut buf =
					MemBuffer::new(plan.scratch().caller_backed(width));
				let (_, counts) = record(|| {
					lu_in_place(
						&NativeBackend,
						a.as_mut(),
						&mut perm,
						&mut perm_inv,
						par,
						MemStack::new(&mut buf),
					);
				});
				counts
			});
			check_run("LU", n, width, &counts, counts.runs.lu_leaf);
		}
	}
}

#[test]
fn llt_calls_are_bounded_f64() {
	llt::<f64>();
}

#[test]
fn llt_calls_are_bounded_c64() {
	llt::<c64>();
}

#[test]
fn lu_calls_are_bounded_f64() {
	lu::<f64>();
}

#[test]
fn lu_calls_are_bounded_c64() {
	lu::<c64>();
}

/// Which route the split products of a team took: the slots of its workspace, or, over the
/// cap, the caller's stack (#79). On x86-64 the native kernels find their own memory instead.
#[cfg(all(feature = "threadteam", target_arch = "aarch64"))]
#[test]
fn the_route_of_the_slots_is_counted() {
	use threadteam::{Exec, Pool};
	let n = 400;
	let a = Mat::<f64>::from_fn(n, n, |i, j| (i + 2 * j) as f64);
	let product = |par: Par<'_>| {
		let mut c = Mat::<f64>::zeros(n, n);
		let req = colmat_primitives::matmul::matmul_scratch::<f64, _>(
			&NativeBackend,
			n,
			n,
			n,
			par.shape(),
		);
		let mut buf = MemBuffer::new(req.caller_backed(par.degree()));
		let ((), counts) = record(|| {
			colmat_primitives::matmul::matmul_with_scratch(
				&NativeBackend,
				c.as_mut(),
				colmat_base::Accum::Replace,
				a.as_ref(),
				colmat_base::Conj::No,
				a.as_ref(),
				colmat_base::Conj::No,
				1.0,
				par,
				MemStack::new(&mut buf),
			)
		});
		(counts.workspace_splits, counts.over_cap_splits)
	};
	let pool = |limit| {
		Pool::builder()
			.threads(4)
			.acquire_timeout(std::time::Duration::from_secs(30))
			.workspace_limit(limit)
			.build()
			.unwrap()
	};
	for (limit, want) in [(usize::MAX, (1, 0)), (1 << 20, (0, 1))] {
		let team = pool(limit).into_team(4).expect("an idle pool");
		let got = team.exec(4).team(|team| product(Par::Team(team))).unwrap();
		assert_eq!(got, want, "a cap of {limit} bytes");
	}
	let plain = pool(usize::MAX);
	let mut exec = Exec::new(&plain, 4).unwrap();
	assert_eq!(exec.team(|team| product(Par::Team(team))).unwrap(), (0, 0));
	assert_eq!(product(Par::Seq), (0, 0));
}
