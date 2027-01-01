//! The scratch bounds of the recursive primitives (#83) on `NativeBackend`: the bound each plan
//! reports holds the scratch a walk of the whole recursion finds on one thread, class by class;
//! a run on a team takes a stack of exactly the bound at the plan's width (the run checks its
//! stack at every level); and the bound does not fall as the call grows, also on teams whose
//! joins pay at every size.
//!
//! On a team the walk is not the reference: it puts a join's first half, slots included, in
//! `shared` and then counts a slot per participant again, where the bound lays the slots out in
//! `per_member` once (#72).
//!
//! Here rather than in `colmat-kernels`, which may not depend on a thread pool, even for its
//! tests (CI's `deny` job).
// the team shapes and the runs on teams need threadteam
#![cfg(feature = "threadteam")]

use colmat_base::ParShape;
use colmat_base::workspace::ScratchReq;
use colmat_kernels::NativeBackend;
use colmat_primitives::backend::{Backend, GemmtCall, TrsmCall};
use colmat_primitives::gemmt::{recursive_scratch, recursive_scratch_walk};
use colmat_primitives::trsm::{SolvePlan, solve_scratch, solve_scratch_walk};
use colmat_traits::{ComplexField, c64};
use core::num::NonZeroUsize;
use core::time::Duration;
use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};

/// `Seq`, and teams of several widths: with the host's dispatch costs, and with a nanosecond,
/// so that every join and flat split a shape allows is taken.
fn shapes() -> Vec<ParShape> {
	let cheap = DispatchCosts::for_class(HostClass::Generic).with(
		DispatchKind::Team,
		WidthCosts::flat(Duration::from_nanos(1)),
	);
	let mut out = vec![ParShape::Seq];
	for w in [2usize, 3, 4, 5, 8] {
		let team = ParShape::Team(NonZeroUsize::new(w).unwrap(), cheap, None);
		out.push(team);
		out.push(ParShape::team(w));
		// on a workspace: slots that all fit, some that do not, and none that fits
		for limit in [usize::MAX, 1 << 18, 0] {
			let workspace = Some(colmat_base::TeamWorkspace::new(limit));
			out.push(team.with_workspace(workspace));
		}
	}
	out
}

/// Whether a stack laid out for `bound` holds `exact`, class by class.
fn covers(bound: ScratchReq, exact: ScratchReq) -> bool {
	bound.holds(&exact)
}

const ORDERS: &[usize] = &[
	1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 64, 65, 100, 128, 129, 200, 256, 300,
	512,
];
const DEPTHS: &[usize] = &[
	1, 2, 8, 16, 17, 32, 63, 64, 65, 100, 128, 129, 200, 256, 513,
];

fn gemmt<T: ComplexField>()
where
	NativeBackend: Backend<T, GemmtPlan = colmat_kernels::GemmtPlan>,
{
	for par in shapes() {
		for &n in ORDERS {
			let mut last = ScratchReq::EMPTY;
			for &k in DEPTHS {
				let plan =
					NativeBackend.gemmt_plan(GemmtCall::new(n, k, false), par);
				let Some(rec) = plan.recursive() else {
					continue;
				};
				let (bound, exact) = (
					recursive_scratch::<T, _>(&NativeBackend, &rec),
					recursive_scratch_walk::<T, _>(&NativeBackend, &rec),
				);
				assert!(
					par.degree() > 1 || covers(bound, exact),
					"gemmt {n} x {k} on {par:?}: {bound:?} < {exact:?}"
				);
				assert!(
					covers(bound, last),
					"gemmt {n} x {k} on {par:?}: falls"
				);
				last = bound;
			}
		}
	}
}

fn trsm<T: ComplexField>()
where
	NativeBackend: Backend<T, TrsmPlan = SolvePlan>,
{
	for par in shapes() {
		for &n in ORDERS {
			// contiguous rows at aliasing column strides (staged), and the transposed layout
			for (rs, cs) in [(1isize, 1024isize), (1, 4096), (512, 1)] {
				let mut last = ScratchReq::EMPTY;
				for &k in DEPTHS {
					let plan = NativeBackend
						.trsm_plan(TrsmCall::new(n, k, false, rs, cs), par);
					let (bound, exact) = (
						solve_scratch::<T, _>(&NativeBackend, &plan),
						solve_scratch_walk::<T, _>(&NativeBackend, &plan),
					);
					assert!(
						par.degree() > 1 || covers(bound, exact),
						"trsm {n} x {k} ({rs}, {cs}) on {par:?}: {bound:?} < {exact:?}"
					);
					assert!(
						covers(bound, last),
						"trsm {n} x {k} ({rs}, {cs}) on {par:?}: falls"
					);
					last = bound;
				}
			}
		}
	}
}

#[test]
fn gemmt_bound_holds_the_walk() {
	gemmt::<f64>();
	gemmt::<c64>();
}

#[test]
fn trsm_bound_holds_the_walk() {
	trsm::<f64>();
	trsm::<c64>();
}

/// Runs the triangular product and the solve of each shape on teams of 2 to 5 with a stack of
/// exactly their plan's scratch at the plan's width: a short stack panics in the run.
fn runs_on_the_bound<T: ComplexField>()
where
	NativeBackend:
		Backend<T, GemmtPlan = colmat_kernels::GemmtPlan, TrsmPlan = SolvePlan>,
{
	use colmat_base::Mat;
	use colmat_base::utils::team::with_team;
	use colmat_base::{Accum, Conj};
	use dyn_stack::{MemBuffer, MemStack};
	let value = |i: usize, j: usize| -> T {
		let x = ((i * 7 + j * 13) % 17) as f64 / 64.0;
		T::from_f64_impl(if i == j { 2.0 } else { x })
	};
	for w in [2usize, 3, 4, 5] {
		with_team(w, |mut par| {
			let shape = par.shape();
			for (n, k) in
				[(64usize, 64usize), (200, 100), (300, 513), (512, 64)]
			{
				let lhs = Mat::<T>::from_fn(n, k, value);
				let mut dst = Mat::<T>::from_fn(n, n, value);
				let plan = NativeBackend
					.gemmt_plan(GemmtCall::new(n, k, false), shape);
				let req = NativeBackend
					.gemmt_scratch(&plan)
					.caller_backed(NativeBackend.gemmt_estimate(&plan).width);
				let mut buf = MemBuffer::new(req);
				NativeBackend.gemmt_run(
					&plan,
					dst.as_mut().as_dyn_stride_mut(),
					Accum::Add,
					lhs.as_ref().as_dyn_stride(),
					Conj::No,
					lhs.as_ref().transpose().as_dyn_stride(),
					Conj::Yes,
					&T::from_f64_impl(-1.0),
					par.reborrow(),
					MemStack::new(&mut buf),
				);
			}
			for (n, k) in
				[(64usize, 200usize), (100, 600), (128, 2000), (300, 300)]
			{
				let tri = Mat::<T>::from_fn(n, n, value);
				// contiguous rows at a column stride of 1024 elements, which the solve stages
				let mut big = Mat::<T>::from_fn(1024, k, value);
				let rhs = big.as_mut().get_mut(..n, ..);
				let plan = NativeBackend.trsm_plan(
					TrsmCall::new(
						n,
						k,
						false,
						rhs.row_stride(),
						rhs.col_stride(),
					),
					shape,
				);
				let req = NativeBackend
					.trsm_scratch(&plan)
					.caller_backed(NativeBackend.trsm_estimate(&plan).width);
				let mut buf = MemBuffer::new(req);
				NativeBackend.trsm_run(
					&plan,
					tri.as_ref().as_dyn_stride(),
					Conj::No,
					rhs.as_dyn_stride_mut(),
					par.reborrow(),
					MemStack::new(&mut buf),
				);
			}
		});
	}
}

#[test]
fn runs_on_the_bound_on_teams() {
	runs_on_the_bound::<f64>();
	runs_on_the_bound::<c64>();
}
