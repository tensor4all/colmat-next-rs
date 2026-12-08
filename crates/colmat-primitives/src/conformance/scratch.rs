//! The checks of the three-class scratch (#79, stage 1): a run takes its plan's
//! [`ScratchReq`] on the caller-backed route at the plan's estimate width, and no more.

use super::{Rng, Scalar};
use crate::backend::{Backend, GemmCall, GemmtCall, TrsmCall};
use crate::{Accum, Conj, Mat, Par};
use colmat_base::workspace::ScratchReq;
use dyn_stack::{MemBuffer, MemStack};
extern crate std;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs `f` on `Par::Seq` (`width` 1) or a team of `width`.
fn on_width<R>(width: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
	if width < 2 {
		f(Par::Seq)
	} else {
		colmat_base::utils::team::with_team(width, f)
	}
}

/// The checks of one plan on a `Par` of `degree` participants: its estimate `width` is at most
/// `degree`; a stack of `req` caller-backed at `width` serves the run, and one at `degree`
/// gives the same bits; a stack of one participant fewer, when `per_member` is not empty,
/// panics before the output changes. `attempt(w)` runs the plan with a stack of
/// `req.caller_backed(w)` and returns whether it panicked and the output; `before` is the
/// output before any run.
#[track_caller]
fn check(
	ctx: &str,
	req: ScratchReq,
	width: usize,
	degree: usize,
	attempt: &mut dyn FnMut(usize) -> (bool, Mat<f64>),
	before: &Mat<f64>,
) {
	assert!(
		1 <= width && width <= degree.max(1),
		"{ctx}: estimate width {width} on a Par of degree {degree}"
	);
	let (panicked, at_width) = attempt(width);
	assert!(
		!panicked,
		"{ctx}: the stack of the estimate width {width} is short"
	);
	let (panicked, at_degree) = attempt(degree.max(width));
	assert!(
		!panicked,
		"{ctx}: the stack of the degree {degree} is short"
	);
	assert!(
		at_width == at_degree,
		"{ctx}: the result depends on the stack's size"
	);
	if req.per_member.size_bytes() != 0 {
		let (panicked, short) = attempt(width - 1);
		assert!(
			panicked && short == *before,
			"{ctx}: a stack for {} participants was taken, or the output changed",
			width - 1
		);
	}
}

/// The bits of a matrix of `T`, as `f64` pairs, so that one comparison serves every scalar.
fn bits<T: Scalar>(m: &Mat<T>) -> Mat<f64> {
	Mat::<f64>::from_fn(m.nrows(), 2 * m.ncols(), |i, j| {
		let (re, im) = m[(i, j / 2)].to_parts();
		if j % 2 == 0 { re } else { im }
	})
}

/// [`Backend::gemm_run`], [`Backend::gemmt_run`] and [`Backend::trsm_run`] each take their
/// plan's [`ScratchReq`] on the caller-backed route at the plan's estimate width
/// ([`Estimate::width`](crate::backend::Estimate::width)), at most the degree of the `Par`, on
/// `Par::Seq` and on teams of 2 to 6, for shapes with uneven tiles: a stack of that size
/// serves the run, a larger one gives the same bits, and one participant's slot fewer panics
/// before the output changes (#79: "`*_run` uses at most that many participants").
///
/// # Panics
///
/// When a check does not hold.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn runs_on_the_scratch_of_its_estimate_width<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(83);
	let one = T::from_parts(1.0, 0.0);
	for width in 1..=6usize {
		// the product, with edges that leave the last tiles shorter
		for (m, n, k) in
			[(257usize, 131usize, 129usize), (300, 3, 200), (64, 64, 64)]
		{
			let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
			let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
			let before = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
			on_width(width, |mut par| {
				let degree = par.degree();
				let plan =
					backend.gemm_plan(GemmCall::new(m, n, k), par.shape());
				let w = backend.gemm_estimate(&plan).width;
				let req = backend.gemm_scratch(&plan, w);
				let mut attempt = |sw: usize| {
					let mut dst = before.clone();
					let mut buf = MemBuffer::new(req.caller_backed(sw));
					let r = catch_unwind(AssertUnwindSafe(|| {
						backend.gemm_run(
							&plan,
							dst.as_mut().as_dyn_stride_mut(),
							Accum::Add,
							a.as_ref().as_dyn_stride(),
							Conj::No,
							b.as_ref().as_dyn_stride(),
							Conj::No,
							&one,
							par.reborrow(),
							MemStack::new(&mut buf),
						)
					}));
					(r.is_err(), bits(&dst))
				};
				check(
					&alloc::format!("{name} gemm {m}x{n}x{k} on {width}"),
					req,
					w,
					degree,
					&mut attempt,
					&bits(&before),
				);
			});
		}
		// the triangular-output product
		for (n, k) in [(200usize, 100usize), (33, 300)] {
			let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
			let before = Mat::<T>::from_fn(n, n, |_, _| rng.scalar());
			on_width(width, |mut par| {
				let degree = par.degree();
				let plan = backend
					.gemmt_plan(GemmtCall::new(n, k, false), par.shape());
				let w = backend.gemmt_estimate(&plan).width;
				let req = backend.gemmt_scratch(&plan);
				let mut attempt = |sw: usize| {
					let mut dst = before.clone();
					let mut buf = MemBuffer::new(req.caller_backed(sw));
					let r = catch_unwind(AssertUnwindSafe(|| {
						backend.gemmt_run(
							&plan,
							dst.as_mut().as_dyn_stride_mut(),
							Accum::Add,
							a.as_ref().as_dyn_stride(),
							Conj::No,
							a.as_ref().transpose().as_dyn_stride(),
							Conj::Yes,
							&one,
							par.reborrow(),
							MemStack::new(&mut buf),
						)
					}));
					(r.is_err(), bits(&dst))
				};
				check(
					&alloc::format!("{name} gemmt {n}x{k} on {width}"),
					req,
					w,
					degree,
					&mut attempt,
					&bits(&before),
				);
			});
		}
		// the solve: many right-hand sides (the flat split), and an order that recurses
		for (n, k) in [(100usize, 300usize), (200, 40)] {
			let tri = Mat::<T>::from_fn(n, n, |i, j| {
				if i == j {
					T::from_parts(2.0 + n as f64, 0.0)
				} else {
					rng.scalar()
				}
			});
			let before = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
			on_width(width, |mut par| {
				let degree = par.degree();
				let call = TrsmCall::new(
					n,
					k,
					false,
					before.as_ref().row_stride(),
					before.as_ref().col_stride(),
				);
				let plan = backend.trsm_plan(call, par.shape());
				let w = backend.trsm_estimate(&plan).width;
				let req = backend.trsm_scratch(&plan);
				let mut attempt = |sw: usize| {
					let mut rhs = before.clone();
					let mut buf = MemBuffer::new(req.caller_backed(sw));
					let r = catch_unwind(AssertUnwindSafe(|| {
						backend.trsm_run(
							&plan,
							tri.as_ref().as_dyn_stride(),
							Conj::No,
							rhs.as_mut().as_dyn_stride_mut(),
							par.reborrow(),
							MemStack::new(&mut buf),
						)
					}));
					(r.is_err(), bits(&rhs))
				};
				check(
					&alloc::format!("{name} trsm {n}x{k} on {width}"),
					req,
					w,
					degree,
					&mut attempt,
					&bits(&before),
				);
			});
		}
	}
}
