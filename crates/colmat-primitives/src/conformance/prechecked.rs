//! The prechecked run methods ([`Backend::gemmt_run_prechecked`],
//! [`Backend::trsm_run_prechecked`], #83): the same bits as the checked ones.

use super::{Rng, Scalar, gemmt_stack, trsm_stack};
use crate::backend::{Backend, GemmtCall, TrsmCall};
use crate::{Accum, Conj, Mat, Par};
use dyn_stack::{MemBuffer, MemStack};

/// The shapes of both checks: below, at and above the recursions' base cases, smaller under
/// Miri.
fn shapes() -> &'static [(usize, usize)] {
	if cfg!(miri) {
		&[(1, 1), (5, 3), (17, 9)]
	} else {
		&[(1, 1), (5, 3), (17, 9), (40, 13), (130, 70)]
	}
}

/// [`Backend::gemmt_run_prechecked`] and [`Backend::trsm_run_prechecked`] give the bits of
/// [`Backend::gemmt_run`] and [`Backend::trsm_run`], on a stack of exactly the plan's scratch,
/// on `Par::Seq` and, with `threadteam`, on teams of 2 and 4.
///
/// # Panics
///
/// When the two entries differ.
#[track_caller]
pub fn run_prechecked_matches_run<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let widths: &[usize] = if cfg!(all(feature = "threadteam", not(miri))) {
		&[1, 2, 4]
	} else {
		&[1]
	};
	let mut rng = Rng(0x83b);
	for &(n, k) in shapes() {
		let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let c = Mat::<T>::from_fn(n, n, |_, _| rng.scalar());
		let tri = Mat::<T>::from_fn(n, n, |i, j| {
			let (re, im) = (rng.next(), rng.next());
			if i == j {
				T::from_parts(2.0 + re.abs(), im)
			} else {
				T::from_parts(re / n as f64, im / n as f64)
			}
		});
		let rhs = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		for &width in widths {
			let gemmt = |prechecked: bool| {
				let mut dst = c.clone();
				on_width(width, |par| {
					let plan = backend
						.gemmt_plan(GemmtCall::new(n, k, false), par.shape());
					let mut buf = MemBuffer::new(gemmt_stack(backend, &plan));
					let stack = MemStack::new(&mut buf);
					let alpha = T::from_parts(-1.0, 0.0);
					let args =
						(dst.as_mut(), a.as_ref(), b.as_ref().transpose());
					if prechecked {
						backend.gemmt_run_prechecked(
							&plan,
							args.0,
							Accum::Add,
							args.1,
							Conj::No,
							args.2,
							Conj::Yes,
							&alpha,
							par,
							stack,
						);
					} else {
						backend.gemmt_run(
							&plan,
							args.0,
							Accum::Add,
							args.1,
							Conj::No,
							args.2,
							Conj::Yes,
							&alpha,
							par,
							stack,
						);
					}
				});
				dst
			};
			assert!(
				gemmt(false) == gemmt(true),
				"{name} gemmt {n}x{n}x{k} width {width}: the prechecked run differs"
			);
			let trsm = |prechecked: bool| {
				let mut x = rhs.clone();
				on_width(width, |par| {
					let view = x.as_mut();
					let call = TrsmCall::new(
						n,
						k,
						false,
						view.row_stride(),
						view.col_stride(),
					);
					let plan = backend.trsm_plan(call, par.shape());
					let mut buf = MemBuffer::new(trsm_stack(backend, &plan));
					let stack = MemStack::new(&mut buf);
					if prechecked {
						backend.trsm_run_prechecked(
							&plan,
							tri.as_ref(),
							Conj::Yes,
							view,
							par,
							stack,
						);
					} else {
						backend.trsm_run(
							&plan,
							tri.as_ref(),
							Conj::Yes,
							view,
							par,
							stack,
						);
					}
				});
				x
			};
			assert!(
				trsm(false) == trsm(true),
				"{name} trsm {n}x{k} width {width}: the prechecked run differs"
			);
		}
	}
}

/// `go` on `Par::Seq` for width 1, on a team of `width` otherwise.
fn on_width(width: usize, go: impl FnOnce(Par<'_>)) {
	if width == 1 {
		go(Par::Seq);
		return;
	}
	#[cfg(feature = "threadteam")]
	colmat_base::utils::team::with_team(width, go);
	#[cfg(not(feature = "threadteam"))]
	unreachable!("teams need `threadteam`");
}
