//! The prechecked run methods ([`Backend::gemm_run_prechecked`],
//! [`Backend::gemmt_run_prechecked`], [`Backend::trsm_run_prechecked`], #83): the same bits as
//! the checked ones. That the checked methods still panic on a short stack before writing is
//! the `*_run_checks_its_inputs` checks' part.

use super::{Rng, Scalar, gemm_stack, gemmt_stack, trsm_stack};
use crate::backend::{Backend, GemmCall, GemmtCall, TrsmCall};
use crate::{Accum, Conj, Mat, Par};
use dyn_stack::{MemBuffer, MemStack};

/// The shapes of the checks, `(n, k)`: below, at and above the recursions' base cases, smaller
/// under Miri.
fn shapes() -> &'static [(usize, usize)] {
	if cfg!(miri) {
		&[(1, 1), (5, 3), (17, 9)]
	} else {
		&[(1, 1), (5, 3), (17, 9), (40, 13), (130, 70)]
	}
}

/// `Par::Seq`, and with `threadteam` teams of 2 and 4.
fn widths() -> &'static [usize] {
	if cfg!(all(feature = "threadteam", not(miri))) {
		&[1, 2, 4]
	} else {
		&[1]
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

/// [`Backend::gemm_run_prechecked`] gives the bits of [`Backend::gemm_run`] on the same plan,
/// both on a stack of exactly the plan's scratch, for `m x n x k` products with `m = n + 3`,
/// on `Par::Seq` and, with `threadteam`, on teams of 2 and 4.
///
/// # Panics
///
/// When the two methods differ.
#[track_caller]
pub fn gemm_run_prechecked_matches_run<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x83a);
	for &(n, k) in shapes() {
		let m = n + 3;
		let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
		let c = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
		let alpha = T::from_parts(-1.0, 0.5);
		for &width in widths() {
			let run = |prechecked: bool| {
				let mut dst = c.clone();
				on_width(width, |par| {
					let plan =
						backend.gemm_plan(GemmCall::new(m, n, k), par.shape());
					let mut buf = MemBuffer::new(gemm_stack(backend, &plan));
					let stack = MemStack::new(&mut buf);
					let (dst, lhs, rhs) =
						(dst.as_mut(), a.as_ref(), b.as_ref());
					if prechecked {
						backend.gemm_run_prechecked(
							&plan,
							dst,
							Accum::Add,
							lhs,
							Conj::Yes,
							rhs,
							Conj::No,
							&alpha,
							par,
							stack,
						);
					} else {
						backend.gemm_run(
							&plan,
							dst,
							Accum::Add,
							lhs,
							Conj::Yes,
							rhs,
							Conj::No,
							&alpha,
							par,
							stack,
						);
					}
				});
				dst
			};
			assert!(
				run(false) == run(true),
				"{name} gemm {m}x{n}x{k} width {width}: the prechecked run differs"
			);
		}
	}
}

/// [`Backend::gemmt_run_prechecked`] gives the bits of [`Backend::gemmt_run`] on the same
/// plan, as [`gemm_run_prechecked_matches_run`] checks for the product, on the lower triangle
/// of `A·Bᴴ` added to a full `n x n` matrix.
///
/// # Panics
///
/// When the two methods differ.
#[track_caller]
pub fn gemmt_run_prechecked_matches_run<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x83b);
	for &(n, k) in shapes() {
		let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let c = Mat::<T>::from_fn(n, n, |_, _| rng.scalar());
		let alpha = T::from_parts(-1.0, 0.0);
		for &width in widths() {
			let run = |prechecked: bool| {
				let mut dst = c.clone();
				on_width(width, |par| {
					let plan = backend
						.gemmt_plan(GemmtCall::new(n, k, false), par.shape());
					let mut buf = MemBuffer::new(gemmt_stack(backend, &plan));
					let stack = MemStack::new(&mut buf);
					let (dst, lhs, rhs) =
						(dst.as_mut(), a.as_ref(), b.as_ref().transpose());
					if prechecked {
						backend.gemmt_run_prechecked(
							&plan,
							dst,
							Accum::Add,
							lhs,
							Conj::No,
							rhs,
							Conj::Yes,
							&alpha,
							par,
							stack,
						);
					} else {
						backend.gemmt_run(
							&plan,
							dst,
							Accum::Add,
							lhs,
							Conj::No,
							rhs,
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
				run(false) == run(true),
				"{name} gemmt {n}x{n}x{k} width {width}: the prechecked run differs"
			);
		}
	}
}

/// [`Backend::trsm_run_prechecked`] gives the bits of [`Backend::trsm_run`] on the same plan,
/// as [`gemm_run_prechecked_matches_run`] checks for the product, for a lower triangle of
/// order `n` (its diagonal between 2 and 3 in modulus) and `k` right-hand sides.
///
/// # Panics
///
/// When the two methods differ.
#[track_caller]
pub fn trsm_run_prechecked_matches_run<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x83c);
	for &(n, k) in shapes() {
		let tri = Mat::<T>::from_fn(n, n, |i, j| {
			let (re, im) = (rng.next(), rng.next());
			if i == j {
				T::from_parts(2.0 + re.abs(), im)
			} else {
				T::from_parts(re / n as f64, im / n as f64)
			}
		});
		let rhs = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		for &width in widths() {
			let run = |prechecked: bool| {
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
				run(false) == run(true),
				"{name} trsm {n}x{k} width {width}: the prechecked run differs"
			);
		}
	}
}
