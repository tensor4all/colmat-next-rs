//! The triangular-output product (`herk`/`syrk`, #66) on the scalar's default backend:
//! `dst ← [dst +] α·op(lhs)·op(rhs)` on a triangle of a square `dst` only.
//!
//! Each entry is the entry of the same name in [`colmat_primitives::gemmt`], on
//! [`T::default_backend()`](DefaultBackend::default_backend). Their documentation holds the
//! contract. A caller that wants another backend calls those entries directly.

use crate::DefaultBackend;
use colmat_base::mat::{AsMatMut, AsMatRef};
use colmat_base::workspace::ScratchReq;
use colmat_base::{Accum, Conj, Par, ParShape, Shape};
use colmat_primitives::gemmt as on;
pub use colmat_primitives::gemmt::Triangle;
use colmat_traits::Conjugate;
use dyn_stack::MemStack;

/// The scratch [`gemmt_with_scratch`] needs for a triangle of order `n` and depth `k` on `par`,
/// with the diagonal or without it (`strict`): [`colmat_primitives::gemmt::gemmt_scratch`] on
/// the default backend.
pub fn gemmt_scratch<T: DefaultBackend>(
	n: usize,
	k: usize,
	strict: bool,
	par: ParShape,
) -> ScratchReq {
	on::gemmt_scratch(T::default_backend(), n, k, strict, par)
}

/// [`colmat_primitives::gemmt::gemmt_with_scratch`] on the default backend: the product on the
/// `triangle` of `dst` with all working memory taken from `stack`.
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree, or when `stack` cannot hold the scratch;
/// both before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt_with_scratch<T: DefaultBackend, N: Shape, K: Shape>(
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = N, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
	stack: &mut MemStack,
) {
	on::gemmt_with_scratch(
		T::default_backend(),
		dst,
		triangle,
		accum,
		lhs,
		conj_lhs,
		rhs,
		conj_rhs,
		alpha,
		par,
		stack,
	)
}

/// [`colmat_primitives::gemmt::gemmt_with_conj`] on the default backend: the backend finds its
/// working memory itself and may allocate.
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt_with_conj<T: DefaultBackend, N: Shape, K: Shape>(
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = N, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) {
	on::gemmt_with_conj(
		T::default_backend(),
		dst,
		triangle,
		accum,
		lhs,
		conj_lhs,
		rhs,
		conj_rhs,
		alpha,
		par,
	)
}

/// [`colmat_primitives::gemmt::gemmt`] on the default backend: operands whose conjugation is in
/// their type.
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt<
	T: DefaultBackend,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = N, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: T,
	par: Par,
) {
	on::gemmt(
		T::default_backend(),
		dst,
		triangle,
		accum,
		lhs,
		rhs,
		alpha,
		par,
	)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{Mat, NativeBackend, c64};
	use dyn_stack::MemBuffer;

	/// Each default entry gives the bits of the same entry on `NativeBackend`, and the scratch
	/// query is that backend's, for a triangle computed whole and one the recursion halves (of
	/// order 17 under Miri, the smallest above the base case of 16).
	#[test]
	fn the_default_entries_run_on_the_native_backend() {
		let shapes: &[(usize, usize)] = if cfg!(miri) {
			&[(9, 4), (17, 3)]
		} else {
			&[(9, 4), (70, 33)]
		};
		for &(n, k) in shapes {
			let a = Mat::<c64>::from_fn(n, k, |i, j| {
				c64::new(i as f64 - 0.5 * j as f64, 0.25 * (i + j) as f64)
			});
			let alpha = c64::new(1.5, -0.5);
			for triangle in [Triangle::Lower, Triangle::StrictUpper] {
				assert_eq!(
					gemmt_scratch::<c64>(
						n,
						k,
						triangle.is_strict(),
						ParShape::Seq
					),
					on::gemmt_scratch::<c64, _>(
						&NativeBackend,
						n,
						k,
						triangle.is_strict(),
						ParShape::Seq
					),
				);
				let mut want = Mat::<c64>::zeros(n, n);
				on::gemmt(
					&NativeBackend,
					&mut want,
					triangle,
					Accum::Replace,
					&a,
					a.adjoint(),
					alpha,
					Par::Seq,
				);
				let mut got = Mat::<c64>::zeros(n, n);
				gemmt(
					&mut got,
					triangle,
					Accum::Replace,
					&a,
					a.adjoint(),
					alpha,
					Par::Seq,
				);
				assert_eq!(got, want);

				let mut got = Mat::<c64>::zeros(n, n);
				gemmt_with_conj(
					&mut got,
					triangle,
					Accum::Replace,
					&a,
					Conj::No,
					a.transpose(),
					Conj::Yes,
					alpha,
					Par::Seq,
				);
				assert_eq!(got, want);

				let mut got = Mat::<c64>::zeros(n, n);
				let mut buf = MemBuffer::new(
					gemmt_scratch::<c64>(
						n,
						k,
						triangle.is_strict(),
						ParShape::Seq,
					)
					.caller_backed(1),
				);
				gemmt_with_scratch(
					&mut got,
					triangle,
					Accum::Replace,
					&a,
					Conj::No,
					a.transpose(),
					Conj::Yes,
					alpha,
					Par::Seq,
					MemStack::new(&mut buf),
				);
				assert_eq!(got, want);
			}
		}
	}
}
