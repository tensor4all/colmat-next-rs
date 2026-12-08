//! The triangular solve (`trsm`, #66) on the scalar's default backend: `B ← op(A)⁻¹·B` in place,
//! from the left, with `A` lower or upper triangular and its diagonal read or taken as ones.
//!
//! Each entry is the entry of the same name in [`colmat_primitives::trsm`], on
//! [`T::default_backend()`](DefaultBackend::default_backend). Their documentation holds the
//! contract. A caller that wants another backend calls those entries directly.

use crate::DefaultBackend;
use colmat_base::mat::{AsMatMut, AsMatRef};
use colmat_base::workspace::ScratchReq;
use colmat_base::{Conj, Par, ParShape, Shape};
use colmat_primitives::trsm as on;
pub use colmat_primitives::trsm::Triangular;
use colmat_traits::Conjugate;
use dyn_stack::MemStack;

/// The scratch [`trsm_with_scratch`] needs for a solve with `triangular` of order `n` against
/// `k` right-hand sides of strides `rhs_strides` on `par`:
/// [`colmat_primitives::trsm::trsm_scratch`] on the default backend.
pub fn trsm_scratch<T: DefaultBackend>(
	triangular: Triangular,
	n: usize,
	k: usize,
	rhs_strides: (isize, isize),
	par: ParShape,
) -> ScratchReq {
	on::trsm_scratch(T::default_backend(), triangular, n, k, rhs_strides, par)
}

/// [`colmat_primitives::trsm::trsm_with_scratch`] on the default backend: the solve with all
/// working memory taken from `stack`.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, or when `stack` cannot hold the
/// scratch; both before `rhs` is written.
#[track_caller]
pub fn trsm_with_scratch<T: DefaultBackend, N: Shape, K: Shape>(
	tri: impl AsMatRef<T = T, Rows = N, Cols = N>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
	stack: &mut MemStack,
) {
	on::trsm_with_scratch(
		T::default_backend(),
		tri,
		triangular,
		conj_tri,
		rhs,
		par,
		stack,
	)
}

/// [`colmat_primitives::trsm::trsm_with_conj`] on the default backend: it may allocate.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, before `rhs` is written.
#[track_caller]
pub fn trsm_with_conj<T: DefaultBackend, N: Shape, K: Shape>(
	tri: impl AsMatRef<T = T, Rows = N, Cols = N>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
) {
	on::trsm_with_conj(
		T::default_backend(),
		tri,
		triangular,
		conj_tri,
		rhs,
		par,
	)
}

/// [`colmat_primitives::trsm::trsm`] on the default backend: the conjugation of `tri` is in its
/// type.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, before `rhs` is written.
#[track_caller]
pub fn trsm<
	T: DefaultBackend,
	TriT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	tri: impl AsMatRef<T = TriT, Rows = N, Cols = N>,
	triangular: Triangular,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
) {
	on::trsm(T::default_backend(), tri, triangular, rhs, par)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{Mat, NativeBackend, c64};
	use dyn_stack::MemBuffer;

	/// Each default entry gives the bits of the same entry on `NativeBackend`, and the scratch
	/// query is that backend's, for a solve by substitution and one the recursion cuts, with
	/// columns 4 KiB apart in the second (which the native plan stages). Under Miri the second
	/// has 16 rows and 24 columns, the smallest solve the plan stages.
	#[test]
	fn the_default_entries_run_on_the_native_backend() {
		let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
			&[(3, 2, 3), (16, 24, 256)]
		} else {
			&[(3, 2, 3), (40, 30, 256)]
		};
		for &(n, k, ld) in shapes {
			let a = Mat::<c64>::from_fn(n, n, |i, j| {
				if i == j {
					c64::new(2.0, 0.5)
				} else {
					c64::new(i as f64 - 0.5 * j as f64, 0.25 * (i + j) as f64)
						* (0.5 / (n * n) as f64)
				}
			});
			let b = Mat::<c64>::from_fn(ld, k, |i, j| {
				c64::new((i + 2 * j) as f64, -(i as f64))
			});
			for triangular in [Triangular::Lower, Triangular::UnitUpper] {
				let strides = (1, ld as isize);
				assert_eq!(
					trsm_scratch::<c64>(
						triangular,
						n,
						k,
						strides,
						ParShape::Seq
					),
					on::trsm_scratch::<c64, _>(
						&NativeBackend,
						triangular,
						n,
						k,
						strides,
						ParShape::Seq
					),
				);
				let mut want = b.clone();
				on::trsm(
					&NativeBackend,
					a.adjoint(),
					triangular,
					want.as_mut().subrows_mut(0, n),
					Par::Seq,
				);

				let mut got = b.clone();
				trsm(
					a.adjoint(),
					triangular,
					got.as_mut().subrows_mut(0, n),
					Par::Seq,
				);
				assert_eq!(got, want);

				let mut got = b.clone();
				trsm_with_conj(
					a.transpose(),
					triangular,
					Conj::Yes,
					got.as_mut().subrows_mut(0, n),
					Par::Seq,
				);
				assert_eq!(got, want);

				let mut got = b.clone();
				let mut buf = MemBuffer::new(
					trsm_scratch::<c64>(
						triangular,
						n,
						k,
						strides,
						ParShape::Seq,
					)
					.caller_backed(1),
				);
				trsm_with_scratch(
					a.transpose(),
					triangular,
					Conj::Yes,
					got.as_mut().subrows_mut(0, n),
					Par::Seq,
					MemStack::new(&mut buf),
				);
				assert_eq!(got, want);
			}
		}
	}
}
