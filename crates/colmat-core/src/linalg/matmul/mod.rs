//! The matrix product (P1) on the scalar's default backend: `dst ← α·op(lhs)·op(rhs)` or
//! `dst ← dst + α·op(lhs)·op(rhs)`.
//!
//! Each entry is the entry of the same name in [`colmat_primitives::matmul`], on
//! [`T::default_backend()`](DefaultBackend::default_backend): `NativeBackend` for `f32`, `f64`,
//! `c32` and `c64`. Their documentation holds the contract: allocation, rounding on a team and
//! panics. A caller that wants another backend calls those entries directly.
//!
//! - [`matmul_with_scratch`] takes all its working memory from a [`MemStack`] sized with
//!   [`matmul_scratch`], and allocates nothing else (#34);
//! - [`matmul`] and [`matmul_with_conj`] allocate the driver's own scratch, once per call, and
//!   let the backend find its memory itself.
//!
//! Before #60 these were the only entries, on the provider the scalar named
//! (`ComplexField::Kernels`, #23).

use crate::DefaultBackend;
use colmat_base::mat::{AsMatMut, AsMatRef};
use colmat_base::workspace::ScratchReq;
use colmat_base::{Accum, Conj, Par, ParShape, Shape};
use colmat_primitives::matmul as on;
use colmat_traits::Conjugate;
use dyn_stack::MemStack;

/// The scratch [`matmul_with_scratch`] needs for an `m x n` product of depth `k` on `par`:
/// [`colmat_primitives::matmul::matmul_scratch`] on the default backend.
pub fn matmul_scratch<T: DefaultBackend>(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> ScratchReq {
	on::matmul_scratch(T::default_backend(), m, n, k, par)
}

/// [`colmat_primitives::matmul::matmul_with_scratch`] on the default backend: the product with
/// all working memory taken from `stack`, which must hold
/// [`matmul_scratch::<T>(m, n, k, par.shape())`](matmul_scratch) on the caller-backed route at
/// the degree of `par` ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)).
///
/// # Panics
///
/// When the shapes do not agree (`dst` is `m x n`, `lhs` is `m x k`, `rhs` is `k x n`), or when
/// `stack` cannot hold the scratch; both before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul_with_scratch<T: DefaultBackend, M: Shape, N: Shape, K: Shape>(
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
	stack: &mut MemStack,
) {
	on::matmul_with_scratch(
		T::default_backend(),
		dst,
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

/// [`colmat_primitives::matmul::matmul_with_conj`] on the default backend: the product with the
/// scratch allocated by the call. Code that must not allocate calls [`matmul_with_scratch`]
/// instead.
///
/// # Panics
///
/// When the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul_with_conj<T: DefaultBackend, M: Shape, N: Shape, K: Shape>(
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) {
	on::matmul_with_conj(
		T::default_backend(),
		dst,
		accum,
		lhs,
		conj_lhs,
		rhs,
		conj_rhs,
		alpha,
		par,
	)
}

/// [`colmat_primitives::matmul::matmul`] on the default backend: [`matmul_with_conj`] for
/// operands whose conjugation is in their type (`lhs` and `rhs` may be views of `T` or of its
/// conjugate, `.conjugate()`).
///
/// # Panics
///
/// When the shapes do not agree, before `dst` is written.
///
/// # Example
///
/// ```
/// use colmat_core::linalg::matmul::matmul;
/// use colmat_core::{Accum, Mat, Par, mat};
/// let lhs = mat![[0.0, 2.0], [1.0, 3.0]];
/// let rhs = mat![[4.0, 6.0], [5.0, 7.0]];
/// let mut dst = Mat::<f64>::zeros(2, 2);
/// matmul(&mut dst, Accum::Replace, &lhs, &rhs, 2.5, Par::Seq);
/// assert_eq!(dst, mat![[25.0, 35.0], [47.5, 67.5]]);
/// ```
#[track_caller]
pub fn matmul<
	T: DefaultBackend,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = M, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: T,
	par: Par,
) {
	on::matmul(T::default_backend(), dst, accum, lhs, rhs, alpha, par)
}

#[cfg(test)]
mod tests;
