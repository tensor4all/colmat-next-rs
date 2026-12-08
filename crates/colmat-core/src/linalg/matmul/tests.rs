//! The default entries are the entries of `colmat-primitives` on `NativeBackend`. The product
//! itself is tested in `colmat-kernels` (`native/tests.rs`) and `colmat-primitives`.

use super::*;
use crate::{Mat, NativeBackend, c64};
use colmat_primitives::matmul as on;
use dyn_stack::MemBuffer;

/// Each default entry gives the bits of the same entry on `NativeBackend`, and the scratch query
/// is that backend's, for a `nano-gemm` shape, a packed one, and a matrix-vector product. Under
/// Miri the native plan runs the generic kernels at every size (`native_plan`), so smaller
/// shapes of the same three kinds reach the same code; the matrix-vector product keeps a column
/// of whole SIMD registers, as 64 rows did.
#[test]
fn the_default_entries_run_on_the_native_backend() {
	assert_eq!(
		core::any::TypeId::of::<<f64 as DefaultBackend>::Backend>(),
		core::any::TypeId::of::<NativeBackend>(),
	);
	let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
		&[(4, 4, 4), (9, 7, 11), (16, 1, 9)]
	} else {
		&[(4, 4, 4), (40, 30, 50), (64, 1, 33)]
	};
	for &(m, n, k) in shapes {
		let a = Mat::<c64>::from_fn(m, k, |i, j| {
			c64::new(i as f64 - 0.5 * j as f64, 0.25 * (i + j) as f64)
		});
		let b = Mat::<c64>::from_fn(k, n, |i, j| {
			c64::new(1.0 / (1 + i + j) as f64, i as f64 - j as f64)
		});
		let alpha = c64::new(1.5, -0.5);
		assert_eq!(
			matmul_scratch::<c64>(m, n, k, ParShape::Seq),
			on::matmul_scratch::<c64, _>(
				&NativeBackend,
				m,
				n,
				k,
				ParShape::Seq
			),
		);

		let mut want = Mat::<c64>::zeros(m, n);
		on::matmul(
			&NativeBackend,
			&mut want,
			Accum::Replace,
			&a,
			&b,
			alpha,
			Par::Seq,
		);
		let mut got = Mat::<c64>::zeros(m, n);
		matmul(&mut got, Accum::Replace, &a, &b, alpha, Par::Seq);
		assert_eq!(got, want);

		let mut got = Mat::<c64>::zeros(m, n);
		matmul_with_conj(
			&mut got,
			Accum::Replace,
			&a,
			Conj::No,
			&b,
			Conj::No,
			alpha,
			Par::Seq,
		);
		assert_eq!(got, want);

		let mut buf = MemBuffer::new(
			matmul_scratch::<c64>(m, n, k, ParShape::Seq).caller_backed(1),
		);
		let mut got = Mat::<c64>::zeros(m, n);
		matmul_with_scratch(
			&mut got,
			Accum::Replace,
			&a,
			Conj::No,
			&b,
			Conj::No,
			alpha,
			Par::Seq,
			MemStack::new(&mut buf),
		);
		assert_eq!(got, want);
	}
}
