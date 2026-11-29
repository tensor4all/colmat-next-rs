//! Tests of the matrix product against a reference of this crate (#23, answer (4): no
//! BLAS-derived tests).
//!
//! The reference sums the products of each element in `f64`. The product is held to
//! `|got - ref| <= (k + 2) * eps(T) * |alpha| * sum_p |a_ip| |b_pj| + eps(T) * (|dst_ij| +
//! |ref|)`: the standard bound of a sum of `k` products in any order (Higham, *Accuracy and
//! Stability of Numerical Algorithms*, 2nd ed., §3.1), one rounding for `alpha`, one for the
//! addition to `dst` and one for the result. For `f32` and `c32` the reference's own error
//! (`f32` products are exact in `f64`; at most `k * 2^-53` relative to the sum of magnitudes) is
//! far below that bound. For `f64` and `c64` the reference rounds like the product, so the bound
//! is doubled. A complex product rounds each component of each multiplication, which the bound
//! covers by a further factor of two.
//!
//! Moved from `colmat-core`'s `linalg/matmul/tests.rs` in #60 (step 2): the products run through
//! the driver of `colmat-primitives` on [`NativeBackend`] (the entries below), and the generic
//! backend is reached directly ([`generic::gemm_generic`]).

use super::*;
use crate::mat::{AsMatMut, AsMatRef};
use crate::test_support::{Strided, layouts};
use crate::{Mat, Shape};
use colmat_primitives::matmul as on;
use colmat_primitives::{GemmCall, GenericBackend};
use colmat_traits::{Complex, Conjugate};
use dyn_stack::MemBuffer;

/// The entries of the driver on the tests' backend ([`TestScalar::BACKEND`]: [`NativeBackend`]).
fn matmul_scratch<T: TestScalar>(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> StackReq {
	on::matmul_scratch(&T::BACKEND, m, n, k, par)
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn matmul_with_scratch<T: TestScalar, M: Shape, N: Shape, K: Shape>(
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
		&T::BACKEND,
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

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn matmul_with_conj<T: TestScalar, M: Shape, N: Shape, K: Shape>(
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
		&T::BACKEND,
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

#[track_caller]
fn matmul<
	T: TestScalar,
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
	on::matmul(&T::BACKEND, dst, accum, lhs, rhs, alpha, par)
}

/// The generic backend's pieces the tests reach directly.
mod generic {
	use super::*;
	pub(super) use colmat_primitives::generic::depth_split;
	#[cfg(all(feature = "threadteam", not(miri)))]
	pub(super) use colmat_primitives::split::split_tiles;

	/// The generic packed product on `par`, planned for `par`'s shape: [`GenericBackend`]'s
	/// plan, run without the driver's vector paths. What the tests call to reach the generic
	/// packed product with a native type.
	#[allow(clippy::too_many_arguments)]
	pub(super) fn gemm_generic<T: ComplexField>(
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
	) {
		let (m, n) = dst.shape();
		let plan = Backend::<T>::gemm_plan(
			&GenericBackend,
			GemmCall::new(m, n, lhs.ncols()),
			par.shape(),
		);
		colmat_primitives::generic::run_generic(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
		)
	}
}

/// A small deterministic generator (SplitMix64), so the tests need no dependency.
struct Rng(u64);
impl Rng {
	fn next(&mut self) -> f64 {
		self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		z ^= z >> 31;
		(z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
	}
}

/// What the tests need of a scalar: a value from two `f64`, its two components as `f64`, and
/// the precision of the type.
trait TestScalar: Native + PartialEq + core::fmt::Debug + Send + Sync {
	/// The backend the products run on: [`NativeBackend`].
	type B: Backend<Self, GemmPlan = GemmPlan>;
	const BACKEND: Self::B;
	const EPS: f64;
	fn new(re: f64, im: f64) -> Self;
	fn parts(self) -> (f64, f64);
}
impl TestScalar for f64 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
	const EPS: f64 = f64::EPSILON;
	fn new(re: f64, _: f64) -> Self {
		re
	}
	fn parts(self) -> (f64, f64) {
		(self, 0.0)
	}
}
impl TestScalar for f32 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
	const EPS: f64 = f32::EPSILON as f64;
	fn new(re: f64, _: f64) -> Self {
		re as f32
	}
	fn parts(self) -> (f64, f64) {
		(self as f64, 0.0)
	}
}
impl TestScalar for c64 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
	const EPS: f64 = f64::EPSILON;
	fn new(re: f64, im: f64) -> Self {
		Complex::new(re, im)
	}
	fn parts(self) -> (f64, f64) {
		(self.re, self.im)
	}
}
impl TestScalar for c32 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
	const EPS: f64 = f32::EPSILON as f64;
	fn new(re: f64, im: f64) -> Self {
		Complex::new(re as f32, im as f32)
	}
	fn parts(self) -> (f64, f64) {
		(self.re as f64, self.im as f64)
	}
}

type C = (f64, f64);
fn mul((a, b): C, (c, d): C) -> C {
	(a * c - b * d, a * d + b * c)
}
fn conj_if((a, b): C, conj: Conj) -> C {
	if conj.is_conj() { (a, -b) } else { (a, b) }
}
fn abs((a, b): C) -> f64 {
	a.hypot(b)
}

/// The reference value and the error bound of element `(i, j)`.
#[allow(clippy::too_many_arguments)]
fn reference<T: TestScalar>(
	dst0: T,
	accum: Accum,
	lhs: impl Fn(usize) -> T,
	conj_lhs: Conj,
	rhs: impl Fn(usize) -> T,
	conj_rhs: Conj,
	alpha: T,
	k: usize,
) -> (C, f64) {
	let mut acc = (0.0, 0.0);
	let mut mag = 0.0;
	for p in 0..k {
		let (a, b) = (
			conj_if(lhs(p).parts(), conj_lhs),
			conj_if(rhs(p).parts(), conj_rhs),
		);
		let ab = mul(a, b);
		acc = (acc.0 + ab.0, acc.1 + ab.1);
		mag += abs(a) * abs(b);
	}
	let mut out = mul(alpha.parts(), acc);
	let mut bound = (k as f64 + 2.0) * T::EPS * abs(alpha.parts()) * mag;
	if accum == Accum::Add {
		let d = dst0.parts();
		out = (out.0 + d.0, out.1 + d.1);
		bound += T::EPS * abs(d);
	}
	bound += T::EPS * abs(out);
	if T::EPS == f64::EPSILON {
		bound *= 2.0;
	}
	if !T::IS_REAL {
		bound *= 2.0;
	}
	(out, bound)
}

/// Which kernels compute the product: the native backend (`matmul_with_scratch`), or
/// [`generic::gemm_generic`] called directly. Without the second the generic packed product,
/// the one [`GenericBackend`] runs, runs on the native types only under Miri, where the native
/// backend falls back to it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
	Own,
	Generic,
}

/// Runs `dst ← [dst +] alpha * op(lhs) * op(rhs)` on strided buffers of the given layouts and
/// checks every element against the reference, the padding of all three buffers, and, for
/// `Replace`, that `dst` was not read (it starts as NaN).
#[allow(clippy::too_many_arguments)]
fn check<T: TestScalar>(
	kernel: Kernel,
	rng: &mut Rng,
	(m, n, k): (usize, usize, usize),
	(ld, ll, lr): ((isize, isize), (isize, isize), (isize, isize)),
	accum: Accum,
	conj_lhs: Conj,
	conj_rhs: Conj,
	par: Par,
) {
	let pad = T::new(7.25, -3.5);
	let mut v = || T::new(rng.next(), rng.next());
	let lhs_vals: Vec<T> = (0..m * k).map(|_| v()).collect();
	let rhs_vals: Vec<T> = (0..k * n).map(|_| v()).collect();
	let dst_vals: Vec<T> = (0..m * n)
		.map(|_| {
			if accum == Accum::Replace {
				T::new(f64::NAN, f64::NAN)
			} else {
				v()
			}
		})
		.collect();
	let alpha = v();
	let lhs = Strided::new(m, k, ll, pad, |i, p| lhs_vals[i + m * p]);
	let rhs = Strided::new(k, n, lr, pad, |p, j| rhs_vals[p + k * j]);
	let mut dst = Strided::new(m, n, ld, pad, |i, j| dst_vals[i + m * j]);
	match kernel {
		Kernel::Own => {
			let mut stack_buf =
				MemBuffer::new(matmul_scratch::<T>(m, n, k, par.shape()));
			matmul_with_scratch(
				dst.view_mut(),
				accum,
				lhs.view(),
				conj_lhs,
				rhs.view(),
				conj_rhs,
				alpha,
				par,
				MemStack::new(&mut stack_buf),
			);
		},
		Kernel::Generic => generic::gemm_generic(
			dst.view_mut(),
			accum,
			lhs.view(),
			conj_lhs,
			rhs.view(),
			conj_rhs,
			&alpha,
			par,
		),
	}
	let ctx = format!(
		"{kernel:?} {} {m}x{n}x{k} {ld:?} {ll:?} {lr:?} {accum:?} {conj_lhs:?} {conj_rhs:?}",
		core::any::type_name::<T>()
	);
	for j in 0..n {
		for i in 0..m {
			let (want, bound) = reference(
				dst_vals[i + m * j],
				accum,
				|p| lhs_vals[i + m * p],
				conj_lhs,
				|p| rhs_vals[p + k * j],
				conj_rhs,
				alpha,
				k,
			);
			let got = dst.get(i, j).parts();
			let err = abs((got.0 - want.0, got.1 - want.1));
			assert!(
				err <= bound,
				"{ctx}: ({i}, {j}) got {got:?}, want {want:?}, err {err:e} > {bound:e}"
			);
		}
	}
	dst.assert_padding_untouched(&ctx);
	lhs.assert_padding_untouched(&ctx);
	rhs.assert_padding_untouched(&ctx);
}

/// Shapes that reach every path of the driver and the kernels: empty, depth 0, the vector and
/// rank-one cases, tiles smaller and larger than a micro-kernel, and depths past one block.
fn shapes() -> Vec<(usize, usize, usize)> {
	let mut s = vec![
		(0, 3, 2),
		(3, 0, 2),
		(3, 2, 0),
		(1, 1, 1),
		(1, 7, 5),
		(7, 1, 5),
		(5, 6, 1),
		(2, 2, 2),
		(17, 9, 13),
		(3, 40, 7),
	];
	if !cfg!(miri) {
		s.extend([(33, 5, 300), (9, 9, 260), (70, 3, 3)]);
	}
	s
}

/// Every layout of `dst`, `lhs` and `rhs` (one in three triples; one in nine for
/// [`Kernel::Generic`], which reaches the same lines and is run only for them), each conjugation
/// and both accumulation modes. Under Miri, which runs these about a thousand times slower, each layout
/// of each operand appears once (16 triples per shape) with one of the eight modes, so the
/// unsafe loads and stores of every layout are still checked within the scheduled Miri jobs' limit (#21).
fn exhaustive<T: TestScalar>(kernel: Kernel) {
	let mut rng = Rng(0x5eed);
	let every = if kernel == Kernel::Generic { 9 } else { 3 };
	let modes = |t: usize| {
		let accum = if t & 1 == 0 {
			Accum::Replace
		} else {
			Accum::Add
		};
		let conj = |b: usize| if b == 0 { Conj::No } else { Conj::Yes };
		(accum, conj((t >> 1) & 1), conj((t >> 2) & 1))
	};
	for (m, n, k) in shapes() {
		// The driver handles depth 0 itself and never passes it to a hook (`kernels`), and
		// `gemm_generic` leaves `dst` as it was there.
		if kernel == Kernel::Generic && k == 0 {
			continue;
		}
		let (ds, ls, rs) = (layouts(m, n), layouts(m, k), layouts(k, n));
		if cfg!(miri) {
			for t in 0..ds.len() {
				let (accum, conj_lhs, conj_rhs) = modes(t);
				let lay =
					(ds[t], ls[(5 * t) % ls.len()], rs[(11 * t) % rs.len()]);
				check::<T>(
					kernel,
					&mut rng,
					(m, n, k),
					lay,
					accum,
					conj_lhs,
					conj_rhs,
					Par::Seq,
				);
			}
			continue;
		}
		let mut idx = 0usize;
		for ld in &ds {
			for ll in &ls {
				for lr in &rs {
					idx += 1;
					if !idx.is_multiple_of(every) {
						continue;
					}
					for t in 0..8 {
						let (accum, conj_lhs, conj_rhs) = modes(t);
						check::<T>(
							kernel,
							&mut rng,
							(m, n, k),
							(*ld, *ll, *lr),
							accum,
							conj_lhs,
							conj_rhs,
							Par::Seq,
						);
					}
				}
			}
		}
	}
}

#[test]
fn matmul_matches_the_reference_f64() {
	exhaustive::<f64>(Kernel::Own);
}
#[test]
// The same kernels as `f64`/`c64` at another lane count, which `utils::simd`'s walk test covers
// under Miri; skipped there to keep the scheduled Miri jobs within their limit (#21).
#[cfg_attr(
	miri,
	ignore = "covered by the f64/c64 cases and the simd walk test under Miri"
)]
fn matmul_matches_the_reference_f32() {
	exhaustive::<f32>(Kernel::Own);
}
#[test]
fn matmul_matches_the_reference_c64() {
	exhaustive::<c64>(Kernel::Own);
}
#[test]
// The same kernels as `f64`/`c64` at another lane count, which `utils::simd`'s walk test covers
// under Miri; skipped there to keep the scheduled Miri jobs within their limit (#21).
#[cfg_attr(
	miri,
	ignore = "covered by the f64/c64 cases and the simd walk test under Miri"
)]
fn matmul_matches_the_reference_c32() {
	exhaustive::<c32>(Kernel::Own);
}

// The generic kernels on the native types, whose SIMD registers they then use: the product of
// a scalar on `GenericBackend`. They are skipped under Miri because they would repeat
// work done there: `native_plan` plans the generic path for every native type under `cfg(miri)`
// (`native.rs`), so `matmul_matches_the_reference_f64` and `_c64` above already take the
// generic path in the weekly Miri jobs (`heavy-tests.yml`, Stacked and Tree Borrows). Miri runs
// it on one thread only: the team tests are `not(miri)`, since threadteam's pool calls foreign
// functions Miri does not support. This holds for the native kernels' team path too.
#[test]
#[cfg_attr(
	miri,
	ignore = "the native tests above take these kernels under Miri"
)]
fn generic_matmul_matches_the_reference_f64() {
	exhaustive::<f64>(Kernel::Generic);
}
#[test]
#[cfg_attr(
	miri,
	ignore = "the native tests above take these kernels under Miri"
)]
fn generic_matmul_matches_the_reference_f32() {
	exhaustive::<f32>(Kernel::Generic);
}
#[test]
#[cfg_attr(
	miri,
	ignore = "the native tests above take these kernels under Miri"
)]
fn generic_matmul_matches_the_reference_c64() {
	exhaustive::<c64>(Kernel::Generic);
}
#[test]
#[cfg_attr(
	miri,
	ignore = "the native tests above take these kernels under Miri"
)]
fn generic_matmul_matches_the_reference_c32() {
	exhaustive::<c32>(Kernel::Generic);
}

/// The convenience entries agree with [`matmul_with_scratch`], and `matmul` reads the
/// conjugation from the operand type.
#[test]
fn entries_agree() {
	let mut rng = Rng(7);
	let a = Mat::<c64>::from_fn(6, 4, |_, _| c64::new(rng.next(), rng.next()));
	let b = Mat::<c64>::from_fn(4, 5, |_, _| c64::new(rng.next(), rng.next()));
	let alpha = c64::new(0.5, -1.25);
	let mut want = Mat::<c64>::zeros(6, 5);
	let mut buf = MemBuffer::new(matmul_scratch::<c64>(6, 5, 4, ParShape::Seq));
	matmul_with_scratch(
		&mut want,
		Accum::Replace,
		&a,
		Conj::Yes,
		&b,
		Conj::No,
		alpha,
		Par::Seq,
		MemStack::new(&mut buf),
	);
	let mut got = Mat::<c64>::zeros(6, 5);
	matmul_with_conj(
		&mut got,
		Accum::Replace,
		&a,
		Conj::Yes,
		&b,
		Conj::No,
		alpha,
		Par::Seq,
	);
	assert_eq!(got, want);
	let mut got = Mat::<c64>::zeros(6, 5);
	matmul(&mut got, Accum::Replace, a.conjugate(), &b, alpha, Par::Seq);
	assert_eq!(got, want);
}

#[test]
#[should_panic]
fn mismatched_shapes_panic() {
	let a = Mat::<f64>::zeros(3, 4);
	let b = Mat::<f64>::zeros(5, 2);
	let mut c = Mat::<f64>::zeros(3, 2);
	matmul(&mut c, Accum::Replace, &a, &b, 1.0, Par::Seq);
}

/// The shapes of the team tests for `T`: gemm (both splits), matrix-vector (both layouts) and
/// rank-one shapes large enough to pay for a team; `257 x 3 x 513` and `130 x 130 x 1024`, whose
/// tiles of at most `64 x 64` `t4a-gemm` blocked differently from the whole product until
/// tensor4all/t4a-gemm#25 (#45); and shapes whose whole product passes `t4a-gemm`'s SME gate
/// (`gemm_common::sme_thresholds`) while its tiles on a team may not (#53), which only an SME
/// host (an Apple M4 or later) tells apart.
#[cfg(all(feature = "threadteam", not(miri)))]
fn team_shapes<T: TestScalar>() -> Vec<(usize, usize, usize)> {
	let mut s = vec![
		(256, 256, 256),
		(256, 3, 256),
		(4096, 1, 512),
		(1, 2048, 2048),
		(2048, 2048, 1),
		(257, 3, 513),
		(130, 130, 1024),
	];
	// `f64`/`c64` take SME from `m * n >= 2048` and `m * n * k >= 131072`; `f32` from four
	// times that work. A team of two halves `m * n` below the gate.
	s.extend(match core::mem::size_of::<T>() {
		4 => &[(64, 64, 64), (64, 64, 128)][..],
		_ => &[(16, 128, 128), (32, 64, 64)][..],
	});
	s
}

/// `dst := 1.5 * lhs * rhs` on `par`: through [`matmul`] (the kernels' thread-locals,
/// `Backend::gemm_run_alloc`) or, when `stacked`, through [`matmul_with_scratch`] (the packing
/// memory from the stack, `Backend::gemm_run`). Returns the result and whether the team path ran.
#[cfg(all(feature = "threadteam", not(miri)))]
fn team_product<T: TestScalar>(
	a: &Mat<T>,
	b: &Mat<T>,
	width: usize,
	stacked: bool,
) -> (Mat<T>, bool) {
	use crate::utils::team::{stats, with_team};
	let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
	let alpha = T::new(1.5, -0.25);
	let mut dst = Mat::<T>::zeros(m, n);
	let mut go = |par: Par<'_>| {
		if stacked {
			let mut buf =
				MemBuffer::new(matmul_scratch::<T>(m, n, k, par.shape()));
			matmul_with_scratch(
				&mut dst,
				Accum::Replace,
				a,
				Conj::No,
				b,
				Conj::No,
				alpha,
				par,
				MemStack::new(&mut buf),
			);
		} else {
			matmul(&mut dst, Accum::Replace, a, b, alpha, par);
		}
	};
	let ran = if width == 1 {
		go(Par::Seq);
		false
	} else {
		with_team(width, |par| {
			stats::enable(true);
			let _ = stats::take();
			go(par);
			stats::enable(false);
			let s = stats::take();
			s.run.iter().skip(2).sum::<usize>()
				+ s.split.iter().skip(2).sum::<usize>()
				> 0
		})
	};
	(dst, ran)
}

/// Run-to-run reproducibility, the guarantee of [`matmul_with_scratch`], "Rounding on a team"
/// (#53): two calls with the same shape and the same width, `Par::Seq` or a team of 2 to 8,
/// give the same bits, through either entry. Whether the cost model puts a shape on a team
/// depends on the host and the type. For `f64` (`require_team`) every shape must take the team
/// path at some width, as on CI and on an Apple M1 Pro. For the other types a shape that stays
/// on one thread at every width is reported on stdout: on an M1 Pro, `f32` `256 x 3 x 256`.
#[cfg(all(feature = "threadteam", not(miri)))]
fn team_result_is_reproducible_per_width<T: TestScalar>(
	name: &str,
	require_team: bool,
) {
	let mut rng = Rng(11);
	for (m, n, k) in team_shapes::<T>() {
		let a = Mat::<T>::from_fn(m, k, |_, _| T::new(rng.next(), rng.next()));
		let b = Mat::<T>::from_fn(k, n, |_, _| T::new(rng.next(), rng.next()));
		let mut on_a_team = false;
		for width in 1..=8 {
			for stacked in [false, true] {
				let (first, ran) = team_product(&a, &b, width, stacked);
				let (again, _) = team_product(&a, &b, width, stacked);
				on_a_team |= ran;
				assert!(
					first == again,
					"{name} {m}x{n}x{k} width {width} stacked {stacked}: the result changed \
					 between calls"
				);
			}
		}
		if require_team {
			assert!(
				on_a_team,
				"{name} {m}x{n}x{k}: the team path did not run at any width"
			);
		} else if !on_a_team {
			println!(
				"{name} {m}x{n}x{k}: stays on one thread at widths 2-8 on this host"
			);
		}
	}
}

/// Across widths only the error bound is guaranteed (#53): `Par::Seq` and every team of 2 to 8,
/// through either entry, are each within the reference bound of every element, so any two of
/// them agree within twice that bound. Prints how many elements of a team result differ from
/// `Par::Seq` and the largest difference relative to the bound, which an SME host reports (#53).
#[cfg(all(feature = "threadteam", not(miri)))]
fn team_result_is_within_the_bound_of_seq<T: TestScalar>(name: &str) {
	let mut rng = Rng(17);
	let alpha = T::new(1.5, -0.25);
	for (m, n, k) in team_shapes::<T>() {
		let a = Mat::<T>::from_fn(m, k, |_, _| T::new(rng.next(), rng.next()));
		let b = Mat::<T>::from_fn(k, n, |_, _| T::new(rng.next(), rng.next()));
		let want: Vec<(C, f64)> = (0..n)
			.flat_map(|j| (0..m).map(move |i| (i, j)))
			.map(|(i, j)| {
				reference(
					T::new(0.0, 0.0),
					Accum::Replace,
					|p| a[(i, p)],
					Conj::No,
					|p| b[(p, j)],
					Conj::No,
					alpha,
					k,
				)
			})
			.collect();
		let (seq, _) = team_product(&a, &b, 1, false);
		for width in 1..=8 {
			for stacked in [false, true] {
				let (got, _) = team_product(&a, &b, width, stacked);
				let (mut differ, mut worst) = (0usize, 0.0f64);
				for j in 0..n {
					for i in 0..m {
						let ((w, bound), g) =
							(want[i + m * j], got[(i, j)].parts());
						let err = abs((g.0 - w.0, g.1 - w.1));
						assert!(
							err <= bound,
							"{name} {m}x{n}x{k} width {width} stacked {stacked} ({i}, {j}): \
							 {err} > {bound}"
						);
						if got[(i, j)] != seq[(i, j)] {
							let s = seq[(i, j)].parts();
							differ += 1;
							worst =
								worst.max(abs((g.0 - s.0, g.1 - s.1)) / bound);
						}
					}
				}
				if differ > 0 {
					println!(
						"{name} {m}x{n}x{k} width {width} stacked {stacked}: {differ} of {} \
						 elements differ from Par::Seq, at most {worst:.3} of the bound",
						m * n
					);
				}
			}
		}
	}
}

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_reproducible_per_width_f64() {
	team_result_is_reproducible_per_width::<f64>("f64", true);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_reproducible_per_width_f32() {
	team_result_is_reproducible_per_width::<f32>("f32", false);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_reproducible_per_width_c64() {
	team_result_is_reproducible_per_width::<c64>("c64", false);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_within_the_bound_of_seq_f64() {
	team_result_is_within_the_bound_of_seq::<f64>("f64");
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_within_the_bound_of_seq_f32() {
	team_result_is_within_the_bound_of_seq::<f32>("f32");
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_result_is_within_the_bound_of_seq_c64() {
	team_result_is_within_the_bound_of_seq::<c64>("c64");
}

/// [`generic::gemm_generic`] on a team splits the output as the native product does, and its
/// kernel does not depend on the tile's shape, so today its result is bitwise that of
/// `Par::Seq`, and the parallel path did run. This is more than the contract promises (#53):
/// a later kernel choice per tile in the generic path may replace it with the two tests above.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn generic_team_result_is_bitwise_seq() {
	use crate::utils::team::{stats, with_team};
	let mut rng = Rng(13);
	// both splits of the grid, a depth past one block, and tiles that are not whole micro-kernels
	for &(m, n, k) in
		&[(192usize, 160usize, 96usize), (300, 7, 70), (5, 260, 33)]
	{
		let a =
			Mat::<c64>::from_fn(m, k, |_, _| c64::new(rng.next(), rng.next()));
		let b =
			Mat::<c64>::from_fn(k, n, |_, _| c64::new(rng.next(), rng.next()));
		let d =
			Mat::<c64>::from_fn(m, n, |_, _| c64::new(rng.next(), rng.next()));
		let alpha = c64::new(0.75, -1.25);
		let run = |dst: &mut Mat<c64>, par: Par| {
			generic::gemm_generic(
				dst.as_mut(),
				Accum::Add,
				a.as_ref(),
				Conj::Yes,
				b.as_ref(),
				Conj::No,
				&alpha,
				par,
			)
		};
		let mut seq = d.clone();
		run(&mut seq, Par::Seq);
		let mut team = d.clone();
		let ran = with_team(4, |par| {
			stats::enable(true);
			let _ = stats::take();
			run(&mut team, par);
			stats::enable(false);
			let s = stats::take();
			s.run.iter().skip(2).sum::<usize>()
				+ s.split.iter().skip(2).sum::<usize>()
		});
		assert!(ran > 0, "{m}x{n}x{k}: the team path did not run");
		assert!(team == seq, "{m}x{n}x{k}: team result differs from Seq");
	}
}

/// The shapes of the depth split of the column-major matrix-vector product for `T`: an
/// `m x 1` product of depth `k` (`rhs_row_major` false) or a `1 x m` product whose `rhs` is
/// row-major (true), which the driver computes transposed. Larger than 8 MiB, and with columns
/// of 512 bytes.
#[cfg(all(feature = "threadteam", not(miri)))]
fn depth_split_shapes<T>() -> [(usize, usize, bool); 3] {
	let short = 512 / core::mem::size_of::<T>();
	[
		(2100, 1024, false),
		(short, 8193, false),
		(2100, 1024, true),
	]
}

/// Above the size of `generic::depth_split`, a team splits the depth of the column-major
/// matrix-vector product, so its result rounds differently from `Par::Seq`. It is held to the
/// reference bound, for both accumulations and every conjugation, and runs the team path.
#[cfg(all(feature = "threadteam", not(miri)))]
fn team_matvec_depth_split<T: TestScalar>() {
	use crate::utils::team::{stats, with_team};
	let mut rng = Rng(23);
	for (m, k, rhs_row_major) in depth_split_shapes::<T>() {
		assert!(
			generic::depth_split::<T>(m, k),
			"{m}x{k} is below the split"
		);
		let a = Mat::<T>::from_fn(m, k, |_, _| T::new(rng.next(), rng.next()));
		let x = Mat::<T>::from_fn(k, 1, |_, _| T::new(rng.next(), rng.next()));
		let xt = Mat::<T>::from_fn(1, k, |_, j| x[(j, 0)]);
		let d0 = Mat::<T>::from_fn(m, 1, |_, _| T::new(rng.next(), rng.next()));
		let alpha = T::new(0.75, -0.5);
		for width in [2, 3, 4] {
			for accum in [Accum::Replace, Accum::Add] {
				for (conj_lhs, conj_rhs) in [
					(Conj::No, Conj::No),
					(Conj::Yes, Conj::No),
					(Conj::No, Conj::Yes),
				] {
					let mut d = d0.clone();
					let mut dt = Mat::<T>::from_fn(1, m, |_, i| d0[(i, 0)]);
					let ran = with_team(width, |par| {
						let mut buf =
							dyn_stack::MemBuffer::new(if rhs_row_major {
								matmul_scratch::<T>(1, m, k, par.shape())
							} else {
								matmul_scratch::<T>(m, 1, k, par.shape())
							});
						stats::enable(true);
						let _ = stats::take();
						if rhs_row_major {
							// `dt = x^T * a^T`, with `a^T` row-major
							matmul_with_scratch(
								&mut dt,
								accum,
								&xt,
								conj_rhs,
								a.transpose(),
								conj_lhs,
								alpha,
								par,
								MemStack::new(&mut buf),
							);
						} else {
							matmul_with_scratch(
								&mut d,
								accum,
								&a,
								conj_lhs,
								&x,
								conj_rhs,
								alpha,
								par,
								MemStack::new(&mut buf),
							);
						}
						stats::enable(false);
						let s = stats::take();
						s.run.iter().skip(2).sum::<usize>()
							+ s.split.iter().skip(2).sum::<usize>()
					});
					assert!(
						ran > 0,
						"{m}x{k} on {width}: the team path did not run"
					);
					for i in 0..m {
						let got =
							if rhs_row_major { dt[(0, i)] } else { d[(i, 0)] };
						let (want, bound) = reference(
							d0[(i, 0)],
							accum,
							|p| a[(i, p)],
							conj_lhs,
							|p| x[(p, 0)],
							conj_rhs,
							alpha,
							k,
						);
						let (g, w) = (got.parts(), want);
						let err = abs((g.0 - w.0, g.1 - w.1));
						assert!(
							err <= bound,
							"{m}x{k} on {width} {accum:?} {conj_lhs:?} {conj_rhs:?} row {i}: \
							 {err} > {bound}"
						);
					}
				}
			}
		}
	}
}

/// The depth split is the same on every call of the same width: the partition of the depth and
/// the order in which the partial sums are added depend on the shape and the width only.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_matvec_depth_split_is_deterministic_per_width() {
	use crate::utils::team::with_team;
	let mut rng = Rng(29);
	let (m, k) = (2100, 1024);
	let a = Mat::<f64>::from_fn(m, k, |_, _| rng.next());
	let x = Mat::<f64>::from_fn(k, 1, |_, _| rng.next());
	for width in [2, 3, 4] {
		let run = || {
			let mut d = Mat::<f64>::zeros(m, 1);
			with_team(width, |par| {
				matmul(&mut d, Accum::Replace, &a, &x, 1.5, par)
			});
			d
		};
		let first = run();
		for _ in 0..3 {
			assert!(run() == first, "width {width}: the result changed");
		}
	}
}

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_matvec_depth_split_f64() {
	team_matvec_depth_split::<f64>();
}

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_matvec_depth_split_f32() {
	team_matvec_depth_split::<f32>();
}

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_matvec_depth_split_c64() {
	team_matvec_depth_split::<c64>();
}

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn team_matvec_depth_split_c32() {
	team_matvec_depth_split::<c32>();
}

/// The rule of the depth split, on the shapes it was measured at (#28).
#[test]
fn depth_split_rule() {
	use generic::depth_split;
	// shallow: always the rows
	assert!(!depth_split::<f64>(16384, 256));
	assert!(!depth_split::<f32>(64, 1023));
	// cache resident with long columns: the rows
	assert!(!depth_split::<f64>(256, 4096));
	assert!(!depth_split::<f64>(1024, 1024));
	assert!(!depth_split::<c32>(1024, 1024));
	// larger than 8 MiB
	assert!(depth_split::<f64>(1024, 1025));
	assert!(depth_split::<f32>(1024, 4096));
	assert!(depth_split::<c64>(256, 4096 + 1));
	// columns of at most 512 bytes
	assert!(depth_split::<f64>(64, 1024));
	assert!(depth_split::<c64>(32, 1024));
	assert!(!depth_split::<c64>(33, 1024));
}

// ---------------------------------------------------------------------------------------------
// Plans (#59)

/// The shapes of the full plan test for `T`: the team shapes, both sides of `nano-gemm`'s range
/// (`16^3` multiply-adds), and small, thin and odd shapes on either path.
#[cfg(all(feature = "threadteam", not(miri)))]
fn plan_shapes<T: TestScalar>() -> Vec<(usize, usize, usize)> {
	let mut s = team_shapes::<T>();
	s.extend([
		(16, 16, 16),
		(17, 16, 16),
		(3, 5, 7),
		(64, 64, 64),
		(1000, 8, 8),
		(8, 1000, 8),
		(100, 100, 100),
		(33, 257, 65),
	]);
	s
}

/// The hook as `main` ran it before #59 ([`main_path`](super::main_path)) and the planned backend give the
/// same bits for every plan shape, at `Par::Seq` and on teams of 2 to 8, through both entries
/// (`run` with the packing memory from the stack, `run_alloc` with the kernels' own), for the
/// native provider and for the generic one. The plan's width is the width `main` decided at run
/// time from the `Par`, and its scratch is never larger than `main`'s, which covered every
/// width.
///
/// The full sweep (`heavy_planned_product_is_mains_*`, every plan shape at widths 1 to 8) runs
/// nightly: on the 4-vCPU `ubuntu-latest` runner it took most of the test job's five minutes,
/// x86-64 asking about twice its L3 size of scratch per tile. Each pull request runs a few
/// shapes at widths 1, 2 and 4 (`planned_product_is_mains_*`).
#[cfg(all(feature = "threadteam", not(miri)))]
fn planned_product_is_mains<T: TestScalar>(
	name: &str,
	shapes: &[(usize, usize, usize)],
	widths: &[usize],
) {
	use super::main_path;
	use crate::utils::team::with_team;
	let mut rng = Rng(19);
	let alpha = T::new(1.5, -0.25);
	for &(m, n, k) in shapes {
		let a = Mat::<T>::from_fn(m, k, |_, _| T::new(rng.next(), rng.next()));
		let b = Mat::<T>::from_fn(k, n, |_, _| T::new(rng.next(), rng.next()));
		let d = Mat::<T>::from_fn(m, n, |_, _| T::new(rng.next(), rng.next()));
		let call = GemmCall::new(m, n, k);
		for &width in widths {
			with_team(width, |mut par| {
				let shape = par.shape();
				let ctx = format!("{name} {m}x{n}x{k} width {width}");
				let plan = T::BACKEND.gemm_plan(call, shape);
				// the width `main` took at run time, from the `Par` itself
				let macs = (m * n * k) as f64;
				let serial = crate::utils::cost::serial_time(
					m * n * k,
					crate::utils::cost::rate::gemm_mac().of::<T>(),
				);
				let mains = crate::utils::cost::par_width_time(&par, serial, 1);
				let (rh, cw, nrow, ncol) = generic::split_tiles(m, n, mains);
				if plan.path() == GemmPath::NanoGemm {
					assert_eq!(plan.width(), 1, "{ctx}");
					assert!(macs <= 4096.0, "{ctx}");
				} else {
					assert_eq!(plan.grid(), (nrow, ncol), "{ctx}");
					assert_eq!(plan.tile(), (rh, cw), "{ctx}");
					let w = if nrow * ncol == 1 { 1 } else { mains };
					assert_eq!(plan.width(), w, "{ctx}");
				}
				let ours = T::BACKEND.gemm_scratch(&plan);
				let theirs = main_path::native_scratch::<T>(m, n, k, shape);
				assert!(
					ours.size_bytes() <= theirs.size_bytes(),
					"{ctx}: scratch {} > main's {}",
					ours.size_bytes(),
					theirs.size_bytes()
				);
				for stacked in [false, true] {
					let mut planned = d.clone();
					let mut mains = d.clone();
					let mut buf = MemBuffer::new(theirs.or(ours));
					if stacked {
						T::BACKEND.gemm_run(
							&plan,
							planned.as_mut().as_dyn_stride_mut(),
							Accum::Add,
							a.as_ref().as_dyn_stride(),
							Conj::No,
							b.as_ref().as_dyn_stride(),
							Conj::Yes,
							&alpha,
							par.reborrow(),
							MemStack::new(&mut buf),
						);
					} else {
						T::BACKEND.gemm_run_alloc(
							&plan,
							planned.as_mut().as_dyn_stride_mut(),
							Accum::Add,
							a.as_ref().as_dyn_stride(),
							Conj::No,
							b.as_ref().as_dyn_stride(),
							Conj::Yes,
							&alpha,
							par.reborrow(),
						);
					}
					main_path::native_gemm(
						mains.as_mut().as_dyn_stride_mut(),
						Accum::Add,
						a.as_ref().as_dyn_stride(),
						Conj::No,
						b.as_ref().as_dyn_stride(),
						Conj::Yes,
						&alpha,
						par.reborrow(),
						stacked.then(|| MemStack::new(&mut buf)),
					);
					assert!(
						planned == mains,
						"{ctx} stacked {stacked}: differs from main"
					);
				}
				// the generic backend
				let gplan =
					Backend::<T>::gemm_plan(&GenericBackend, call, shape);
				let mut planned = d.clone();
				let mut mains = d.clone();
				Backend::<T>::gemm_run(
					&GenericBackend,
					&gplan,
					planned.as_mut().as_dyn_stride_mut(),
					Accum::Add,
					a.as_ref().as_dyn_stride(),
					Conj::Yes,
					b.as_ref().as_dyn_stride(),
					Conj::No,
					&alpha,
					par.reborrow(),
					MemStack::new(&mut []),
				);
				main_path::generic_gemm(
					mains.as_mut().as_dyn_stride_mut(),
					Accum::Add,
					a.as_ref().as_dyn_stride(),
					Conj::Yes,
					b.as_ref().as_dyn_stride(),
					Conj::No,
					&alpha,
					par.reborrow(),
				);
				assert!(planned == mains, "{ctx} generic: differs from main");
			});
		}
	}
}

/// The shapes of the plan test of every pull request: both sides of `nano-gemm`'s range, a
/// packed product that a team splits both ways, and a thin one.
#[cfg(all(feature = "threadteam", not(miri)))]
const PR_PLAN_SHAPES: [(usize, usize, usize); 4] =
	[(16, 16, 16), (17, 16, 16), (256, 256, 256), (257, 3, 513)];

#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn planned_product_is_mains_f64() {
	planned_product_is_mains::<f64>("f64", &PR_PLAN_SHAPES, &[1, 2, 4]);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn planned_product_is_mains_f32() {
	planned_product_is_mains::<f32>("f32", &PR_PLAN_SHAPES, &[1, 2, 4]);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn planned_product_is_mains_c64() {
	planned_product_is_mains::<c64>("c64", &PR_PLAN_SHAPES, &[1, 2, 4]);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn planned_product_is_mains_c32() {
	planned_product_is_mains::<c32>("c32", &PR_PLAN_SHAPES, &[1, 2, 4]);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
#[ignore = "heavy: every plan shape at widths 1 to 8, about five minutes on CI"]
fn heavy_planned_product_is_mains_f64() {
	let widths: Vec<usize> = (1..=8).collect();
	planned_product_is_mains::<f64>("f64", &plan_shapes::<f64>(), &widths);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
#[ignore = "heavy: every plan shape at widths 1 to 8, about five minutes on CI"]
fn heavy_planned_product_is_mains_f32() {
	let widths: Vec<usize> = (1..=8).collect();
	planned_product_is_mains::<f32>("f32", &plan_shapes::<f32>(), &widths);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
#[ignore = "heavy: every plan shape at widths 1 to 8, about five minutes on CI"]
fn heavy_planned_product_is_mains_c64() {
	let widths: Vec<usize> = (1..=8).collect();
	planned_product_is_mains::<c64>("c64", &plan_shapes::<c64>(), &widths);
}
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
#[ignore = "heavy: every plan shape at widths 1 to 8, about five minutes on CI"]
fn heavy_planned_product_is_mains_c32() {
	let widths: Vec<usize> = (1..=8).collect();
	planned_product_is_mains::<c32>("c32", &plan_shapes::<c32>(), &widths);
}

/// A plan is a pure function of the call and the `ParShape`: two plans of the same inputs are
/// equal, and `matmul_scratch` is the plan's scratch (with the driver's, empty here).
#[test]
fn a_plan_is_a_function_of_its_inputs() {
	let backend = &NativeBackend;
	for (m, n, k) in [(3, 5, 7), (100, 100, 100), (300, 200, 100)] {
		let call = GemmCall::new(m, n, k);
		let p = Backend::<f64>::gemm_plan(backend, call, ParShape::Seq);
		assert_eq!(p, Backend::<f64>::gemm_plan(backend, call, ParShape::Seq));
		assert_eq!(p.call(), call);
		assert_eq!(p.par(), ParShape::Seq);
		assert_eq!((p.width(), p.grid(), p.tile()), (1, (1, 1), (m, n)));
		let e = Backend::<f64>::gemm_estimate(backend, &p);
		assert_eq!(e.width, 1);
		assert!(e.serial > core::time::Duration::ZERO);
		assert_eq!(
			matmul_scratch::<f64>(m, n, k, ParShape::Seq),
			Backend::<f64>::gemm_scratch(backend, &p)
		);
	}
}

/// `run` panics before it writes when `par` is not of the plan's shape (#59, answer 2) or the
/// views are not of its call: a stack sized for the plan may be too small for another.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn run_panics_before_writing_on_another_par_or_call() {
	use crate::utils::team::with_team;
	let backend = &NativeBackend;
	let (m, n, k) = (128, 128, 128);
	let a = Mat::<f64>::from_fn(m, k, |i, j| (i + j) as f64);
	let b = Mat::<f64>::from_fn(k, n, |i, j| (i * j) as f64);
	let before = Mat::<f64>::from_fn(m, n, |i, j| (i + 2 * j) as f64);
	let attempt = |plan: GemmPlan, dst_rows: usize, par: Par<'_>| {
		let mut dst =
			Mat::<f64>::from_fn(dst_rows, n, |i, j| (i + 2 * j) as f64);
		let req = Backend::<f64>::gemm_scratch(backend, &plan);
		let mut buf = MemBuffer::new(req);
		let lhs = a.as_ref().subrows(0, dst_rows);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			Backend::<f64>::gemm_run(
				backend,
				&plan,
				dst.as_mut().as_dyn_stride_mut(),
				Accum::Add,
				lhs.as_dyn_stride(),
				Conj::No,
				b.as_ref().as_dyn_stride(),
				Conj::No,
				&1.0,
				par,
				MemStack::new(&mut buf),
			)
		}));
		(r.is_err(), dst)
	};
	let call = GemmCall::new(m, n, k);
	// planned for a team of four, run on one thread
	let plan = Backend::<f64>::gemm_plan(backend, call, ParShape::team(4));
	let (panicked, dst) = attempt(plan, m, Par::Seq);
	assert!(panicked && dst == before, "another ParShape");
	// planned for one thread, run on a team of two
	let plan = Backend::<f64>::gemm_plan(backend, call, ParShape::Seq);
	let (panicked, dst) = with_team(2, |par| attempt(plan, m, par));
	assert!(panicked && dst == before, "a team for a Seq plan");
	// planned for 128 rows, run on 64
	let (panicked, dst) = attempt(plan, 64, Par::Seq);
	assert!(
		panicked && dst == before.as_ref().subrows(0, 64),
		"another call"
	);
	// the right inputs run
	let (panicked, _) = attempt(plan, m, Par::Seq);
	assert!(!panicked);
}

/// With `trace-plans`, each product that reaches the backend records its plan once, on the
/// calling thread, with the path, width and grid it ran; the driver's own paths (a
/// matrix-vector product here) record nothing.
#[cfg(all(feature = "trace-plans", feature = "threadteam", not(miri)))]
#[test]
fn the_trace_records_each_plan_that_ran() {
	use crate::utils::team::with_team;
	use colmat_primitives::trace::{Primitive, TracedPlan, record};
	let product = |m: usize, n: usize, k: usize, par: Par<'_>| {
		let a = Mat::<f64>::from_fn(m, k, |i, j| (i + j) as f64);
		let b = Mat::<f64>::from_fn(k, n, |i, j| (i * j) as f64);
		let mut c = Mat::<f64>::zeros(m, n);
		matmul(&mut c, Accum::Replace, &a, &b, 1.0, par);
	};
	let plan = |m, n, k, par: ParShape| {
		Backend::<f64>::gemm_plan(&NativeBackend, GemmCall::new(m, n, k), par)
	};
	// the native plans of a record, each of a matrix product
	let gemms = |plans: &[TracedPlan]| -> Vec<GemmPlan> {
		plans
			.iter()
			.map(|p| {
				assert_eq!(p.primitive(), Primitive::Gemm);
				*p.plan::<GemmPlan>().unwrap()
			})
			.collect()
	};

	let ((), plans) = record(|| product(4, 4, 4, Par::Seq));
	let p = gemms(&plans);
	assert_eq!(p, [plan(4, 4, 4, ParShape::Seq)]);
	assert_eq!(p[0].path(), GemmPath::NanoGemm);

	let ((), plans) = record(|| product(256, 256, 256, Par::Seq));
	let p = gemms(&plans);
	assert_eq!(p, [plan(256, 256, 256, ParShape::Seq)]);
	assert_eq!((p[0].path(), p[0].width()), (packed_path(), 1));

	// on a team: one record, by the caller, with the width and grid of the team split
	let (shape, plans) = with_team(4, |par| {
		let shape = par.shape();
		(shape, record(|| product(256, 256, 256, par)).1)
	});
	let p = gemms(&plans);
	assert_eq!(p, [plan(256, 256, 256, shape)]);
	assert!(
		p[0].width() > 1 && p[0].grid().0 * p[0].grid().1 > 1,
		"{p:?}"
	);

	// the driver's matrix-vector path does not reach the backend
	let ((), plans) = record(|| product(256, 1, 256, Par::Seq));
	assert!(plans.is_empty(), "{plans:?}");

	// nested: the inner record takes its own, and the outer sees both
	let ((inner, ()), outer) = record(|| {
		let ((), inner) = record(|| product(4, 4, 4, Par::Seq));
		(inner, product(5, 5, 5, Par::Seq))
	});
	assert_eq!(gemms(&inner), [plan(4, 4, 4, ParShape::Seq)]);
	assert_eq!(
		gemms(&outer),
		[plan(4, 4, 4, ParShape::Seq), plan(5, 5, 5, ParShape::Seq)]
	);

	// nothing is recorded outside a record
	product(4, 4, 4, Par::Seq);
	let ((), plans) = record(|| {});
	assert!(plans.is_empty());
}
