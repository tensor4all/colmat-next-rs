//! Tests of the matrix product on [`NativeBackend`], against the reference of
//! `colmat_primitives::conformance` (#23, answer (4): no BLAS-derived tests).
//!
//! The contract of a backend is checked by the conformance suite of `colmat-primitives` (#60
//! step 3), run here on [`NativeBackend`] ([`suite`]): the result and its error bound on every
//! layout, run-to-run reproducibility, the bound across widths, the plan, and validation before
//! writing. What stays here is particular to this backend or to the driver: the entries' and the
//! team path's own checks, the depth split of the matrix-vector product, the planned product
//! against `main`'s path (#59), the staging of the triangular solve (§12 row 16), and the trace.
//!
//! Moved from `colmat-core`'s `linalg/matmul/tests.rs` in #60 (step 2): the products run through
//! the driver of `colmat-primitives` on [`NativeBackend`] (the entries below), and the generic
//! backend is reached directly ([`generic::gemm_generic`]).

use super::*;
use crate::mat::{AsMatMut, AsMatRef};
use crate::{Mat, Shape};
use colmat_primitives::conformance::{Rng, Scalar};
#[cfg(all(feature = "threadteam", not(miri)))]
use colmat_primitives::conformance::{abs, reference};
use colmat_primitives::matmul as on;
#[cfg(all(feature = "threadteam", not(miri)))]
use colmat_primitives::{GemmCall, GenericBackend};
use colmat_primitives::{GemmtCall, TrsmCall};
use colmat_traits::Conjugate;
use dyn_stack::MemBuffer;

/// The entries of the driver on the tests' backend ([`TestScalar::BACKEND`]: [`NativeBackend`]).
fn matmul_scratch<T: TestScalar>(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> colmat_base::workspace::ScratchReq {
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
	#[cfg(all(feature = "threadteam", not(miri)))]
	use super::*;
	pub(super) use colmat_primitives::generic::depth_split;
	#[cfg(all(feature = "threadteam", not(miri)))]
	pub(super) use colmat_primitives::split::split_tiles;

	/// The generic packed product on `par`, planned for `par`'s shape: [`GenericBackend`]'s
	/// plan, run without the driver's vector paths. What the tests call to reach the generic
	/// packed product with a native type.
	#[cfg(all(feature = "threadteam", not(miri)))]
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

/// What the tests need of a scalar: the suite's [`Scalar`] (a value from two `f64`, its parts,
/// its precision), and the backend its products run on.
trait TestScalar: Scalar + Native {
	/// The backend the products run on: [`NativeBackend`].
	type B: Backend<Self, GemmPlan = GemmPlan>;
	const BACKEND: Self::B;
}
impl TestScalar for f64 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
}
impl TestScalar for f32 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
}
impl TestScalar for c64 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
}
impl TestScalar for c32 {
	type B = NativeBackend;
	const BACKEND: NativeBackend = NativeBackend;
}

/// The conformance suite of `colmat-primitives` (#60 step 3) on [`NativeBackend`], for each of
/// its scalars. A unit test module rather than a test file, so that the scheduled Miri jobs
/// (`--lib`) run it: there the native backend takes the generic path. `f32` and `c32` are the
/// same kernels as `f64` and `c64` at another lane count, which `colmat-base`'s SIMD walk test
/// covers under Miri; they are skipped there to keep those jobs within their limit (#21).
mod suite {
	use super::*;
	colmat_primitives::backend_conformance_tests!(NativeBackend; on_f64: f64, on_c64: c64);
	#[cfg(not(miri))]
	colmat_primitives::backend_conformance_tests!(NativeBackend; on_f32: f32, on_c32: c32);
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
	let mut buf = MemBuffer::new(
		matmul_scratch::<c64>(6, 5, 4, ParShape::Seq).caller_backed(1),
	);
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

/// The team shapes of the conformance suite (`conformance::team_shapes`) run on a team at some
/// width from 2 to 8 for `f64`, through both entries, as on CI and on an Apple M1 Pro: the
/// suite's reproducibility check would otherwise pass without a team. Which width the cost
/// model picks depends on the host and the type; the other types are not required to.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn the_team_shapes_run_on_a_team_f64() {
	use crate::utils::team::{stats, with_team};
	let mut rng = Rng(11);
	for (m, n, k) in colmat_primitives::conformance::team_shapes::<f64>() {
		let a = Mat::<f64>::from_fn(m, k, |_, _| rng.next());
		let b = Mat::<f64>::from_fn(k, n, |_, _| rng.next());
		for stacked in [false, true] {
			let on_a_team = (2..=8).any(|width| {
				with_team(width, |par| {
					let mut dst = Mat::<f64>::zeros(m, n);
					stats::enable(true);
					let _ = stats::take();
					if stacked {
						let mut buf = MemBuffer::new(
							matmul_scratch::<f64>(m, n, k, par.shape())
								.caller_backed(par.degree()),
						);
						matmul_with_scratch(
							&mut dst,
							Accum::Replace,
							&a,
							Conj::No,
							&b,
							Conj::No,
							1.5,
							par,
							MemStack::new(&mut buf),
						);
					} else {
						matmul(&mut dst, Accum::Replace, &a, &b, 1.5, par);
					}
					stats::enable(false);
					let s = stats::take();
					s.run.iter().skip(2).sum::<usize>()
						+ s.split.iter().skip(2).sum::<usize>()
						> 0
				})
			});
			assert!(
				on_a_team,
				"{m}x{n}x{k} stacked {stacked}: the team path did not run at any width"
			);
		}
	}
}

/// [`generic::gemm_generic`] on a team splits the output as the native product does, and its
/// kernel does not depend on the tile's shape, so today its result is bitwise that of
/// `Par::Seq`, and the parallel path did run. This is more than the contract promises (#53):
/// a later kernel choice per tile in the generic path may replace it with the suite's checks across
/// widths (`gemm_is_within_the_bound_across_widths`).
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
		let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
		let x = Mat::<T>::from_fn(k, 1, |_, _| rng.scalar());
		let xt = Mat::<T>::from_fn(1, k, |_, j| x[(j, 0)]);
		let d0 = Mat::<T>::from_fn(m, 1, |_, _| rng.scalar());
		let alpha = T::from_parts(0.75, -0.5);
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
						let mut buf = dyn_stack::MemBuffer::new(
							if rhs_row_major {
								matmul_scratch::<T>(1, m, k, par.shape())
							} else {
								matmul_scratch::<T>(m, 1, k, par.shape())
							}
							.caller_backed(par.degree()),
						);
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
						let (g, w) = (got.to_parts(), want);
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

/// The shapes of the full plan test for `T`: the team shapes of the conformance suite, both sides of `nano-gemm`'s range
/// (`16^3` multiply-adds), and small, thin and odd shapes on either path.
#[cfg(all(feature = "threadteam", not(miri)))]
fn plan_shapes<T: TestScalar>() -> Vec<(usize, usize, usize)> {
	let mut s = colmat_primitives::conformance::team_shapes::<T>();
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
/// time from the `Par`, and each participant's slot of its scratch, a bound on the whole product
/// (#83), holds the request of every tile shape of the plan's grid, which `main` sized exactly.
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
	let alpha = T::from_parts(1.5, -0.25);
	for &(m, n, k) in shapes {
		let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
		let d = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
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
				// the stack a run takes: `per_member` at the participants that run a tile, each
				// slot the plan's bound, which holds every tile's own request
				let members = T::BACKEND.gemm_estimate(&plan).width;
				let ours = T::BACKEND
					.gemm_scratch(&plan, members)
					.caller_backed(members);
				// main's stack, for its run below
				let theirs = main_path::native_scratch::<T>(m, n, k, shape);
				let slot = colmat_base::workspace::region_bytes(
					T::BACKEND.gemm_scratch(&plan, members).per_member,
				);
				let ((rh, cw), (nrow, ncol)) = (plan.tile(), plan.grid());
				let tile_req = |r: usize, c: usize| -> StackReq {
					match plan.path() {
						// on a team with a workspace the kernel finds its own memory (#79)
						#[cfg(all(target_arch = "x86_64", feature = "std"))]
						GemmPath::X86Avx2 | GemmPath::X86Avx512
							if shape.has_workspace() =>
						{
							StackReq::EMPTY
						},
						#[cfg(all(target_arch = "x86_64", feature = "std"))]
						GemmPath::X86Avx2 | GemmPath::X86Avx512 => super::x86_req(
							T::DTYPE,
							super::x86_instr(plan.path()).unwrap(),
							r,
							c,
							k,
						),
						GemmPath::T4aGemm => gemm::gemm_scratch::<T>(
							r,
							c,
							k,
							gemm::Parallelism::None,
						),
						_ => StackReq::EMPTY,
					}
				};
				for (r, c) in [
					(rh, cw),
					(m - (nrow - 1) * rh, cw),
					(rh, n - (ncol - 1) * cw),
					(m - (nrow - 1) * rh, n - (ncol - 1) * cw),
				] {
					let tile =
						colmat_base::workspace::region_bytes(tile_req(r, c));
					assert!(
						slot >= tile,
						"{ctx}: a slot of {slot} bytes does not hold the {r}x{c} tile's {tile}"
					);
				}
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

// ---------------------------------------------------------------------------------------------
// The triangular-output product (#66)

/// The plan of the triangular-output product takes `t4a-private-gemm-x86` into the triangle on
/// an x86-64 host whose product takes it, and the recursion elsewhere. On one thread the kernel
/// runs in one part; on a team of four a triangle of order 512 and depth 256 is cut into
/// several parts of equal area (x86-64) or runs the recursion on the team.
#[cfg(not(miri))]
#[test]
fn the_gemmt_plan_takes_the_host_path() {
	let x86 = match packed_path() {
		GemmPath::X86Avx2 => Some(GemmtPath::X86Avx2),
		GemmPath::X86Avx512 => Some(GemmtPath::X86Avx512),
		_ => None,
	};
	for strict in [false, true] {
		let call = GemmtCall::new(512, 256, strict);
		let seq =
			Backend::<f64>::gemmt_plan(&NativeBackend, call, ParShape::Seq);
		assert_eq!(seq.path(), x86.unwrap_or(GemmtPath::Recursive));
		assert_eq!((seq.width(), seq.parts()), (1, 1));
		#[cfg(feature = "threadteam")]
		{
			let team = Backend::<f64>::gemmt_plan(
				&NativeBackend,
				call,
				ParShape::team(4),
			);
			assert_eq!(team.path(), seq.path());
			assert!(team.width() > 1, "{team:?}");
			if x86.is_some() {
				assert_eq!(team.parts(), team.width(), "{team:?}");
			} else {
				assert_eq!((team.width(), team.parts()), (4, 1), "{team:?}");
			}
		}
	}
}

/// A triangle large enough to pay runs on the team, through both entries, on the host's path:
/// the area split of `t4a-private-gemm-x86` (x86-64) or the recursion's joins.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn a_large_gemmt_runs_on_the_team() {
	use crate::utils::team::{stats, with_team};
	use colmat_primitives::gemmt::{
		Triangle, gemmt_scratch, gemmt_with_conj, gemmt_with_scratch,
	};
	let (n, k) = (512, 256);
	let mut rng = Rng(47);
	let a = Mat::<f64>::from_fn(n, k, |_, _| rng.next());
	for stacked in [false, true] {
		let ran = with_team(4, |par| {
			let mut dst = Mat::<f64>::zeros(n, n);
			let mut buf = MemBuffer::new(
				gemmt_scratch::<f64, _>(
					&NativeBackend,
					n,
					k,
					false,
					par.shape(),
				)
				.caller_backed(par.degree()),
			);
			stats::enable(true);
			let _ = stats::take();
			if stacked {
				gemmt_with_scratch(
					&NativeBackend,
					&mut dst,
					Triangle::Lower,
					Accum::Replace,
					&a,
					Conj::No,
					a.transpose(),
					Conj::No,
					1.0,
					par,
					MemStack::new(&mut buf),
				);
			} else {
				gemmt_with_conj(
					&NativeBackend,
					&mut dst,
					Triangle::Lower,
					Accum::Replace,
					&a,
					Conj::No,
					a.transpose(),
					Conj::No,
					1.0,
					par,
				);
			}
			stats::enable(false);
			let s = stats::take();
			s.run.iter().skip(2).sum::<usize>()
				+ s.split.iter().skip(2).sum::<usize>()
		});
		assert!(ran > 0, "stacked {stacked}: the team path did not run");
	}
}

/// With `trace-plans`, the triangular-output product records its own plan first, then the plans
/// of the products its recursion runs (none on the x86-64 kernel).
#[cfg(all(feature = "trace-plans", not(miri)))]
#[test]
fn the_trace_records_the_gemmt_plan() {
	use colmat_primitives::gemmt::{Triangle, gemmt};
	use colmat_primitives::trace::{Primitive, record};
	let a = Mat::<f64>::from_fn(40, 8, |i, j| (i + j) as f64);
	let mut c = Mat::<f64>::zeros(40, 40);
	let ((), plans) = record(|| {
		gemmt(
			&NativeBackend,
			&mut c,
			Triangle::StrictLower,
			Accum::Replace,
			&a,
			a.transpose(),
			1.0,
			Par::Seq,
		)
	});
	assert_eq!(plans[0].primitive(), Primitive::Gemmt);
	let plan = *plans[0].plan::<GemmtPlan>().unwrap();
	assert_eq!(
		plan,
		Backend::<f64>::gemmt_plan(
			&NativeBackend,
			GemmtCall::new(40, 8, true),
			ParShape::Seq
		)
	);
	if plan.path() == GemmtPath::Recursive {
		assert!(plans[1..].iter().all(|p| p.primitive() == Primitive::Gemm));
		assert!(plans.len() > 1, "{plans:?}");
	} else {
		assert_eq!(plans.len(), 1, "{plans:?}");
	}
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

/// The staging of the triangular solve (`kernel-selection.md` §12 row 16, colmat-rs's
/// `staged_solve_is_bitwise_the_in_place_one`): with a right-hand side whose columns are 4 KiB
/// apart, the native plan stages (its scratch holds the buffer, which a plan without staging
/// does not), and gives the same bits as the same recursion solving in place, for both
/// diagonals and both conjugations.
#[test]
fn the_staged_solve_is_bitwise_the_in_place_one() {
	use colmat_primitives::trsm::{SolvePlan, run_solve, solve_scratch};
	fn check<T: Scalar>(n: usize, k: usize)
	where
		NativeBackend: Backend<T, TrsmPlan = SolvePlan>,
	{
		let ld = 4096 / core::mem::size_of::<T>();
		let mut rng = Rng(61);
		let a = Mat::<T>::from_fn(n, n, |i, j| {
			if i == j {
				T::from_parts(2.0, 0.5)
			} else {
				let x: T = rng.scalar();
				let (re, im) = x.to_parts();
				T::from_parts(re / n as f64, im / n as f64)
			}
		});
		// The right-hand side is drawn afresh for each solve, from the generator's state here,
		// rather than cloned: under Miri a clone of the whole `ld x k` buffer takes about half a
		// minute and a comparison of it a minute (a solve, eight seconds), and the solve touches
		// only its first `n` rows. That the rows below stay untouched is the conformance suite's
		// padding check (`trsm_matches_the_reference`, at this stride).
		let state = rng.0;
		let b = || {
			let mut rng = Rng(state);
			Mat::<T>::from_fn(ld, k, |_, _| rng.scalar())
		};
		for unit in [false, true] {
			for conj in [Conj::No, Conj::Yes] {
				let call = TrsmCall::new(n, k, unit, 1, ld as isize);
				let solve = |stage: bool| {
					let plan =
						SolvePlan::new::<T>(call, ParShape::Seq, 1.0, stage);
					let req = solve_scratch::<T, _>(&NativeBackend, &plan)
						.caller_backed(plan.estimate().width);
					let mut x = b();
					let mut buf = MemBuffer::new(req);
					run_solve(
						&NativeBackend,
						&plan,
						a.as_ref().as_dyn_stride(),
						conj,
						x.as_mut().subrows_mut(0, n).as_dyn_stride_mut(),
						Par::Seq,
						MemStack::new(&mut buf),
					);
					(
						x.as_ref().subrows(0, n).to_owned(),
						req.unaligned_bytes_required(),
					)
				};
				let (staged, with) = solve(true);
				let (in_place, without) = solve(false);
				assert!(
					with >= without + n * k * core::mem::size_of::<T>(),
					"{n}x{k} unit {unit}: the staging plan holds no buffer ({with} against \
					 {without} bytes)"
				);
				assert!(
					staged == in_place,
					"{n}x{k} unit {unit} {conj:?}: staging changed the bits"
				);
				let native = Backend::<T>::trsm_plan(
					&NativeBackend,
					call,
					ParShape::Seq,
				);
				assert!(native.stages(), "the native plan does not stage");
			}
		}
	}
	// Under Miri, the smallest solve the plan stages: 16 rows and 24 columns 4 KiB apart.
	let (n, k) = if cfg!(miri) { (16, 24) } else { (40, 30) };
	check::<f64>(n, k);
	check::<c64>(n, k);
	#[cfg(not(miri))]
	{
		check::<f32>(128, 64);
		check::<c32>(17, 64);
	}
}

/// A solve large enough to pay runs on the team, through both entries: the flat split of its
/// right-hand sides (order at most 128) and the products of an order above 128.
#[cfg(all(feature = "threadteam", not(miri)))]
#[test]
fn a_large_trsm_runs_on_the_team() {
	use crate::utils::team::{stats, with_team};
	use colmat_primitives::trsm::{
		Triangular, trsm_scratch, trsm_with_conj, trsm_with_scratch,
	};
	let mut rng = Rng(67);
	for (n, k) in [(100, 2000), (512, 256)] {
		let a = Mat::<f64>::from_fn(n, n, |i, j| {
			if i == j { 2.0 } else { rng.next() / n as f64 }
		});
		let b = Mat::<f64>::from_fn(n, k, |_, _| rng.next());
		for stacked in [false, true] {
			let ran = with_team(4, |par| {
				let mut x = b.clone();
				let mut buf = MemBuffer::new(
					trsm_scratch::<f64, _>(
						&NativeBackend,
						Triangular::Lower,
						n,
						k,
						(1, n as isize),
						par.shape(),
					)
					.caller_backed(par.degree()),
				);
				stats::enable(true);
				let _ = stats::take();
				if stacked {
					trsm_with_scratch(
						&NativeBackend,
						&a,
						Triangular::Lower,
						Conj::No,
						&mut x,
						par,
						MemStack::new(&mut buf),
					);
				} else {
					trsm_with_conj(
						&NativeBackend,
						&a,
						Triangular::Lower,
						Conj::No,
						&mut x,
						par,
					);
				}
				stats::enable(false);
				let s = stats::take();
				s.run.iter().skip(2).sum::<usize>()
					+ s.split.iter().skip(2).sum::<usize>()
			});
			assert!(
				ran > 0,
				"{n}x{k} stacked {stacked}: the team path did not run"
			);
		}
	}
}

/// With `trace-plans`, the triangular solve records its own plan first, then the plans of the
/// products its recursion runs.
#[cfg(all(feature = "trace-plans", not(miri)))]
#[test]
fn the_trace_records_the_trsm_plan() {
	use colmat_primitives::trace::{Primitive, record};
	use colmat_primitives::trsm::{SolvePlan, Triangular, trsm};
	let a = Mat::<f64>::from_fn(40, 40, |i, j| if i == j { 2.0 } else { 0.01 });
	let mut x = Mat::<f64>::from_fn(40, 8, |i, j| (i + j) as f64);
	let ((), plans) = record(|| {
		trsm(&NativeBackend, &a, Triangular::UnitLower, &mut x, Par::Seq)
	});
	assert_eq!(plans[0].primitive(), Primitive::Trsm);
	let plan = *plans[0].plan::<SolvePlan>().unwrap();
	assert_eq!(
		plan,
		Backend::<f64>::trsm_plan(
			&NativeBackend,
			TrsmCall::new(40, 8, true, 1, 40),
			ParShape::Seq
		)
	);
	assert!(plans[1..].iter().all(|p| p.primitive() == Primitive::Gemm));
	assert!(plans.len() > 1, "{plans:?}");
}

/// The native plan of the Cholesky leaf stages a leaf of order at most 64 that is not
/// column-major (colmat-rs#192), its scratch holds the buffer, and the staged leaf gives the same
/// bits as the column-major leaf of the same values (colmat-rs `leaf_stage`: "a row-major leaf is
/// computed exactly as the column-major leaf"), with and without regularization. Above 64, and
/// for a column-major leaf, it does not stage.
#[test]
fn the_staged_leaf_is_bitwise_the_column_major_one() {
	use colmat_primitives::PotrfLeafCall;
	use colmat_primitives::potrf::{LeafPlan, Regularization, leaf_scratch};
	fn run<T: Scalar, B: Backend<T, PotrfLeafPlan = LeafPlan>>(backend: &B) {
		let name = core::any::type_name::<T>();
		let ns: &[usize] = if cfg!(miri) {
			&[2, 9]
		} else {
			&[2, 9, 32, 33, 64]
		};
		for &n in ns {
			// the strides of the owned copies below (a column stride may be padded)
			let ld = Mat::<T>::zeros(n, n).col_stride();
			let row = PotrfLeafCall::new(n, ld, 1);
			let col = PotrfLeafCall::new(n, 1, ld);
			let staged = backend.potrf_leaf_plan(row, ParShape::Seq);
			assert!(
				staged.stages(),
				"{name} {n}: a row-major leaf is not staged"
			);
			assert!(!backend.potrf_leaf_plan(col, ParShape::Seq).stages());
			assert!(
				backend.potrf_leaf_scratch(&staged).per_member.size_bytes()
					>= core::mem::size_of::<T>() * n * n,
				"{name} {n}: the scratch does not hold the staging buffer"
			);
			assert!(
				leaf_scratch::<T>(&staged)
					== backend.potrf_leaf_scratch(&staged)
			);
			let mut rng = Rng(71 + n as u64);
			let off = 1.0 / n as f64;
			let values = Mat::<T>::from_fn(n, n, |i, j| {
				if i == j {
					T::from_parts(1.5 + 0.5 * rng.next(), 0.0)
				} else {
					let (re, im) = (rng.next() * off, rng.next() * off);
					if i > j {
						T::from_parts(re, im)
					} else {
						T::from_parts(f64::NAN, f64::NAN)
					}
				}
			});
			let ones = Mat::<T>::from_fn(n, n, |_, _| T::from_parts(1.0, 0.0));
			let reg = Regularization::new(
				<T::Real as colmat_traits::ComplexField>::from_f64_impl(1e-3),
				<T::Real as colmat_traits::ComplexField>::from_f64_impl(1e-2),
			);
			for (m, reg) in [(&values, Regularization::default()), (&ones, reg)]
			{
				let mut cm = m.clone();
				let mut rm = m.transpose().to_owned();
				let plan = backend.potrf_leaf_plan(col, ParShape::Seq);
				let r1 = backend.potrf_leaf_run_alloc(
					&plan,
					cm.as_mut().as_dyn_stride_mut(),
					reg.clone(),
					Par::Seq,
				);
				let r2 = backend.potrf_leaf_run_alloc(
					&staged,
					rm.as_mut().transpose_mut().as_dyn_stride_mut(),
					reg.clone(),
					Par::Seq,
				);
				assert!(r1 == r2, "{name} {n}: {r1:?} != {r2:?}");
				for j in 0..n {
					for i in j..n {
						let (x, y) =
							(cm[(i, j)].to_parts(), rm[(j, i)].to_parts());
						assert!(
							(x.0.to_bits(), x.1.to_bits())
								== (y.0.to_bits(), y.1.to_bits()),
							"{name} {n} {reg:?}: ({i}, {j}) differs: {x:?} {y:?}"
						);
					}
				}
			}
		}
		let wide = backend
			.potrf_leaf_plan(PotrfLeafCall::new(65, 65, 1), ParShape::Seq);
		assert!(!wide.stages(), "{name}: a leaf of 65 is staged");
	}
	run::<f64, _>(&NativeBackend);
	run::<f32, _>(&NativeBackend);
	run::<c64, _>(&NativeBackend);
	run::<c32, _>(&NativeBackend);
}

/// With `trace-plans`, the Cholesky leaf records its plan.
#[cfg(all(feature = "trace-plans", not(miri)))]
#[test]
fn the_trace_records_the_potrf_leaf_plan() {
	use colmat_primitives::PotrfLeafCall;
	use colmat_primitives::potrf::{LeafPlan, Regularization, potrf_leaf};
	use colmat_primitives::trace::{Primitive, record};
	let mut a =
		Mat::<f64>::from_fn(20, 20, |i, j| if i == j { 2.0 } else { 0.01 });
	let (r, plans) = record(|| {
		potrf_leaf(
			&NativeBackend,
			a.as_mut().as_dyn_stride_mut(),
			Regularization::default(),
		)
	});
	assert!(r.is_ok());
	assert_eq!(plans.len(), 1, "{plans:?}");
	assert_eq!(plans[0].primitive(), Primitive::PotrfLeaf);
	let plan = *plans[0].plan::<LeafPlan>().unwrap();
	assert_eq!(
		plan,
		Backend::<f64>::potrf_leaf_plan(
			&NativeBackend,
			PotrfLeafCall::new(20, 1, a.col_stride()),
			ParShape::Seq
		)
	);
}

/// The LU leaf (#78): `NativeBackend`'s leaf (colmat-rs's SIMD leaf for `f32` and `f64`, the
/// staged panel for a row-major `a`) and `GenericBackend`'s scalar leaf give the same `trans` and
/// the same bits, so the update is the same fused multiply-add on both.
fn lu_leaf_is_the_generic_leaf<T: Scalar>()
where
	NativeBackend: Backend<T>,
{
	use colmat_primitives::GenericBackend;
	use colmat_primitives::lu::lu_leaf;
	let name = core::any::type_name::<T>();
	let mut rng = Rng(97);
	let shapes: &[(usize, usize, usize, usize)] = if cfg!(miri) {
		&[(13, 6, 1, 5)]
	} else {
		&[(13, 6, 1, 5), (64, 16, 0, 16), (257, 21, 5, 21)]
	};
	for &(m, n, start, end) in shapes {
		let vals = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
		for row_major in [false, true] {
			let run = |native: bool| {
				let mut a = if row_major {
					vals.transpose().to_owned()
				} else {
					vals.clone()
				};
				let mut trans = alloc::vec![0usize; end - start];
				{
					let view = if row_major {
						a.as_mut().transpose_mut().as_dyn_stride_mut()
					} else {
						a.as_mut().as_dyn_stride_mut()
					};
					if native {
						lu_leaf(&NativeBackend, view, start, end, &mut trans);
					} else {
						lu_leaf(&GenericBackend, view, start, end, &mut trans);
					}
				}
				let a = if row_major {
					a.transpose().to_owned()
				} else {
					a
				};
				let bits: alloc::vec::Vec<(u64, u64)> = (0..n)
					.flat_map(|j| (0..m).map(move |i| (i, j)))
					.map(|(i, j)| {
						let (re, im) = a[(i, j)].to_parts();
						(re.to_bits(), im.to_bits())
					})
					.collect();
				(trans, bits)
			};
			assert!(
				run(true) == run(false),
				"{name} {m}x{n} panel {start}..{end} row-major {row_major}: the native leaf differs from the generic one"
			);
		}
	}
}

#[test]
fn lu_leaf_is_the_generic_leaf_f64() {
	lu_leaf_is_the_generic_leaf::<f64>();
}

#[test]
fn lu_leaf_is_the_generic_leaf_f32() {
	lu_leaf_is_the_generic_leaf::<f32>();
}

#[test]
fn lu_leaf_is_the_generic_leaf_c64() {
	lu_leaf_is_the_generic_leaf::<c64>();
}

#[test]
fn lu_leaf_is_the_generic_leaf_c32() {
	lu_leaf_is_the_generic_leaf::<c32>();
}
