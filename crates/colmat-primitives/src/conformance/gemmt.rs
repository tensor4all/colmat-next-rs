//! The checks of the triangular-output product ([`Backend::gemmt_run`], #66), in the form of the
//! matrix product's.

use super::{Rng, Scalar, abs, gemmt_stack, reference_columns};
use crate::backend::{Backend, GemmtCall};
use crate::gemmt::{Triangle, gemmt_scratch, gemmt_with_scratch};
use crate::{Accum, Conj, Mat, Par, ParShape};
use alloc::format;
use alloc::vec::Vec;
#[cfg(feature = "threadteam")]
use colmat_base::test_support::team_widths;
use colmat_base::test_support::{Strided, layouts};
use dyn_stack::{MemBuffer, MemStack};

/// How a triangular-output product reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::gemmt_run`] on a lower triangle, with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::gemmt_run_alloc`] on a lower triangle.
	RunAlloc,
	/// The driver, [`gemmt_with_scratch`], on any triangle, with a stack of exactly
	/// [`gemmt_scratch`].
	Driver,
}

fn in_triangle(triangle: Triangle, i: usize, j: usize) -> bool {
	match triangle {
		Triangle::Lower => i >= j,
		Triangle::StrictLower => i > j,
		Triangle::Upper => i <= j,
		Triangle::StrictUpper => i < j,
	}
}

const TRIANGLES: [Triangle; 4] = [
	Triangle::Lower,
	Triangle::StrictLower,
	Triangle::Upper,
	Triangle::StrictUpper,
];

/// Runs the product on the `triangle` of strided buffers of the given layouts, and checks every
/// element of the triangle against the reference, the padding of all three buffers, and that
/// every other element of `dst`, which starts as NaN, is still NaN: one read into the triangle
/// would carry its NaN out of the bound. For `Replace` the triangle starts as NaN too, so that
/// reading it fails the same way.
#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check<T: Scalar, B: Backend<T>>(
	backend: &B,
	entry: Entry,
	rng: &mut Rng,
	(n, k): (usize, usize),
	(ld, ll, lr): ((isize, isize), (isize, isize), (isize, isize)),
	triangle: Triangle,
	accum: Accum,
	conj_lhs: Conj,
	conj_rhs: Conj,
) {
	let pad = T::from_parts(7.25, -3.5);
	let nan = T::from_parts(f64::NAN, f64::NAN);
	let lhs_vals: Vec<T> = (0..n * k).map(|_| rng.scalar()).collect();
	let rhs_vals: Vec<T> = (0..k * n).map(|_| rng.scalar()).collect();
	let dst_vals: Vec<T> = (0..n * n)
		.map(|ij| {
			let (i, j) = (ij % n.max(1), ij / n.max(1));
			match (in_triangle(triangle, i, j), accum) {
				(false, _) | (true, Accum::Replace) => nan,
				(true, Accum::Add) => rng.scalar(),
			}
		})
		.collect();
	let alpha: T = rng.scalar();
	let lhs = Strided::new(n, k, ll, pad, |i, p| lhs_vals[i + n * p]);
	let rhs = Strided::new(k, n, lr, pad, |p, j| rhs_vals[p + k * j]);
	let mut dst = Strided::new(n, n, ld, pad, |i, j| dst_vals[i + n * j]);
	let plan = || {
		backend.gemmt_plan(
			GemmtCall::new(n, k, triangle.is_strict()),
			ParShape::Seq,
		)
	};
	match entry {
		Entry::Run => {
			let plan = plan();
			let mut buf = MemBuffer::new(gemmt_stack(backend, &plan));
			backend.gemmt_run(
				&plan,
				dst.view_mut(),
				accum,
				lhs.view(),
				conj_lhs,
				rhs.view(),
				conj_rhs,
				&alpha,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		},
		Entry::RunAlloc => backend.gemmt_run_alloc(
			&plan(),
			dst.view_mut(),
			accum,
			lhs.view(),
			conj_lhs,
			rhs.view(),
			conj_rhs,
			&alpha,
			Par::Seq,
		),
		Entry::Driver => {
			let mut buf = MemBuffer::new(
				gemmt_scratch(
					backend,
					n,
					k,
					triangle.is_strict(),
					ParShape::Seq,
				)
				.caller_backed(1),
			);
			gemmt_with_scratch(
				backend,
				dst.view_mut(),
				triangle,
				accum,
				lhs.view(),
				conj_lhs,
				rhs.view(),
				conj_rhs,
				alpha,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		},
	}
	let ctx = format!(
		"{entry:?} {} {n}x{n}x{k} {triangle:?} {ld:?} {ll:?} {lr:?} {accum:?} {conj_lhs:?} \
		 {conj_rhs:?}",
		core::any::type_name::<T>()
	);
	let want = reference_columns(
		(n, n, k),
		|i, j| dst_vals[i + n * j],
		accum,
		|i, p| lhs_vals[i + n * p],
		conj_lhs,
		|p, j| rhs_vals[p + k * j],
		conj_rhs,
		alpha,
	);
	for j in 0..n {
		for i in 0..n {
			let got = dst.get(i, j);
			if !in_triangle(triangle, i, j) {
				#[allow(clippy::eq_op)]
				let still_nan = got != got;
				assert!(
					still_nan,
					"{ctx}: ({i}, {j}) outside the triangle was written"
				);
				continue;
			}
			let (want, bound) = want[i + n * j];
			let got = got.to_parts();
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

/// The orders and depths of [`gemmt_matches_the_reference`]: empty, depth 0, order 1, the
/// triangles of order at most 16 that are computed whole, and orders past 16 that the recursion
/// halves once or twice; without Miri, a deep one too.
fn shapes() -> Vec<(usize, usize)> {
	let mut s =
		alloc::vec![(0, 3), (3, 0), (1, 1), (2, 2), (5, 1), (9, 13), (17, 5)];
	if !cfg!(miri) {
		s.extend([(1, 6), (16, 7), (33, 20), (40, 3), (20, 300)]);
	}
	s
}

/// The result of the triangular-output product and its error bound, the product's check
/// ([`super::gemm_matches_the_reference`]) on a triangle: through the driver, one layout triple
/// in nine of every shape (one in 27 for the deep shape, of more than 10 000 multiply-adds), with
/// the four triangles in turn and each of the eight modes; through [`Backend::gemmt_run`] and
/// [`Backend::gemmt_run_alloc`] alternately, one triple in three of those, on a lower or
/// strictly lower triangle. Every element outside the triangle starts as NaN, must not be read,
/// and must still be NaN. Under Miri,
/// each layout of `dst` once per shape, through the driver, and four of them through
/// `gemmt_run`.
///
/// # Panics
///
/// On the first element out of its bound (which a read outside the triangle causes), or a write
/// outside the triangle.
#[track_caller]
pub fn gemmt_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	let mut rng = Rng(0x7e1);
	let modes = |t: usize| {
		let accum = if t & 1 == 0 {
			Accum::Replace
		} else {
			Accum::Add
		};
		let conj = |b: usize| if b == 0 { Conj::No } else { Conj::Yes };
		(accum, conj((t >> 1) & 1), conj((t >> 2) & 1))
	};
	for (n, k) in shapes() {
		let (ds, ls, rs) = (layouts(n, n), layouts(n, k), layouts(k, n));
		if cfg!(miri) {
			for t in 0..ds.len() {
				let (accum, conj_lhs, conj_rhs) = modes(t);
				let lay =
					(ds[t], ls[(5 * t) % ls.len()], rs[(11 * t) % rs.len()]);
				let triangle = TRIANGLES[t % 4];
				check(
					backend,
					Entry::Driver,
					&mut rng,
					(n, k),
					lay,
					triangle,
					accum,
					conj_lhs,
					conj_rhs,
				);
				if t % 4 == 0 {
					check(
						backend,
						Entry::Run,
						&mut rng,
						(n, k),
						lay,
						Triangle::StrictLower,
						accum,
						conj_lhs,
						conj_rhs,
					);
				}
			}
			continue;
		}
		let every = if n * n * k / 2 > 10_000 { 27 } else { 9 };
		let mut idx = 0usize;
		for ld in &ds {
			for ll in &ls {
				for lr in &rs {
					idx += 1;
					if !idx.is_multiple_of(every) {
						continue;
					}
					let turn = idx / every;
					let mut runs =
						alloc::vec![(Entry::Driver, TRIANGLES[turn % 4])];
					if turn.is_multiple_of(3) {
						let entry = if turn.is_multiple_of(6) {
							Entry::RunAlloc
						} else {
							Entry::Run
						};
						runs.push((entry, TRIANGLES[(turn / 3) % 2]));
					}
					for (entry, triangle) in runs {
						for t in 0..8 {
							let (accum, conj_lhs, conj_rhs) = modes(t);
							check(
								backend,
								entry,
								&mut rng,
								(n, k),
								(*ld, *ll, *lr),
								triangle,
								accum,
								conj_lhs,
								conj_rhs,
							);
						}
					}
				}
			}
		}
	}
}

/// A plan of the triangular-output product is a function of the call and the `ParShape`, as
/// [`super::gemm_plan_is_a_function_of_its_inputs`] checks for the product.
///
/// # Panics
///
/// When two plans of the same inputs differ, or an estimate's width is out of range.
#[track_caller]
pub fn gemmt_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	for (n, k, strict) in [
		(2, 2, false),
		(3, 5, true),
		(16, 16, false),
		(100, 100, true),
		(300, 200, false),
	] {
		let call = GemmtCall::new(n, k, strict);
		for par in pars {
			let p = backend.gemmt_plan(call, par);
			assert!(
				p == backend.gemmt_plan(call, par),
				"{call:?} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.gemmt_estimate(&p);
			assert!(
				(1..=par.degree()).contains(&e.width),
				"{call:?} {par:?}: the estimate's width {} is not in 1..={}",
				e.width,
				par.degree()
			);
			assert!(
				e == backend.gemmt_estimate(&p),
				"{call:?} {par:?}: two estimates of one plan differ"
			);
			assert!(
				gemmt_stack(backend, &p) == gemmt_stack(backend, &p),
				"{call:?} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// The orders and depths of the team checks: triangles large enough to pay for a team, whose
/// recursion splits a team several times or whose kernel cuts it by area, a deep one, a thin
/// one, and an order that is not a power of two.
#[doc(hidden)]
pub fn gemmt_team_shapes() -> Vec<(usize, usize)> {
	alloc::vec![(256, 128), (300, 64), (130, 520), (64, 64), (65, 300)]
}

/// The lower triangle of `α·a·bᴴ` (a Hermitian rank-`k` update when `b = a`) on `Par::Seq`
/// (`width` 1) or a team of `width`, through the driver: with `stacked`, [`gemmt_with_scratch`]
/// with a stack of exactly [`gemmt_scratch`] ([`Backend::gemmt_run`]); otherwise
/// [`crate::gemmt::gemmt_with_conj`] ([`Backend::gemmt_run_alloc`]). The upper triangle is left
/// zero.
#[cfg(feature = "threadteam")]
fn team_gemmt<T: Scalar, B: Backend<T>>(
	backend: &B,
	a: &Mat<T>,
	b: &Mat<T>,
	width: usize,
	stacked: bool,
) -> Mat<T> {
	use colmat_base::utils::team::with_team;
	let (n, k) = (a.nrows(), a.ncols());
	let alpha = T::from_parts(1.5, -0.25);
	let mut dst = Mat::<T>::zeros(n, n);
	let mut go = |par: Par<'_>| {
		if stacked {
			let mut buf = MemBuffer::new(
				gemmt_scratch(backend, n, k, false, par.shape())
					.caller_backed(par.degree()),
			);
			gemmt_with_scratch(
				backend,
				&mut dst,
				Triangle::Lower,
				Accum::Replace,
				a,
				Conj::No,
				b.transpose(),
				Conj::Yes,
				alpha,
				par,
				MemStack::new(&mut buf),
			);
		} else {
			crate::gemmt::gemmt_with_conj(
				backend,
				&mut dst,
				Triangle::Lower,
				Accum::Replace,
				a,
				Conj::No,
				b.transpose(),
				Conj::Yes,
				alpha,
				par,
			);
		}
	};
	if width == 1 {
		go(Par::Seq);
	} else {
		with_team(width, go);
	}
	dst
}

/// Run-to-run reproducibility of the triangular-output product (§5.5): two calls at the same
/// width, `Par::Seq` or a team of 2 to 8, give the same bits, through both entries. The stacked
/// entry takes exactly [`gemmt_scratch`], so this also checks that the plan's scratch holds
/// everything the products that run side by side take.
///
/// # Panics
///
/// When two calls at one width differ, or a stack of the plan's scratch is too short.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn gemmt_is_reproducible_per_width<T: Scalar, B: Backend<T>>(backend: &B) {
	let mut rng = Rng(37);
	let name = core::any::type_name::<T>();
	for (n, k) in gemmt_team_shapes() {
		let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		for width in team_widths() {
			for stacked in [false, true] {
				let first = team_gemmt(backend, &a, &b, width, stacked);
				let again = team_gemmt(backend, &a, &b, width, stacked);
				assert!(
					first == again,
					"{name} {n}x{n}x{k} width {width} stacked {stacked}: the result changed \
					 between calls"
				);
			}
		}
	}
}

/// Across widths only the error bound is guaranteed (§5.3, §5.5): every width, through both
/// entries, is within the reference bound on every element of the triangle, and the upper
/// triangle stays zero. Prints how many elements differ from `Par::Seq`.
///
/// # Panics
///
/// On the first element out of its bound, or a write above the triangle.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn gemmt_is_within_the_bound_across_widths<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	let mut rng = Rng(41);
	let name = core::any::type_name::<T>();
	let alpha = T::from_parts(1.5, -0.25);
	let zero = T::from_parts(0.0, 0.0);
	for (n, k) in gemmt_team_shapes() {
		let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let want = reference_columns(
			(n, n, k),
			|_, _| zero,
			Accum::Replace,
			|i, p| a[(i, p)],
			Conj::No,
			|p, j| b[(j, p)],
			Conj::Yes,
			alpha,
		);
		let seq = team_gemmt(backend, &a, &b, 1, false);
		for width in team_widths() {
			for stacked in [false, true] {
				let got = team_gemmt(backend, &a, &b, width, stacked);
				let mut differ = 0usize;
				for j in 0..n {
					for i in 0..n {
						if i < j {
							assert!(
								got[(i, j)] == zero,
								"{name} {n}x{n}x{k} width {width} stacked {stacked} ({i}, \
								 {j}): written above the triangle"
							);
							continue;
						}
						let (w, bound) = want[i + n * j];
						let g = got[(i, j)].to_parts();
						let err = abs((g.0 - w.0, g.1 - w.1));
						assert!(
							err <= bound,
							"{name} {n}x{n}x{k} width {width} stacked {stacked} ({i}, {j}): \
							 {err} > {bound}"
						);
						differ += usize::from(got[(i, j)] != seq[(i, j)]);
					}
				}
				if differ > 0 {
					std::println!(
						"{name} {n}x{n}x{k} width {width} stacked {stacked}: {differ} elements \
						 of the triangle differ from Par::Seq"
					);
				}
			}
		}
	}
}

/// Validation before writing (§5.4), as [`super::gemm_run_checks_its_inputs`] checks for the
/// product: [`Backend::gemmt_run`] panics, and leaves `dst` as it was, when `par` is not of the
/// plan's shape, when the views are not of the plan's call, and when the stack is empty while
/// the plan needs scratch; with the right inputs it runs. The driver panics on a `dst` that is
/// not square and on operands of mismatched shapes.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn gemmt_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let (n, k) = (128, 128);
	let mut rng = Rng(43);
	let a = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
	let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
	let before = Mat::<T>::from_fn(n, n, |_, _| rng.scalar());
	let one = T::from_parts(1.0, 0.0);
	// runs `plan` on the leading `order x order` block, with the plan's scratch or, when
	// `empty`, an empty stack; returns whether it panicked, and `dst`
	let attempt =
		|plan: &B::GemmtPlan, order: usize, empty: bool, par: Par<'_>| {
			let mut dst =
				before.as_ref().submatrix(0, 0, order, order).to_owned();
			let req = gemmt_stack(backend, plan);
			let mut buf = MemBuffer::new(req);
			let len = if empty { 0 } else { req.size_bytes() };
			let lhs = a.as_ref().subrows(0, order);
			let rhs = b.as_ref().subcols(0, order);
			let r = catch_unwind(AssertUnwindSafe(|| {
				backend.gemmt_run(
					plan,
					dst.as_mut().as_dyn_stride_mut(),
					Accum::Add,
					lhs.as_dyn_stride(),
					Conj::No,
					rhs.as_dyn_stride(),
					Conj::No,
					&one,
					par,
					MemStack::new(&mut buf[..len]),
				)
			}));
			(r.is_err(), dst)
		};
	let name = core::any::type_name::<T>();
	let call = GemmtCall::new(n, k, false);
	let unchanged = |dst: &Mat<T>| {
		*dst == before.as_ref().submatrix(0, 0, dst.nrows(), dst.ncols())
	};

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.gemmt_plan(call, ParShape::team(4));
		let (panicked, dst) = attempt(&plan, n, false, Par::Seq);
		assert!(
			panicked && unchanged(&dst),
			"{name}: a team plan run on Par::Seq"
		);

		let plan = backend.gemmt_plan(call, ParShape::Seq);
		let (panicked, dst) = with_team(2, |par| attempt(&plan, n, false, par));
		assert!(
			panicked && unchanged(&dst),
			"{name}: a Seq plan run on a team"
		);
	}

	let plan = backend.gemmt_plan(call, ParShape::Seq);

	let (panicked, dst) = attempt(&plan, n / 2, false, Par::Seq);
	assert!(panicked && unchanged(&dst), "{name}: views of another call");

	let widths: &[usize] = if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	};
	for &width in widths {
		let run = |par: Par<'_>| {
			let plan = backend.gemmt_plan(call, par.shape());
			if gemmt_stack(backend, &plan).size_bytes() == 0 {
				return None;
			}
			Some(attempt(&plan, n, true, par))
		};
		#[cfg(feature = "threadteam")]
		let empty = if width == 1 {
			run(Par::Seq)
		} else {
			colmat_base::utils::team::with_team(width, run)
		};
		#[cfg(not(feature = "threadteam"))]
		let empty = run(Par::Seq);
		if let Some((panicked, dst)) = empty {
			assert!(
				panicked && unchanged(&dst),
				"{name}: an empty stack for a plan with scratch, at width {width}"
			);
		}
	}

	let (panicked, dst) = attempt(&plan, n, false, Par::Seq);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&dst), "{name}: the right inputs did not write");

	let r = catch_unwind(AssertUnwindSafe(|| {
		let mut c = Mat::<T>::zeros(n, n + 1);
		crate::gemmt::gemmt(
			backend,
			&mut c,
			Triangle::Lower,
			Accum::Replace,
			&a,
			Mat::<T>::zeros(k, n + 1),
			one,
			Par::Seq,
		);
	}));
	assert!(
		r.is_err(),
		"{name}: the driver ran a dst that is not square"
	);
	let r = catch_unwind(AssertUnwindSafe(|| {
		let mut c = Mat::<T>::zeros(n, n);
		crate::gemmt::gemmt(
			backend,
			&mut c,
			Triangle::Upper,
			Accum::Replace,
			&a,
			Mat::<T>::zeros(k + 1, n),
			one,
			Par::Seq,
		);
	}));
	assert!(
		r.is_err(),
		"{name}: the driver ran operands of mismatched shapes"
	);
}
