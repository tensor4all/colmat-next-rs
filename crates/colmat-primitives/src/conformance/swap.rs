//! The checks of the row transpositions ([`Backend::swap_rows_run`], #78), in the form of the
//! other primitives'.
//!
//! A swap computes nothing, so every check is exact: the result must equal, bit for bit, the
//! reference that applies the transpositions one at a time, on every layout, entry and width.

use super::{Rng, Scalar, swap_rows_stack};
use crate::backend::{Backend, SwapRowsCall};
use crate::swap::swap_rows;
use crate::{Mat, Par, ParShape};
use alloc::vec::Vec;
use colmat_base::test_support::{Strided, layouts};
use dyn_stack::{MemBuffer, MemStack};

/// How a call reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::swap_rows_run`], with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::swap_rows_run_alloc`].
	RunAlloc,
	/// [`swap_rows`], which makes the plan itself.
	Driver,
}

/// The value of element `(i, j)` before the swaps: distinct for every element, and with an
/// imaginary part on a complex scalar, so that a misplaced element or component shows.
fn value<T: Scalar>(i: usize, j: usize) -> T {
	T::from_parts(1.0 + i as f64 + 1024.0 * j as f64, -(2.0 + j as f64) * 0.5)
}

/// The bits of `x`, both parts.
fn bits<T: Scalar>(x: T) -> (u64, u64) {
	let (re, im) = x.to_parts();
	(re.to_bits(), im.to_bits())
}

/// The reference: `trans` applied one swap at a time to the `m x n` values of [`value`], as
/// `(row, column)` indices of the original elements, column-major.
fn reference(m: usize, n: usize, trans: &[usize]) -> Vec<(usize, usize)> {
	let mut out: Vec<(usize, usize)> =
		(0..n).flat_map(|j| (0..m).map(move |i| (i, j))).collect();
	for j in 0..n {
		for (r, &t) in trans.iter().enumerate() {
			out.swap(r + m * j, r + t + m * j);
		}
	}
	out
}

/// The transpositions of the suite for `m` rows and `len` swaps (`len <= m`): every offset 0;
/// every offset to the last row; and random offsets from `rng`.
fn transpositions(rng: &mut Rng, m: usize, len: usize) -> [Vec<usize>; 3] {
	let random = (0..len)
		.map(|j| {
			let span = (m - j) as f64;
			((rng.next() + 1.0) * 0.5 * span).min(span - 1.0) as usize
		})
		.collect();
	[
		alloc::vec![0; len],
		(0..len).map(|j| m - 1 - j).collect(),
		random,
	]
}

/// The shapes `(m, n, len)` of the suite: empty ones, one row or one column, `trans` shorter
/// than `m` and as long as it.
fn shapes() -> Vec<(usize, usize, usize)> {
	if cfg!(miri) {
		return alloc::vec![(0, 3, 0), (1, 4, 1), (6, 1, 6), (7, 5, 3)];
	}
	alloc::vec![
		(0, 0, 0),
		(0, 3, 0),
		(4, 0, 2),
		(1, 1, 1),
		(1, 7, 1),
		(6, 1, 6),
		(7, 5, 0),
		(7, 5, 3),
		(9, 13, 9),
		(33, 17, 20),
		(64, 40, 64),
	]
}

/// Runs `trans` on a strided `mat` of the given layout through `entry`, on `par`: the result.
fn apply<T: Scalar, B: Backend<T>>(
	backend: &B,
	entry: Entry,
	(m, n): (usize, usize),
	layout: (isize, isize),
	trans: &[usize],
	par: Par<'_>,
) -> Strided<T> {
	let pad = T::from_parts(7.25, -3.5);
	let mut a = Strided::new(m, n, layout, pad, value::<T>);
	let view = a.view_mut();
	let call = SwapRowsCall::new(
		m,
		n,
		trans.len(),
		view.row_stride(),
		view.col_stride(),
	);
	match entry {
		Entry::Run => {
			let plan = backend.swap_rows_plan(call, par.shape());
			let mut buf = MemBuffer::new(swap_rows_stack(backend, &plan));
			backend.swap_rows_run(
				&plan,
				view,
				trans,
				par,
				MemStack::new(&mut buf),
			)
		},
		Entry::RunAlloc => {
			let plan = backend.swap_rows_plan(call, par.shape());
			backend.swap_rows_run_alloc(&plan, view, trans, par)
		},
		Entry::Driver => swap_rows(backend, view, trans, par),
	}
	a
}

/// Checks `a` against the reference of `trans`: every element bit for bit, and the padding
/// untouched.
#[track_caller]
fn check_swapped<T: Scalar>(a: &Strided<T>, trans: &[usize], context: &str) {
	let (m, n) = (a.m, a.n);
	let want = reference(m, n, trans);
	for j in 0..n {
		for i in 0..m {
			let (si, sj) = want[i + m * j];
			assert!(
				bits(a.get(i, j)) == bits(value::<T>(si, sj)),
				"{context}: element ({i}, {j}) is {:?}, the reference has the element ({si}, {sj})",
				a.get(i, j),
			);
		}
	}
	a.assert_padding_untouched(context);
}

/// The result is the reference, bit for bit: every shape of the suite, on the 16 layouts,
/// with offsets of 0, offsets to the last row and random ones, through
/// [`Backend::swap_rows_run`] with a stack of exactly [`Backend::swap_rows_scratch`], through
/// [`Backend::swap_rows_run_alloc`] and through [`swap_rows`]; nothing outside `mat` is written.
///
/// # Panics
///
/// When an element differs from the reference, or the padding was written.
#[track_caller]
pub fn swap_rows_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(71);
	for (m, n, len) in shapes() {
		for trans in transpositions(&mut rng, m, len) {
			for (t, layout) in layouts(m, n).into_iter().enumerate() {
				let entry = match t % 3 {
					0 => Entry::Run,
					1 => Entry::RunAlloc,
					_ => Entry::Driver,
				};
				let a = apply(backend, entry, (m, n), layout, &trans, Par::Seq);
				check_swapped(
					&a,
					&trans,
					&alloc::format!(
						"{name} {m}x{n} {layout:?} {entry:?} trans {trans:?}"
					),
				);
			}
		}
	}
}

/// On a team, the same bits as the reference, and so as `Par::Seq` (§5.5: a swap computes
/// nothing, so no width may change a bit): teams of 2 to 8, column-major, row-major and
/// strided, with fewer columns than participants among the shapes.
///
/// # Panics
///
/// When an element differs from the reference, or the padding was written.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn swap_rows_matches_the_reference_on_teams<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	use colmat_base::test_support::team_widths;
	use colmat_base::utils::team::with_team;
	let name = core::any::type_name::<T>();
	let mut rng = Rng(73);
	for (m, n, len) in [(9, 3, 9), (33, 17, 20), (64, 40, 64), (130, 97, 100)] {
		let [_, _, trans] = transpositions(&mut rng, m, len);
		let ls = layouts(m, n);
		// column-major, row-major, and a doubled inner stride of each
		for layout in [ls[0], ls[1], ls[8], ls[9]] {
			for width in team_widths().filter(|&w| w > 1) {
				let a = with_team(width, |par| {
					apply(backend, Entry::Run, (m, n), layout, &trans, par)
				});
				check_swapped(
					&a,
					&trans,
					&alloc::format!(
						"{name} {m}x{n} {layout:?} on a team of {width}"
					),
				);
			}
		}
	}
}

/// A plan of the transpositions is a function of the call and the `ParShape`, as
/// [`super::gemm_plan_is_a_function_of_its_inputs`] checks for the product; its width is
/// between 1 and the `ParShape`'s degree.
///
/// # Panics
///
/// When two plans of the same inputs differ, or an estimate's width is out of range.
#[track_caller]
pub fn swap_rows_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	for (m, n, len, rs, cs) in [
		(0, 0, 0, 1, 0),
		(9, 1, 9, 1, 9),
		(9, 3, 4, 3, 1),
		(64, 40, 64, -1, 64),
		(64, 40, 32, 40, -1),
		(33, 17, 20, 2, 66),
	] {
		let call = SwapRowsCall::new(m, n, len, rs, cs);
		for par in pars {
			let p = backend.swap_rows_plan(call, par);
			assert!(
				p == backend.swap_rows_plan(call, par),
				"{call:?} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.swap_rows_estimate(&p);
			assert!(
				(1..=par.degree().max(1)).contains(&e.width),
				"{call:?} {par:?}: the width {} is out of range",
				e.width
			);
			assert!(
				e == backend.swap_rows_estimate(&p),
				"{call:?} {par:?}: two estimates of one plan differ"
			);
			assert!(
				swap_rows_stack(backend, &p) == swap_rows_stack(backend, &p),
				"{call:?} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// Validation before writing (§5.4), as [`super::trsm_run_checks_its_inputs`] checks for the
/// solve: [`Backend::swap_rows_run`] panics, and leaves `mat` as it was, on a view of another
/// shape or other strides than the plan's call, on a `trans` of another length, on an offset
/// past the last row (in the last transposition, after swaps that would have written), on a
/// `par` of another shape, and on an empty stack when the plan needs scratch; with the right
/// inputs it runs.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn swap_rows_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let (m, n) = (12, 6);
	let name = core::any::type_name::<T>();
	let before = Mat::<T>::from_fn(m, n, value::<T>);
	let trans: Vec<usize> = (0..m).map(|j| m - 1 - j).collect();
	// runs `plan` on the leading `rows x n` block, transposed when `row_major`, with `trans`
	// and the plan's scratch or, when `empty`, an empty stack; returns whether it panicked and
	// the block
	let attempt = |plan: &B::SwapRowsPlan,
	               rows: usize,
	               trans: &[usize],
	               empty: bool,
	               row_major: bool,
	               par: Par<'_>| {
		let mut a = before.as_ref().submatrix(0, 0, rows, n).to_owned();
		let mut t = before
			.as_ref()
			.submatrix(0, 0, rows, n)
			.transpose()
			.to_owned();
		let req = swap_rows_stack(backend, plan);
		let mut buf = MemBuffer::new(req);
		let len = if empty { 0 } else { req.size_bytes() };
		let r = catch_unwind(AssertUnwindSafe(|| {
			let view = if row_major {
				t.as_mut().transpose_mut().as_dyn_stride_mut()
			} else {
				a.as_mut().as_dyn_stride_mut()
			};
			backend.swap_rows_run(
				plan,
				view,
				trans,
				par,
				MemStack::new(&mut buf[..len]),
			)
		}));
		let out = if row_major {
			t.transpose().to_owned()
		} else {
			a
		};
		(r.is_err(), out)
	};
	let unchanged = |a: &Mat<T>| {
		*a == before.as_ref().submatrix(0, 0, a.nrows(), a.ncols())
	};
	// the strides of the owned copies `attempt` makes (a column stride may be padded)
	let cs = before
		.as_ref()
		.submatrix(0, 0, m, n)
		.to_owned()
		.col_stride();
	let call = SwapRowsCall::new(m, n, m, 1, cs);

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.swap_rows_plan(call, ParShape::team(2));
		let (panicked, a) = attempt(&plan, m, &trans, false, false, Par::Seq);
		assert!(
			panicked && unchanged(&a),
			"{name}: a team plan run on Par::Seq"
		);
		let plan = backend.swap_rows_plan(call, ParShape::Seq);
		let (panicked, a) =
			with_team(2, |par| attempt(&plan, m, &trans, false, false, par));
		assert!(
			panicked && unchanged(&a),
			"{name}: a Seq plan run on a team"
		);
	}

	let plan = backend.swap_rows_plan(call, ParShape::Seq);
	let (panicked, a) =
		attempt(&plan, m / 2, &trans[..m / 2], false, false, Par::Seq);
	assert!(panicked && unchanged(&a), "{name}: a view of another shape");
	let (panicked, a) = attempt(&plan, m, &trans, false, true, Par::Seq);
	assert!(panicked && unchanged(&a), "{name}: a view of other strides");
	let (panicked, a) =
		attempt(&plan, m, &trans[..m - 1], false, false, Par::Seq);
	assert!(
		panicked && unchanged(&a),
		"{name}: a trans of another length"
	);
	let mut past = trans.clone();
	past[m - 1] = 1;
	let (panicked, a) = attempt(&plan, m, &past, false, false, Par::Seq);
	assert!(
		panicked && unchanged(&a),
		"{name}: an offset past the last row"
	);
	if swap_rows_stack(backend, &plan).size_bytes() != 0 {
		let (panicked, a) = attempt(&plan, m, &trans, true, false, Par::Seq);
		assert!(
			panicked && unchanged(&a),
			"{name}: an empty stack for a plan with scratch"
		);
	}
	let (panicked, a) = attempt(&plan, m, &trans, false, false, Par::Seq);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&a), "{name}: the right inputs did not write");
}
