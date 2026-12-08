//! The checks of the LU leaf ([`Backend::lu_leaf_run`], #78), in the form of the Cholesky
//! leaf's.
//!
//! The residual bound and the matrices are described in the [suite's
//! documentation](crate::conformance).

use super::{Rng, Scalar, abs, lu_leaf_stack};
use crate::backend::{Backend, LuLeafCall};
use crate::lu::lu_leaf;
use crate::{Mat, Par, ParShape};
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use colmat_base::test_support::{Strided, layouts};
use dyn_stack::{MemBuffer, MemStack};

/// How a leaf reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::lu_leaf_run`], with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::lu_leaf_run_alloc`].
	RunAlloc,
	/// [`lu_leaf`], which allocates the plan's scratch.
	Driver,
}

/// The result of one leaf: the returned count, `trans`, and `a` after the call.
struct Factored<T> {
	n_trans: usize,
	trans: Vec<usize>,
	a: Strided<T>,
}

/// Runs the leaf on the columns `start..end` of a strided `m x n` `a` of the given layout,
/// holding `vals` (column-major), through `entry`.
#[allow(clippy::too_many_arguments)]
fn factor<T: Scalar, B: Backend<T>>(
	backend: &B,
	entry: Entry,
	vals: &[T],
	(m, n): (usize, usize),
	(start, end): (usize, usize),
	layout: (isize, isize),
) -> Factored<T> {
	let pad = T::from_parts(7.25, -3.5);
	let mut a = Strided::new(m, n, layout, pad, |i, j| vals[i + m * j]);
	let mut trans = vec![usize::MAX; end - start];
	let view = a.view_mut();
	let call =
		LuLeafCall::new(m, n, start, end, view.row_stride(), view.col_stride());
	let n_trans = match entry {
		Entry::Run => {
			let plan = backend.lu_leaf_plan(call, ParShape::Seq);
			let mut buf = MemBuffer::new(lu_leaf_stack(backend, &plan));
			backend.lu_leaf_run(
				&plan,
				view,
				start,
				end,
				&mut trans,
				Par::Seq,
				MemStack::new(&mut buf),
			)
		},
		Entry::RunAlloc => {
			let plan = backend.lu_leaf_plan(call, ParShape::Seq);
			backend.lu_leaf_run_alloc(
				&plan,
				view,
				start,
				end,
				&mut trans,
				Par::Seq,
			)
		},
		Entry::Driver => lu_leaf(backend, view, start, end, &mut trans),
	};
	Factored { n_trans, trans, a }
}

/// The rows of the original matrix in their order after `trans`: `perm[i]` is the original row
/// now at row `i`.
fn permutation(m: usize, trans: &[usize]) -> Vec<usize> {
	let mut perm: Vec<usize> = (0..m).collect();
	for (j, &t) in trans.iter().enumerate() {
		perm.swap(j, j + t);
	}
	perm
}

/// The parts of `x` multiplied by those of `y`, in `f64`.
fn mul((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
	(a * c - b * d, a * d + b * c)
}

/// The margin `c` of the residual bound `c·ε·(|L|·|U|)` for a panel of `w` columns:
/// `2·(w + 2)`, the margin of the other checks of the suite (proposed in this trial).
fn margin(w: usize) -> f64 {
	2.0 * (w as f64 + 2.0)
}

/// Checks a factored leaf against the matrix `vals` (column-major, `m x n`) it started from:
///
/// - the count equals the number of nonzero offsets, and every offset stays in the matrix;
/// - every column outside `start..end` holds the original rows in the order of `trans`, bit for
///   bit;
/// - the panel holds `L` (unit lower, below the diagonal) and `U` (upper, on and above it) with
///   `P·A = L·U` within `c·ε·(|L|·|U|)` elementwise (Higham, *Accuracy and Stability of
///   Numerical Algorithms*, 2nd ed., Theorem 9.3: `γ_w·|L̂|·|Û|`), doubled when `ε` is that of
///   `f64` (the residual is summed in `f64`), and again for a complex scalar;
/// - the padding is untouched.
#[track_caller]
fn check_factor<T: Scalar>(
	f: &Factored<T>,
	vals: &[T],
	(start, end): (usize, usize),
	c: f64,
	context: &str,
) {
	let (m, n) = (f.a.m, f.a.n);
	let w = end - start;
	assert!(
		f.n_trans == f.trans.iter().filter(|&&t| t != 0).count(),
		"{context}: returned {} transpositions for trans {:?}",
		f.n_trans,
		f.trans
	);
	for (j, &t) in f.trans.iter().enumerate() {
		assert!(j + t < m, "{context}: trans[{j}] = {t} leaves the matrix");
	}
	let perm = permutation(m, &f.trans);
	let bits = |x: T| {
		let (re, im) = x.to_parts();
		(re.to_bits(), im.to_bits())
	};
	for col in (0..start).chain(end..n) {
		for i in 0..m {
			assert!(
				bits(f.a.get(i, col)) == bits(vals[perm[i] + m * col]),
				"{context}: column {col} outside the panel, row {i}: not row {} of the original",
				perm[i]
			);
		}
	}
	let mut eps = c * T::EPS;
	if T::EPS == f64::EPSILON {
		eps *= 2.0;
	}
	if !T::IS_REAL {
		eps *= 2.0;
	}
	let l = |i: usize, k: usize| -> (f64, f64) {
		if i == k {
			(1.0, 0.0)
		} else {
			f.a.get(i, start + k).to_parts()
		}
	};
	let u = |k: usize, j: usize| f.a.get(k, start + j).to_parts();
	for j in 0..w {
		for i in 0..m {
			let mut acc = (0.0, 0.0);
			let mut mag = 0.0;
			for k in 0..=Ord::min(i, j) {
				let p = mul(l(i, k), u(k, j));
				acc = (acc.0 + p.0, acc.1 + p.1);
				mag += abs(l(i, k)) * abs(u(k, j));
			}
			let want = vals[perm[i] + m * (start + j)].to_parts();
			let res = abs((acc.0 - want.0, acc.1 - want.1));
			assert!(
				res <= eps * mag,
				"{context}: (P·A - L·U)[{i}, {j}] = {res:e} above the bound {:e}",
				eps * mag
			);
		}
	}
	f.a.assert_padding_untouched(context);
}

/// The shapes `(m, n, start, end)` of the suite: panels of 1 to 16 columns and 1 to 300 rows,
/// alone or with columns on either side.
fn shapes() -> Vec<(usize, usize, usize, usize)> {
	if cfg!(miri) {
		return vec![(1, 1, 0, 1), (9, 5, 1, 4), (13, 6, 0, 6)];
	}
	vec![
		(1, 1, 0, 1),
		(1, 3, 1, 2),
		(5, 5, 0, 5),
		(7, 3, 0, 3),
		(9, 12, 2, 10),
		(17, 16, 0, 16),
		(33, 20, 3, 11),
		(64, 8, 0, 8),
		(100, 24, 8, 24),
		(300, 16, 0, 16),
		(257, 21, 5, 21),
	]
}

/// The residual of the factor, the other columns swapped as `trans` says, and the same `trans`
/// and the same bits on every layout and entry: every shape of the suite, on the 16 layouts in
/// turn through [`Backend::lu_leaf_run`] with a stack of exactly [`Backend::lu_leaf_scratch`],
/// through [`Backend::lu_leaf_run_alloc`] and through [`lu_leaf`].
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn lu_leaf_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(79);
	for (m, n, start, end) in shapes() {
		let vals: Vec<T> = (0..m * n).map(|_| rng.scalar()).collect();
		let c = margin(end - start);
		let first = factor(
			backend,
			Entry::Run,
			&vals,
			(m, n),
			(start, end),
			(1, m as isize),
		);
		let reference: Vec<_> = (0..n)
			.flat_map(|j| (0..m).map(move |i| (i, j)))
			.map(|(i, j)| {
				let (re, im) = first.a.get(i, j).to_parts();
				(re.to_bits(), im.to_bits())
			})
			.collect();
		for (t, layout) in layouts(m, n).into_iter().enumerate() {
			let entry = match t % 3 {
				0 => Entry::Run,
				1 => Entry::RunAlloc,
				_ => Entry::Driver,
			};
			let context = format!(
				"{name} {m}x{n} panel {start}..{end} {layout:?} {entry:?}"
			);
			let f = factor(backend, entry, &vals, (m, n), (start, end), layout);
			check_factor(&f, &vals, (start, end), c, &context);
			assert!(
				f.trans == first.trans,
				"{context}: trans {:?}, column-major gave {:?}",
				f.trans,
				first.trans
			);
			let got: Vec<_> = (0..n)
				.flat_map(|j| (0..m).map(move |i| (i, j)))
				.map(|(i, j)| {
					let (re, im) = f.a.get(i, j).to_parts();
					(re.to_bits(), im.to_bits())
				})
				.collect();
			assert!(
				got == reference,
				"{context}: the bits differ from the column-major run"
			);
		}
	}
}

/// The pivot rules (§5.5), on column-major, row-major and strided panels:
///
/// - **ties choose the first row:** two entries of equal largest `abs1` at rows `k1 < k2`, for
///   `k1` in every lane position of the widest registers and `k2` up to 9 rows below, with signs
///   and, for a complex scalar, real and imaginary mixes; in the first column (the leaf's first
///   search) and in the second (the search fused with the update, after a first column `e_0`
///   whose multipliers are zero);
/// - **a NaN is never a pivot**, and a column of NaN only gives offset 0;
/// - **a zero column** gives offset 0, stays zero (unscaled), and the call returns;
/// - **a subnormal pivot** gives the finite quotients of an exact division.
///
/// # Panics
///
/// When a rule does not hold.
#[track_caller]
pub fn lu_leaf_pivots<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let m = 37;
	let ls = layouts(m, 2);
	let lay = [ls[0], ls[1], ls[8]];
	let small = |k: usize| T::from_parts(0.25 / (1.0 + k as f64), 0.0);
	// two values of `abs1` 2: sign and real/imaginary mixes for a complex scalar
	let (big1, big2) = if T::IS_REAL {
		(T::from_parts(2.0, 0.0), T::from_parts(-2.0, 0.0))
	} else {
		(T::from_parts(1.5, -0.5), T::from_parts(-0.25, 1.75))
	};
	let k1s: Vec<usize> = if cfg!(miri) {
		vec![0, 3]
	} else {
		(0..17).collect()
	};
	for &k1 in &k1s {
		for d in [1usize, 2, 5, 9] {
			let k2 = k1 + d;
			for col in [0usize, 1] {
				// column `col` holds the tie (row `k1` first in the panel's rows from `col`);
				// before it, `e_0`, whose zero multipliers leave the second column as it is
				let mut vals: Vec<T> =
					(0..m * 2).map(|p| small(p % m)).collect();
				if col == 1 {
					for (i, v) in vals[..m].iter_mut().enumerate() {
						*v = T::from_parts(if i == 0 { 1.0 } else { 0.0 }, 0.0);
					}
				}
				let (r1, r2) = (col + k1, col + k2);
				vals[r1 + m * col] = big1;
				vals[r2 + m * col] = big2;
				for layout in lay {
					let f = factor(
						backend,
						Entry::Run,
						&vals,
						(m, 2),
						(0, 2),
						layout,
					);
					assert!(
						f.trans[col] == k1,
						"{name} {layout:?}: a tie at rows {r1} and {r2} of column {col} chose offset {}, not {k1}",
						f.trans[col]
					);
				}
			}
		}
	}

	let nan = T::from_parts(f64::NAN, 0.0);
	for layout in lay {
		// a NaN above the largest entry
		let mut vals: Vec<T> = (0..m * 2).map(|p| small(p % m)).collect();
		vals[0] = nan;
		vals[5] = T::from_parts(1.0, 0.0);
		let f = factor(backend, Entry::Run, &vals, (m, 2), (0, 2), layout);
		assert!(
			f.trans[0] == 5,
			"{name} {layout:?}: a NaN at row 0 and the largest entry at row 5 chose offset {}",
			f.trans[0]
		);
		// a column of NaN
		let mut vals: Vec<T> = (0..m * 2).map(|p| small(p % m)).collect();
		for v in &mut vals[..m] {
			*v = nan;
		}
		let f = factor(backend, Entry::Run, &vals, (m, 2), (0, 2), layout);
		assert!(
			f.trans[0] == 0,
			"{name} {layout:?}: a column of NaN chose offset {}",
			f.trans[0]
		);
		// a zero column: unscaled, offset 0
		let mut vals: Vec<T> = (0..m * 2).map(|p| small(p % m)).collect();
		for v in &mut vals[..m] {
			*v = T::from_parts(0.0, 0.0);
		}
		let f = factor(backend, Entry::Run, &vals, (m, 2), (0, 2), layout);
		assert!(
			f.trans[0] == 0
				&& (0..m).all(|i| f.a.get(i, 0).to_parts() == (0.0, 0.0)),
			"{name} {layout:?}: a zero column was scaled or moved"
		);
		// a subnormal pivot: `x / p` for `x = s·p`, exactly `s`
		// a power of two below the smallest normal value, so that its half is exact
		let tiny = if T::EPS == f64::EPSILON {
			f64::MIN_POSITIVE / 256.0
		} else {
			f32::MIN_POSITIVE as f64 / 16.0
		};
		let mut vals: Vec<T> = (0..m * 2).map(|p| small(p % m)).collect();
		vals[0] = T::from_parts(tiny, 0.0);
		for (i, v) in vals[1..m].iter_mut().enumerate() {
			*v = T::from_parts(tiny * 0.5 * (i % 2) as f64, 0.0);
		}
		let f = factor(backend, Entry::Run, &vals, (m, 2), (0, 2), layout);
		assert!(
			f.trans[0] == 0,
			"{name} {layout:?}: the subnormal pivot moved"
		);
		for i in 1..m {
			let want = 0.5 * (((i - 1) % 2) as f64);
			assert!(
				f.a.get(i, 0).to_parts() == (want, 0.0),
				"{name} {layout:?}: the quotient at row {i} is {:?}, not {want}",
				f.a.get(i, 0)
			);
		}
	}
}

/// Run-to-run reproducibility (§5.5): the same plan and view give the same bits and `trans`
/// twice, column-major and row-major.
///
/// # Panics
///
/// When two calls differ.
#[track_caller]
pub fn lu_leaf_is_reproducible<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(83);
	let shapes: &[(usize, usize, usize, usize)] = if cfg!(miri) {
		&[(9, 5, 1, 4)]
	} else {
		&[(9, 5, 1, 4), (100, 24, 8, 24)]
	};
	for &(m, n, start, end) in shapes {
		let vals: Vec<T> = (0..m * n).map(|_| rng.scalar()).collect();
		for layout in [(1, m as isize), (n as isize, 1)] {
			let run = || {
				factor(backend, Entry::Run, &vals, (m, n), (start, end), layout)
			};
			let (f1, f2) = (run(), run());
			let bits = |f: &Factored<T>| -> Vec<(u64, u64)> {
				(0..n)
					.flat_map(|j| (0..m).map(move |i| (i, j)))
					.map(|(i, j)| {
						let (re, im) = f.a.get(i, j).to_parts();
						(re.to_bits(), im.to_bits())
					})
					.collect()
			};
			assert!(
				f1.trans == f2.trans && bits(&f1) == bits(&f2),
				"{name} {m}x{n} {layout:?}: the result changed between calls"
			);
		}
	}
}

/// A plan of the leaf is a function of the call and the `ParShape`, as
/// [`super::gemm_plan_is_a_function_of_its_inputs`] checks for the product; its width is 1.
///
/// # Panics
///
/// When two plans of the same inputs differ, or an estimate's width is not 1.
#[track_caller]
pub fn lu_leaf_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	for (m, n, start, end, rs, cs) in [
		(0, 0, 0, 0, 1, 0),
		(9, 1, 0, 1, 1, 9),
		(9, 12, 2, 10, 12, 1),
		(64, 8, 0, 8, -1, 64),
		(300, 16, 0, 16, 16, -1),
		(33, 20, 3, 11, 2, 66),
	] {
		let call = LuLeafCall::new(m, n, start, end, rs, cs);
		for par in pars {
			let p = backend.lu_leaf_plan(call, par);
			assert!(
				p == backend.lu_leaf_plan(call, par),
				"{call:?} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.lu_leaf_estimate(&p);
			assert!(
				e.width == 1,
				"{call:?} {par:?}: the leaf runs at width {}",
				e.width
			);
			assert!(
				e == backend.lu_leaf_estimate(&p),
				"{call:?} {par:?}: two estimates of one plan differ"
			);
			assert!(
				lu_leaf_stack(backend, &p) == lu_leaf_stack(backend, &p),
				"{call:?} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// Validation before writing (§5.4), as [`super::potrf_leaf_run_checks_its_inputs`] checks for
/// the Cholesky leaf: [`Backend::lu_leaf_run`] panics, and leaves `a` as it was, on a view of
/// another shape or other strides than the plan's call, on a panel other than the call's, on a
/// `trans` of another length, on a panel wider than `a` has rows, on a `par` of another shape,
/// and on an empty stack when the plan needs scratch; with the right inputs it runs.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn lu_leaf_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let (m, n, start, end) = (12, 8, 2, 6);
	let name = core::any::type_name::<T>();
	let mut rng = Rng(89);
	let before = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
	// runs `plan` on the leading `rows x n` block, transposed when `row_major`, on the panel
	// `s..e` with `len` offsets and the plan's scratch or, when `empty`, an empty stack; returns
	// whether it panicked and the block
	#[allow(clippy::too_many_arguments)]
	fn attempt<T: Scalar, B: Backend<T>>(
		backend: &B,
		before: &Mat<T>,
		plan: &B::LuLeafPlan,
		rows: usize,
		(s, e, len): (usize, usize, usize),
		empty: bool,
		row_major: bool,
		par: Par<'_>,
	) -> (bool, Mat<T>) {
		let n = before.ncols();
		let mut a = before.as_ref().submatrix(0, 0, rows, n).to_owned();
		let mut t = before
			.as_ref()
			.submatrix(0, 0, rows, n)
			.transpose()
			.to_owned();
		let req = lu_leaf_stack(backend, plan);
		let mut buf = MemBuffer::new(req);
		let size = if empty { 0 } else { req.size_bytes() };
		let mut trans = vec![0usize; len];
		let r = catch_unwind(AssertUnwindSafe(|| {
			let view = if row_major {
				t.as_mut().transpose_mut().as_dyn_stride_mut()
			} else {
				a.as_mut().as_dyn_stride_mut()
			};
			backend.lu_leaf_run(
				plan,
				view,
				s,
				e,
				&mut trans,
				par,
				MemStack::new(&mut buf[..size]),
			)
		}));
		let out = if row_major {
			t.transpose().to_owned()
		} else {
			a
		};
		(r.is_err(), out)
	}
	let unchanged = |a: &Mat<T>| {
		*a == before.as_ref().submatrix(0, 0, a.nrows(), a.ncols())
	};
	// the strides of the owned copies `attempt` makes (a column stride may be padded)
	let cs = before.as_ref().to_owned().col_stride();
	let rcs = before.as_ref().transpose().to_owned().col_stride();
	let call = LuLeafCall::new(m, n, start, end, 1, cs);
	let panel = (start, end, end - start);

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.lu_leaf_plan(call, ParShape::team(2));
		let (panicked, a) =
			attempt(backend, &before, &plan, m, panel, false, false, Par::Seq);
		assert!(
			panicked && unchanged(&a),
			"{name}: a team plan run on Par::Seq"
		);
		let plan = backend.lu_leaf_plan(call, ParShape::Seq);
		let (panicked, a) = with_team(2, |par| {
			attempt(backend, &before, &plan, m, panel, false, false, par)
		});
		assert!(
			panicked && unchanged(&a),
			"{name}: a Seq plan run on a team"
		);
	}

	let plan = backend.lu_leaf_plan(call, ParShape::Seq);
	let go = |plan: &B::LuLeafPlan, rows, panel, empty, row_major| {
		attempt(
			backend,
			&before,
			plan,
			rows,
			panel,
			empty,
			row_major,
			Par::Seq,
		)
	};
	let (panicked, a) = go(&plan, m / 2, panel, false, false);
	assert!(panicked && unchanged(&a), "{name}: a view of another shape");
	let (panicked, a) = go(&plan, m, panel, false, true);
	assert!(panicked && unchanged(&a), "{name}: a view of other strides");
	let (panicked, a) =
		go(&plan, m, (start + 1, end, end - start - 1), false, false);
	assert!(
		panicked && unchanged(&a),
		"{name}: another panel than the call's"
	);
	let (panicked, a) =
		go(&plan, m, (start, end, end - start + 1), false, false);
	assert!(
		panicked && unchanged(&a),
		"{name}: a trans of another length"
	);
	// a panel wider than `a` has rows: 4 rows, the panel `0..6`
	let cs4 = before
		.as_ref()
		.submatrix(0, 0, 4, n)
		.to_owned()
		.col_stride();
	let wide = LuLeafCall::new(4, n, 0, 6, 1, cs4);
	let plan_wide = backend.lu_leaf_plan(wide, ParShape::Seq);
	let (panicked, a) = go(&plan_wide, 4, (0, 6, 6), false, false);
	assert!(
		panicked && unchanged(&a),
		"{name}: a panel wider than the rows"
	);
	let row_major = LuLeafCall::new(m, n, start, end, rcs, 1);
	let plan_rm = backend.lu_leaf_plan(row_major, ParShape::Seq);
	if lu_leaf_stack(backend, &plan_rm).size_bytes() != 0 {
		let (panicked, a) = go(&plan_rm, m, panel, true, true);
		assert!(
			panicked && unchanged(&a),
			"{name}: an empty stack for a plan with scratch"
		);
		let (panicked, a) = go(&plan_rm, m, panel, false, true);
		assert!(!panicked && !unchanged(&a), "{name}: a staged run");
	}
	let (panicked, a) = go(&plan, m, panel, false, false);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&a), "{name}: the right inputs did not write");
}
