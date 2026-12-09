//! The checks of the Cholesky leaf ([`Backend::potrf_leaf_run`], #60 step 5), in the form of the
//! triangular solve's.
//!
//! The residual bound and the matrices are described in the [suite's
//! documentation](crate::conformance).

use super::{Rng, Scalar, abs, potrf_leaf_stack};
use crate::backend::{Backend, PotrfLeafCall};
use crate::potrf::{LeafInfo, NonPositivePivot, Regularization, potrf_leaf};
use crate::{Mat, Par, ParShape};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec::Vec;
use colmat_base::test_support::{Strided, layouts};
use colmat_traits::ComplexField;
use colmat_traits::math_utils::*;
use dyn_stack::{MemBuffer, MemStack};

/// How a leaf reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::potrf_leaf_run`], with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::potrf_leaf_run_alloc`].
	RunAlloc,
	/// [`potrf_leaf`], which allocates the plan's scratch.
	Driver,
}

/// One case of the residual checks of the leaf: what a [`PotrfLeafBound`] exception is chosen
/// by.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PotrfLeafCase {
	/// The order of the leaf.
	pub n: usize,
	/// Whether `a` is column-major (row stride 1).
	pub column_major: bool,
}

impl PotrfLeafCase {
	/// A case of order `n`, column-major or not.
	pub fn new(n: usize, column_major: bool) -> Self {
		Self { n, column_major }
	}
}

/// An exception of a [`PotrfLeafBound`]: the margin of the cases it gives one for, and why.
#[derive(Clone, Copy, Debug)]
struct PotrfLeafException {
	reason: &'static str,
	c: fn(&PotrfLeafCase) -> Option<f64>,
}

/// The margin `c` of the residual bound of the leaf, per case, as [`super::TrsmBound`] is for
/// the triangular solve (see the [suite's documentation](crate::conformance)).
///
/// The default gives every case `c = 2·(n + 2)`. A backend documented to need a larger bound on
/// some cases states each exception with [`PotrfLeafBound::with_exception`], its reason
/// included, and passes the bound to [`potrf_leaf_matches_the_reference_with`] (or to
/// [`backend_conformance_tests!`](crate::backend_conformance_tests)). An exception can only raise
/// the margin, and the check prints how many cases each one covered.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct PotrfLeafBound {
	exceptions: Vec<PotrfLeafException>,
}

impl PotrfLeafBound {
	/// The default margin of a leaf of order `n`: `2·(n + 2)`.
	pub fn default_c(n: usize) -> f64 {
		2.0 * (n as f64 + 2.0)
	}

	/// This bound with one more exception: `c` gives the margin of the cases it applies to and
	/// `None` for the others. Where two exceptions apply, the first one added is taken.
	///
	/// # Panics
	///
	/// When `reason` is empty: an exception is documented.
	#[must_use]
	pub fn with_exception(
		mut self,
		reason: &'static str,
		c: fn(&PotrfLeafCase) -> Option<f64>,
	) -> Self {
		assert!(
			!reason.trim().is_empty(),
			"a potrf_leaf bound exception needs its reason"
		);
		self.exceptions.push(PotrfLeafException { reason, c });
		self
	}

	/// The margin of `case`, and the reason of the exception that gave it, if one did.
	///
	/// # Panics
	///
	/// When an exception gives a margin that is not finite or is below
	/// [`PotrfLeafBound::default_c`].
	pub fn c(&self, case: &PotrfLeafCase) -> (f64, Option<&'static str>) {
		let default = Self::default_c(case.n);
		for e in &self.exceptions {
			if let Some(c) = (e.c)(case) {
				assert!(
					c.is_finite() && c >= default,
					"{case:?}: the exception \"{}\" gives c = {c}, below the default {default}",
					e.reason
				);
				return (c, Some(e.reason));
			}
		}
		(default, None)
	}
}

/// The value above the diagonal, which the leaf must neither read nor write. It is finite, so
/// that a write shows as changed bits (a NaN sentinel hid them, #89: arithmetic on a NaN gives a
/// NaN), and large, about `10^18` (finite in `f32` too), so that a read that reaches the lower
/// triangle shows in its residual.
fn above<T: Scalar>() -> T {
	T::from_parts(-6.5e18, 2.25e18)
}

/// Whether `v` has the bits of [`above`].
fn is_above<T: Scalar>(v: T) -> bool {
	let (re, im) = v.to_parts();
	let (want_re, want_im) = above::<T>().to_parts();
	re.to_bits() == want_re.to_bits() && im.to_bits() == want_im.to_bits()
}

/// The entries of a diagonally dominant Hermitian matrix of order `n`, column-major, on its
/// lower triangle: a real diagonal between 1 and 2, the other entries within `1/n` in each part.
/// [`above`] above the diagonal.
fn hermitian<T: Scalar>(rng: &mut Rng, n: usize) -> Vec<T> {
	let scale = 1.0 / n.max(1) as f64;
	(0..n * n)
		.map(|ij| {
			let (i, j) = (ij % n, ij / n);
			if i < j {
				return above();
			}
			let (re, im) = (rng.next(), rng.next());
			if i == j {
				T::from_parts(1.5 + 0.5 * re, 0.0)
			} else {
				T::from_parts(re * scale, im * scale)
			}
		})
		.collect()
}

/// The residual `(L·Lᴴ - A)_ij` for `i >= j` and its bound with the margin `c`: `l(i, k)` reads
/// `L`, `a` is `A_ij`. Not part of the suite's interface.
#[doc(hidden)]
pub fn potrf_leaf_residual<T: Scalar>(
	l: impl Fn(usize, usize) -> T,
	a: T,
	i: usize,
	j: usize,
	c: f64,
) -> (f64, f64) {
	let mut acc = (0.0, 0.0);
	let mut mag = 0.0;
	for k in 0..=j {
		let (lr, li) = l(i, k).to_parts();
		let (mr, mi) = l(j, k).to_parts();
		// l_ik · conj(l_jk)
		acc.0 += lr * mr + li * mi;
		acc.1 += li * mr - lr * mi;
		mag += abs((lr, li)) * abs((mr, mi));
	}
	let a = a.to_parts();
	let res = abs((acc.0 - a.0, acc.1 - a.1));
	let mut bound = c * T::EPS * mag;
	if T::EPS == f64::EPSILON {
		bound *= 2.0;
	}
	if !T::IS_REAL {
		bound *= 2.0;
	}
	(res, bound)
}

/// Runs the leaf on a strided `a` of the given layout, through `entry`: the result, and `a`.
fn factor<T: Scalar, B: Backend<T>>(
	backend: &B,
	entry: Entry,
	vals: &[T],
	n: usize,
	layout: (isize, isize),
	regularization: &Regularization<T::Real>,
) -> (Result<LeafInfo, NonPositivePivot>, Strided<T>) {
	let regularization = regularization.clone();
	let pad = T::from_parts(7.25, -3.5);
	let mut a = Strided::new(n, n, layout, pad, |i, j| vals[i + n * j]);
	let view = a.view_mut();
	let call = PotrfLeafCall::new(n, view.row_stride(), view.col_stride());
	let r = match entry {
		Entry::Run => {
			let plan = backend.potrf_leaf_plan(call, ParShape::Seq);
			let mut buf = MemBuffer::new(potrf_leaf_stack(backend, &plan));
			backend.potrf_leaf_run(
				&plan,
				view,
				regularization,
				Par::Seq,
				MemStack::new(&mut buf),
			)
		},
		Entry::RunAlloc => {
			let plan = backend.potrf_leaf_plan(call, ParShape::Seq);
			backend.potrf_leaf_run_alloc(&plan, view, regularization, Par::Seq)
		},
		Entry::Driver => potrf_leaf(backend, view, regularization),
	};
	(r, a)
}

/// Checks a factor `l` of the lower triangle of `vals` (order `n`): every entry above the
/// diagonal still [`above`], bit for bit, the padding untouched, and every residual of the lower triangle within its
/// bound, except the diagonal of the pivots in `regularized`, whose entry must be `sqrt(delta)`.
#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check_factor<T: Scalar>(
	l: &Strided<T>,
	vals: &[T],
	n: usize,
	c: f64,
	regularized: &[usize],
	delta: T::Real,
	ctx: &str,
) {
	l.assert_padding_untouched(ctx);
	for j in 0..n {
		for i in 0..j {
			let v = l.get(i, j);
			assert!(
				is_above(v),
				"{ctx}: ({i}, {j}) above the diagonal was written: {v:?}"
			);
		}
		if regularized.contains(&j) {
			let want = T::from_real_impl(&delta.sqrt());
			assert!(
				l.get(j, j) == want,
				"{ctx}: the regularized pivot {j}: L[{j}, {j}] = {:?}, not sqrt(delta) = \
				 {want:?} (colmat-rs#332)",
				l.get(j, j)
			);
		}
		for i in j..n {
			if i == j && regularized.contains(&j) {
				continue;
			}
			let (res, bound) = potrf_leaf_residual(
				|r, k| l.get(r, k),
				vals[i + n * j],
				i,
				j,
				c,
			);
			assert!(
				res <= bound,
				"{ctx}: ({i}, {j}) residual {res:e} > {bound:e} (a residual near 10^18 is a \
				 read above the diagonal)"
			);
		}
	}
}

/// The orders of [`potrf_leaf_matches_the_reference`]: empty, one, orders within one row batch
/// and across several (a batch is four registers: 8 to 64 rows), and, without Miri, the widest
/// leaf a plan stages and beyond it.
fn orders() -> Vec<usize> {
	let mut s = alloc::vec![0, 1, 2, 3, 5, 9, 17];
	if !cfg!(miri) {
		s.extend([32, 33, 64, 65, 100]);
	}
	s
}

/// The residual of the leaf, element by element (see the [suite's
/// documentation](crate::conformance)), on diagonally dominant Hermitian matrices with a finite
/// sentinel above the diagonal: every order of `orders`, on the 16 layouts in turn through
/// [`Backend::potrf_leaf_run`], [`Backend::potrf_leaf_run_alloc`] and [`potrf_leaf`]; without
/// regularization, so `E = 0`, and with one that replaces no pivot. The padding of the buffer
/// must be untouched, and nothing above the diagonal written. Under Miri, every layout once
/// per order through `potrf_leaf_run`.
///
/// # Panics
///
/// On the first element out of its bound, an entry above the diagonal written, or a leaf that
/// fails or reports a regularized pivot.
#[track_caller]
pub fn potrf_leaf_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	potrf_leaf_matches_the_reference_with::<T, B>(
		backend,
		&PotrfLeafBound::default(),
	);
}

/// [`potrf_leaf_matches_the_reference`] with the margins of `bound`; prints how many cases each
/// of its exceptions covered.
///
/// # Panics
///
/// As [`potrf_leaf_matches_the_reference`], or on an exception below the default margin.
#[track_caller]
pub fn potrf_leaf_matches_the_reference_with<T: Scalar, B: Backend<T>>(
	backend: &B,
	bound: &PotrfLeafBound,
) {
	let mut tally = BTreeMap::<&'static str, usize>::new();
	let mut rng = Rng(0x1ea7);
	let name = core::any::type_name::<T>();
	let entries = [Entry::Run, Entry::RunAlloc, Entry::Driver];
	// a regularization that is on and replaces no pivot (they are all at least 1/2)
	let quiet = Regularization::new(
		T::Real::from_f64_impl(1e-3),
		T::Real::from_f64_impl(1e-2),
	);
	for n in orders() {
		for (t, layout) in layouts(n, n).into_iter().enumerate() {
			let entry = if cfg!(miri) {
				Entry::Run
			} else {
				entries[t % 3]
			};
			let reg = if t % 2 == 0 {
				Regularization::default()
			} else {
				quiet.clone()
			};
			let vals = hermitian::<T>(&mut rng, n);
			let (r, l) = factor(backend, entry, &vals, n, layout, &reg);
			let ctx = format!("{name} {n}x{n} {layout:?} {entry:?} {reg:?}");
			assert!(
				r == Ok(LeafInfo { regularized: 0 }),
				"{ctx}: the leaf of a positive definite matrix gave {r:?}"
			);
			let (c, reason) = bound.c(&PotrfLeafCase::new(n, layout.0 == 1));
			if let Some(reason) = reason {
				*tally.entry(reason).or_default() += 1;
			}
			check_factor(
				&l,
				&vals,
				n,
				c,
				&[],
				T::Real::from_f64_impl(0.0),
				&ctx,
			);
		}
	}
	for (reason, cases) in &tally {
		std::println!(
			"potrf_leaf_matches_the_reference {name}: {cases} cases under the exception \
			 \"{reason}\""
		);
	}
}

/// The regularization and the failing pivot (see the [module documentation](crate::potrf)),
/// column-major and row-major (a staging plan stages the latter), through every entry:
///
/// - `ones(n, n)`, positive semidefinite of rank one, whose pivots after the first are 0: with
///   `epsilon = 1e-3` and `delta = 1e-2`, `n - 1` pivots are replaced and `L[j, j] =
///   sqrt(delta)` (colmat-rs#332), the rest within the residual bound; without regularization,
///   or with `epsilon = 0` (which turns it off), the pivot 1 fails;
/// - a diagonally dominant matrix whose last pivot `p = n - 1` is negated: it fails at `p`
///   without regularization, and is replaced with it (the last, so that no later pivot takes
///   the replaced one's update).
///
/// Orders within one row batch and across several.
///
/// # Panics
///
/// When a result, a count or a regularized diagonal is not the expected one, or a residual is out
/// of its bound.
#[track_caller]
pub fn potrf_leaf_regularizes<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let delta = T::Real::from_f64_impl(1e-2);
	let reg = Regularization::new(T::Real::from_f64_impl(1e-3), delta.clone());
	let off = Regularization::new(T::Real::from_f64_impl(0.0), delta.clone());
	let ns: &[usize] = if cfg!(miri) {
		&[2, 9]
	} else {
		&[2, 9, 40, 100]
	};
	let mut rng = Rng(0x5eed);
	for &n in ns {
		for layout in [(1, n as isize), (n as isize, 1)] {
			for entry in [Entry::Run, Entry::RunAlloc, Entry::Driver] {
				let ctx = format!("{name} {n}x{n} {layout:?} {entry:?}");
				let ones: Vec<T> = (0..n * n)
					.map(|ij| {
						if ij % n < ij / n {
							above()
						} else {
							T::from_parts(1.0, 0.0)
						}
					})
					.collect();
				let (r, l) = factor(backend, entry, &ones, n, layout, &reg);
				assert!(
					r == Ok(LeafInfo { regularized: n - 1 }),
					"{ctx}: ones with regularization gave {r:?}"
				);
				let all: Vec<usize> = (1..n).collect();
				check_factor(
					&l,
					&ones,
					n,
					PotrfLeafBound::default_c(n),
					&all,
					delta.clone(),
					&format!("{ctx} ones"),
				);
				for without in [Regularization::default(), off.clone()] {
					let (r, _) =
						factor(backend, entry, &ones, n, layout, &without);
					assert!(
						r == Err(NonPositivePivot { index: 1 }),
						"{ctx}: ones with {without:?} gave {r:?}"
					);
				}

				let p = n - 1;
				let mut vals = hermitian::<T>(&mut rng, n);
				let (re, _) = vals[p + n * p].to_parts();
				vals[p + n * p] = T::from_parts(-re, 0.0);
				let (r, _) = factor(
					backend,
					entry,
					&vals,
					n,
					layout,
					&Regularization::default(),
				);
				assert!(
					r == Err(NonPositivePivot { index: p }),
					"{ctx}: a negative pivot {p} without regularization gave {r:?}"
				);
				let (r, l) = factor(backend, entry, &vals, n, layout, &reg);
				assert!(
					r == Ok(LeafInfo { regularized: 1 }),
					"{ctx}: a negative pivot {p} with regularization gave {r:?}"
				);
				check_factor(
					&l,
					&vals,
					n,
					PotrfLeafBound::default_c(n),
					&[p],
					delta.clone(),
					&format!("{ctx} negative pivot {p}"),
				);
			}
		}
	}
}

/// Run-to-run reproducibility of the leaf (§5.5): two calls of one plan on the same values give
/// the same bits, column-major and row-major, at orders within one batch and across several.
///
/// # Panics
///
/// When two calls differ.
#[track_caller]
pub fn potrf_leaf_is_reproducible<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(61);
	let ns: &[usize] = if cfg!(miri) { &[9] } else { &[9, 33, 64, 100] };
	for &n in ns {
		let vals = hermitian::<T>(&mut rng, n);
		for layout in [(1, n as isize), (n as isize, 1)] {
			let (r1, first) = factor(
				backend,
				Entry::Run,
				&vals,
				n,
				layout,
				&Regularization::default(),
			);
			let (r2, again) = factor(
				backend,
				Entry::Run,
				&vals,
				n,
				layout,
				&Regularization::default(),
			);
			let bits = |s: &Strided<T>| -> Vec<(u64, u64)> {
				(0..n)
					.flat_map(|j| (j..n).map(move |i| (i, j)))
					.map(|(i, j)| {
						let (re, im) = s.get(i, j).to_parts();
						(re.to_bits(), im.to_bits())
					})
					.collect()
			};
			assert!(
				r1 == r2 && bits(&first) == bits(&again),
				"{name} {n}x{n} {layout:?}: the result changed between calls"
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
pub fn potrf_leaf_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	for (n, rs, cs) in [
		(0, 1, 0),
		(2, 1, 2),
		(9, 9, 1),
		(64, -64, 1),
		(65, 65, 1),
		(32, 1, -32),
	] {
		let call = PotrfLeafCall::new(n, rs, cs);
		for par in pars {
			let p = backend.potrf_leaf_plan(call, par);
			assert!(
				p == backend.potrf_leaf_plan(call, par),
				"{call:?} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.potrf_leaf_estimate(&p);
			assert!(
				e.width == 1,
				"{call:?} {par:?}: the leaf runs at width {}",
				e.width
			);
			assert!(
				e == backend.potrf_leaf_estimate(&p),
				"{call:?} {par:?}: two estimates of one plan differ"
			);
			assert!(
				potrf_leaf_stack(backend, &p) == potrf_leaf_stack(backend, &p),
				"{call:?} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// Validation before writing (§5.4), as [`super::trsm_run_checks_its_inputs`] checks for the
/// solve: [`Backend::potrf_leaf_run`] panics, and leaves `a` as it was, on a view of another
/// order or other strides than the plan's call, on a `par` of another shape, and on an empty
/// stack when the plan needs scratch; with the right inputs it runs.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn potrf_leaf_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let n = 40;
	let name = core::any::type_name::<T>();
	let mut rng = Rng(67);
	let vals = hermitian::<T>(&mut rng, 2 * n);
	let before = Mat::<T>::from_fn(2 * n, 2 * n, |i, j| {
		if i >= j {
			vals[i + 2 * n * j]
		} else {
			vals[j + 2 * n * i].conj()
		}
	});
	// runs `plan` on the leading `order x order` block, transposed when `row_major`, with the
	// plan's scratch or, when `empty`, an empty stack; returns whether it panicked and the block
	let attempt = |plan: &B::PotrfLeafPlan,
	               order: usize,
	               empty: bool,
	               row_major: bool,
	               par: Par<'_>| {
		let mut a = before.as_ref().submatrix(0, 0, order, order).to_owned();
		let mut t = before
			.as_ref()
			.submatrix(0, 0, order, order)
			.transpose()
			.to_owned();
		let req = potrf_leaf_stack(backend, plan);
		let mut buf = MemBuffer::new(req);
		let len = if empty { 0 } else { req.size_bytes() };
		let r = catch_unwind(AssertUnwindSafe(|| {
			let view = if row_major {
				t.as_mut().transpose_mut().as_dyn_stride_mut()
			} else {
				a.as_mut().as_dyn_stride_mut()
			};
			backend.potrf_leaf_run(
				plan,
				view,
				Regularization::default(),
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
		.submatrix(0, 0, n, n)
		.to_owned()
		.col_stride();
	let call = PotrfLeafCall::new(n, 1, cs);

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.potrf_leaf_plan(call, ParShape::team(2));
		let (panicked, a) = attempt(&plan, n, false, false, Par::Seq);
		assert!(
			panicked && unchanged(&a),
			"{name}: a team plan run on Par::Seq"
		);
		let plan = backend.potrf_leaf_plan(call, ParShape::Seq);
		let (panicked, a) =
			with_team(2, |par| attempt(&plan, n, false, false, par));
		assert!(
			panicked && unchanged(&a),
			"{name}: a Seq plan run on a team"
		);
	}

	let plan = backend.potrf_leaf_plan(call, ParShape::Seq);
	let (panicked, a) = attempt(&plan, n / 2, false, false, Par::Seq);
	assert!(panicked && unchanged(&a), "{name}: a view of another order");
	let (panicked, a) = attempt(&plan, n, false, true, Par::Seq);
	assert!(panicked && unchanged(&a), "{name}: a view of other strides");
	if potrf_leaf_stack(backend, &plan).size_bytes() != 0 {
		let (panicked, a) = attempt(&plan, n, true, false, Par::Seq);
		assert!(
			panicked && unchanged(&a),
			"{name}: an empty stack for a plan with scratch"
		);
	}
	let (panicked, a) = attempt(&plan, n, false, false, Par::Seq);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&a), "{name}: the right inputs did not write");
}
