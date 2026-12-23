//! The checks of the triangular solve ([`Backend::trsm_run`], #66), in the form of the matrix
//! product's.
//!
//! The residual bound and the triangles are described in the [suite's
//! documentation](crate::conformance).

use super::{C, Rng, Scalar, abs, trsm_stack};
use crate::backend::{Backend, TrsmCall};
use crate::trsm::{Triangular, trsm_scratch, trsm_with_scratch};
use crate::{Conj, Mat, Par, ParShape};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec::Vec;
#[cfg(feature = "threadteam")]
use colmat_base::test_support::team_widths;
use colmat_base::test_support::{Strided, layouts};
use dyn_stack::{MemBuffer, MemStack};

/// How a solve reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::trsm_run`] on a lower triangle, with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::trsm_run_alloc`] on a lower triangle.
	RunAlloc,
	/// The driver, [`trsm_with_scratch`], on any triangle, with a stack of exactly
	/// [`trsm_scratch`].
	Driver,
}

const TRIANGULARS: [Triangular; 4] = [
	Triangular::Lower,
	Triangular::UnitLower,
	Triangular::Upper,
	Triangular::UnitUpper,
];

/// Whether the solve reads `(i, j)` of `A`.
fn read(triangular: Triangular, i: usize, j: usize) -> bool {
	match triangular {
		Triangular::Lower => i >= j,
		Triangular::UnitLower => i > j,
		Triangular::Upper => i <= j,
		Triangular::UnitUpper => i < j,
	}
}

/// The entries of a diagonally dominant `triangular` matrix of order `n`, column-major: NaN
/// wherever the solve must not read.
fn triangle<T: Scalar>(
	rng: &mut Rng,
	n: usize,
	triangular: Triangular,
) -> Vec<T> {
	let nan = T::from_parts(f64::NAN, f64::NAN);
	let scale = 1.0 / n.max(1) as f64;
	(0..n * n)
		.map(|ij| {
			let (i, j) = (ij % n, ij / n);
			if !read(triangular, i, j) {
				return nan;
			}
			let (re, im) = (rng.next(), rng.next());
			if i == j {
				// a real part between 1 and 2 in modulus
				let sign = if re < 0.0 { -1.0 } else { 1.0 };
				T::from_parts(sign * (2.0 + re.abs()) - sign, im)
			} else {
				T::from_parts(re * scale, im * scale)
			}
		})
		.collect()
}

/// The value of `op(A)` at `(i, j)`, `a(i, j)` reading `A`: one on the diagonal of a unit
/// triangle, zero outside the triangle.
fn op_entry<T: Scalar>(
	triangular: Triangular,
	conj: Conj,
	a: impl Fn(usize, usize) -> T,
	i: usize,
	j: usize,
) -> (f64, f64) {
	if i == j && triangular.is_unit() {
		return (1.0, 0.0);
	}
	if !read(triangular, i, j) {
		return (0.0, 0.0);
	}
	let (re, im) = a(i, j).to_parts();
	if conj.is_conj() { (re, -im) } else { (re, im) }
}

/// One case of the residual checks of the triangular solve: what a [`TrsmBound`] exception
/// is chosen by.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct TrsmCase {
	/// The order of the triangle.
	pub n: usize,
	/// The number of right-hand sides.
	pub k: usize,
	/// The triangle solved with.
	pub triangular: Triangular,
	/// Whether the triangle is conjugated.
	pub conj: Conj,
	/// The width the solve runs on: 1 for `Par::Seq`, otherwise the size of the team.
	pub width: usize,
}

impl TrsmCase {
	/// A case of `n x n` triangle and `k` right-hand sides, solved with `triangular`, conjugated
	/// or not, on `width` (1 for `Par::Seq`).
	pub fn new(
		n: usize,
		k: usize,
		triangular: Triangular,
		conj: Conj,
		width: usize,
	) -> Self {
		Self {
			n,
			k,
			triangular,
			conj,
			width,
		}
	}
}

/// An exception of a [`TrsmBound`]: the margin of the cases it gives one for, and why.
#[derive(Clone, Copy, Debug)]
struct TrsmException {
	reason: &'static str,
	c: fn(&TrsmCase) -> Option<f64>,
}

/// The margin `c` of the residual bound of the triangular solve, per case (see the [suite's
/// documentation](crate::conformance)).
///
/// The default gives every case `c = 2·(n + 2)`. A backend that is documented to need a larger
/// bound on some cases states each such exception with [`TrsmBound::with_exception`], its reason
/// included, and passes the bound to [`trsm_matches_the_reference_with`] and
/// [`trsm_is_within_the_bound_across_widths_with`] (or to
/// [`backend_conformance_tests!`](crate::backend_conformance_tests)). An exception can only raise
/// the margin, and the checks print how many cases each one covered, so a looser check is
/// never silent.
///
/// ```
/// use colmat_primitives::conformance::{TrsmBound, TrsmCase};
///
/// // e.g. a backend whose blocked solve rounds twice per block above order 128
/// let bound = TrsmBound::default().with_exception(
///     "two roundings per block above order 128 (documented in MyBackend::trsm_run)",
///     |case: &TrsmCase| (case.n > 128).then_some(4.0 * (case.n as f64 + 2.0)),
/// );
/// # let _ = bound;
/// ```
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct TrsmBound {
	exceptions: Vec<TrsmException>,
}

impl TrsmBound {
	/// The default margin of a solve of order `n`: `2·(n + 2)`.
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
		c: fn(&TrsmCase) -> Option<f64>,
	) -> Self {
		assert!(
			!reason.trim().is_empty(),
			"a trsm bound exception needs its reason"
		);
		self.exceptions.push(TrsmException { reason, c });
		self
	}

	/// The margin of `case`, and the reason of the exception that gave it, if one did.
	///
	/// # Panics
	///
	/// When an exception gives a margin that is not finite or is below
	/// [`TrsmBound::default_c`]: an exception raises the margin, it does not lower it.
	pub fn c(&self, case: &TrsmCase) -> (f64, Option<&'static str>) {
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

/// How many cases each exception covered, by reason.
#[derive(Default)]
struct Tally(BTreeMap<&'static str, usize>);

impl Tally {
	fn add(&mut self, reason: Option<&'static str>) {
		if let Some(reason) = reason {
			*self.0.entry(reason).or_default() += 1;
		}
	}

	fn print(&self, check: &str) {
		for (reason, cases) in &self.0 {
			std::println!(
				"{check}: {cases} cases under the exception \"{reason}\""
			);
		}
	}
}

/// The residual `(op(A)·X̂ - B)_ij` and its bound with the margin `c` (see the [suite's
/// documentation](crate::conformance)).
/// Not part of the suite's interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn trsm_residual<T: Scalar>(
	triangular: Triangular,
	conj: Conj,
	n: usize,
	a: impl Fn(usize, usize) -> T,
	x: impl Fn(usize) -> T,
	b: T,
	i: usize,
	c: f64,
) -> (f64, f64) {
	let mut acc = (0.0, 0.0);
	let mut mag = 0.0;
	// Only the triangle's columns of row `i` can be nonzero; the others were skipped as zeros,
	// so the sums, taken in the same order, keep their bits.
	let terms = match triangular {
		Triangular::Lower | Triangular::UnitLower => 0..(i + 1).min(n),
		Triangular::Upper | Triangular::UnitUpper => i..n,
	};
	for p in terms {
		let ap = op_entry(triangular, conj, &a, i, p);
		if ap == (0.0, 0.0) {
			continue;
		}
		let xp = x(p).to_parts();
		acc.0 += ap.0 * xp.0 - ap.1 * xp.1;
		acc.1 += ap.0 * xp.1 + ap.1 * xp.0;
		mag += abs(ap) * abs(xp);
	}
	close_residual(acc, mag, b, c)
}

/// The residual and its bound from the sum `acc` of a row's products and the sum `mag` of their
/// moduli.
fn close_residual<T: Scalar>(acc: C, mag: f64, b: T, c: f64) -> (f64, f64) {
	let b = b.to_parts();
	let res = abs((acc.0 - b.0, acc.1 - b.1));
	let mut bound = c * T::EPS * (mag + abs(b));
	if T::EPS == f64::EPSILON {
		bound *= 2.0;
	}
	if !T::IS_REAL {
		bound *= 2.0;
	}
	(res, bound)
}

/// `op(A)` of a solve, column-major, as separate `f64` parts with the modulus of every element.
struct OpParts {
	triangular: Triangular,
	n: usize,
	re: Vec<f64>,
	im: Vec<f64>,
	modulus: Vec<f64>,
}

impl OpParts {
	fn new<T: Scalar>(
		triangular: Triangular,
		conj: Conj,
		n: usize,
		a: impl Fn(usize, usize) -> T,
	) -> Self {
		let parts = || {
			(0..n * n).map(|ip| op_entry(triangular, conj, &a, ip % n, ip / n))
		};
		Self {
			triangular,
			n,
			re: parts().map(|v| v.0).collect(),
			im: parts().map(|v| v.1).collect(),
			modulus: parts().map(abs).collect(),
		}
	}

	/// [`trsm_residual`] of every row of one column of the solution, bit for bit: the same sums
	/// in the same order, taken along the columns of the triangle.
	fn residuals<T: Scalar>(
		&self,
		x: &[T],
		b: &[T],
		c: f64,
	) -> Vec<(f64, f64)> {
		let n = self.n;
		let (mut re, mut im, mut mag) = (
			alloc::vec![0.0; n],
			alloc::vec![0.0; n],
			alloc::vec![0.0; n],
		);
		for (p, xp) in x.iter().enumerate() {
			let xp = xp.to_parts();
			let x_abs = abs(xp);
			// the rows whose sum has a term in column `p`
			let rows = if self.triangular.is_lower() {
				p..n
			} else {
				0..p + 1
			};
			let col = rows.start + n * p..rows.end + n * p;
			let a = self.re[col.clone()]
				.iter()
				.zip(&self.im[col.clone()])
				.zip(&self.modulus[col]);
			let sums = re[rows.clone()]
				.iter_mut()
				.zip(&mut im[rows.clone()])
				.zip(&mut mag[rows]);
			for (((re, im), mag), ((ar, ai), a_abs)) in sums.zip(a) {
				*re += ar * xp.0 - ai * xp.1;
				*im += ar * xp.1 + ai * xp.0;
				*mag += a_abs * x_abs;
			}
		}
		(0..n)
			.map(|i| close_residual((re[i], im[i]), mag[i], b[i], c))
			.collect()
	}
}

/// The column stride, in elements, of a right-hand side whose columns all start in one L1 set
/// (4 KiB apart): the stride that a plan that stages copies away from (§12 row 16).
fn aliased_stride<T>() -> isize {
	(4096 / core::mem::size_of::<T>()) as isize
}

/// Runs the solve with the `triangular` part of a strided `A` against a strided `B` of the given
/// layouts, and checks every element's residual with the margin `bound` gives the case, and the
/// padding of both buffers. Returns the reason of the exception that gave the margin, if one did.
#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check<T: Scalar, B: Backend<T>>(
	backend: &B,
	bound: &TrsmBound,
	entry: Entry,
	rng: &mut Rng,
	(n, k): (usize, usize),
	(la, lb): ((isize, isize), (isize, isize)),
	triangular: Triangular,
	conj: Conj,
) -> Option<&'static str> {
	let pad = T::from_parts(7.25, -3.5);
	let a_vals = triangle::<T>(rng, n, triangular);
	let b_vals: Vec<T> = (0..n * k).map(|_| rng.scalar()).collect();
	let a = Strided::new(n, n, la, pad, |i, j| a_vals[i + n * j]);
	let mut b = Strided::new(n, k, lb, pad, |i, j| b_vals[i + n * j]);
	match entry {
		Entry::Run | Entry::RunAlloc => {
			let view = b.view_mut();
			let call = TrsmCall::new(
				n,
				k,
				triangular.is_unit(),
				view.row_stride(),
				view.col_stride(),
			);
			let plan = backend.trsm_plan(call, ParShape::Seq);
			if entry == Entry::Run {
				let mut buf = MemBuffer::new(trsm_stack(backend, &plan));
				backend.trsm_run(
					&plan,
					a.view(),
					conj,
					view,
					Par::Seq,
					MemStack::new(&mut buf),
				);
			} else {
				backend.trsm_run_alloc(&plan, a.view(), conj, view, Par::Seq);
			}
		},
		Entry::Driver => {
			let mut buf = MemBuffer::new(
				trsm_scratch(backend, triangular, n, k, lb, ParShape::Seq)
					.caller_backed(1),
			);
			trsm_with_scratch(
				backend,
				a.view(),
				triangular,
				conj,
				b.view_mut(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
		},
	}
	let case = TrsmCase {
		n,
		k,
		triangular,
		conj,
		width: 1,
	};
	let (c, reason) = bound.c(&case);
	let ctx = format!(
		"{entry:?} {} {n}x{k} {triangular:?} {la:?} {lb:?} {conj:?} c = {c} ({})",
		core::any::type_name::<T>(),
		reason.unwrap_or("the default")
	);
	let op = OpParts::new(triangular, conj, n, |r, c| a_vals[r + n * c]);
	for j in 0..k {
		// the solution's column, read from its buffer once rather than once per term
		let x: Vec<T> = (0..n).map(|p| b.get(p, j)).collect();
		let residuals = op.residuals(&x, &b_vals[n * j..n * (j + 1)], c);
		for (i, (res, bound)) in residuals.into_iter().enumerate() {
			assert!(
				res <= bound,
				"{ctx}: ({i}, {j}) residual {res:e} > {bound:e} (a NaN is a read outside the \
				 triangle)"
			);
		}
	}
	a.assert_padding_untouched(&ctx);
	b.assert_padding_untouched(&ctx);
	reason
}

/// The orders and right-hand sides of [`trsm_matches_the_reference`]: empty, one, the base
/// cases of order at most 4, orders the recursion cuts once or more, more than 64 right-hand
/// sides (the column split), and, without Miri, an order above 128.
fn shapes() -> Vec<(usize, usize)> {
	let mut s = alloc::vec![
		(0, 3),
		(3, 0),
		(1, 1),
		(2, 2),
		(3, 5),
		(4, 3),
		(5, 1),
		(9, 13),
		(17, 5)
	];
	if !cfg!(miri) {
		s.extend([(16, 7), (33, 20), (40, 70), (130, 6)]);
	}
	s
}

/// The residual of the triangular solve, element by element (see the [suite's
/// documentation](crate::conformance)): through the driver, one layout pair in seven of every
/// shape, with the four triangles in turn and both conjugations; through [`Backend::trsm_run`] and
/// [`Backend::trsm_run_alloc`] alternately, one pair in three of those, on a lower or unit lower
/// triangle. A right-hand side of order 40 whose columns are 4 KiB apart (the stride a staging plan
/// copies away from) goes through every entry and triangle. Under Miri, each layout of `B` once per
/// shape, through the driver, and four of them through `trsm_run`; the right-hand side 4 KiB apart
/// has order 16 and 24 columns, the smallest that is staged.
///
/// # Panics
///
/// On the first element out of its bound (which a read outside the triangle causes).
#[track_caller]
pub fn trsm_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	trsm_matches_the_reference_with::<T, B>(backend, &TrsmBound::default());
}

/// [`trsm_matches_the_reference`] with the margins of `bound`; prints how many cases each of its
/// exceptions covered.
///
/// # Panics
///
/// On the first element out of its bound, or on an exception below the default margin.
#[track_caller]
pub fn trsm_matches_the_reference_with<T: Scalar, B: Backend<T>>(
	backend: &B,
	bound: &TrsmBound,
) {
	let mut tally = Tally::default();
	let mut rng = Rng(0x75);
	let conj = |t: usize| if t & 1 == 0 { Conj::No } else { Conj::Yes };
	for (n, k) in shapes() {
		let (la, lb) = (layouts(n, n), layouts(n, k));
		if cfg!(miri) {
			for t in 0..lb.len() {
				let lay = (la[(5 * t) % la.len()], lb[t]);
				tally.add(check(
					backend,
					bound,
					Entry::Driver,
					&mut rng,
					(n, k),
					lay,
					TRIANGULARS[t % 4],
					conj(t / 4),
				));
				if t % 4 == 0 {
					tally.add(check(
						backend,
						bound,
						Entry::Run,
						&mut rng,
						(n, k),
						lay,
						Triangular::UnitLower,
						conj(t / 8),
					));
				}
			}
			continue;
		}
		let mut idx = 0usize;
		for a in &la {
			for b in &lb {
				idx += 1;
				if !idx.is_multiple_of(7) {
					continue;
				}
				let turn = idx / 7;
				let mut runs =
					alloc::vec![(Entry::Driver, TRIANGULARS[turn % 4])];
				if turn.is_multiple_of(3) {
					let entry = if turn.is_multiple_of(6) {
						Entry::RunAlloc
					} else {
						Entry::Run
					};
					runs.push((entry, TRIANGULARS[(turn / 3) % 2]));
				}
				for (entry, triangular) in runs {
					for t in 0..2 {
						tally.add(check(
							backend,
							bound,
							entry,
							&mut rng,
							(n, k),
							(*a, *b),
							triangular,
							conj(t),
						));
					}
				}
			}
		}
	}
	// columns 4 KiB apart: a plan that stages copies them. Under Miri, the smallest such solve
	// the recursion cuts: 16 rows (`stage::MIN_ROWS`) and 24 columns, the fewest whose lines
	// share one L1 set often enough to stage (`stage::MIN_LINES_PER_SET`).
	let (n, k) = if cfg!(miri) { (16, 24) } else { (40, 30) };
	let aliased = (1, aliased_stride::<T>());
	for (t, triangular) in TRIANGULARS.into_iter().enumerate() {
		for entry in [Entry::Driver, Entry::Run, Entry::RunAlloc] {
			if entry != Entry::Driver && !triangular.is_lower() {
				continue;
			}
			tally.add(check(
				backend,
				bound,
				entry,
				&mut rng,
				(n, k),
				((1, n as isize), aliased),
				triangular,
				conj(t),
			));
		}
	}
	tally.print(&format!(
		"trsm_matches_the_reference {}",
		core::any::type_name::<T>()
	));
}

/// A plan of the triangular solve is a function of the call and the `ParShape`, as
/// [`super::gemm_plan_is_a_function_of_its_inputs`] checks for the product.
///
/// # Panics
///
/// When two plans of the same inputs differ, or an estimate's width is out of range.
#[track_caller]
pub fn trsm_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	let aliased = aliased_stride::<T>();
	for (n, k, unit, rs, cs) in [
		(2, 2, false, 1, 2),
		(3, 5, true, 5, 1),
		(40, 30, false, 1, aliased),
		(100, 300, true, 1, 100),
		(300, 200, false, -1, 300),
	] {
		let call = TrsmCall::new(n, k, unit, rs, cs);
		for par in pars {
			let p = backend.trsm_plan(call, par);
			assert!(
				p == backend.trsm_plan(call, par),
				"{call:?} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.trsm_estimate(&p);
			assert!(
				(1..=par.degree()).contains(&e.width),
				"{call:?} {par:?}: the estimate's width {} is not in 1..={}",
				e.width,
				par.degree()
			);
			assert!(
				e == backend.trsm_estimate(&p),
				"{call:?} {par:?}: two estimates of one plan differ"
			);
			assert!(
				trsm_stack(backend, &p) == trsm_stack(backend, &p),
				"{call:?} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// The orders and right-hand sides of the team checks: an order above 128 whose products run on
/// the team, solves of order at most 128 with many right-hand sides (the flat split and the
/// halving), one of them with columns 4 KiB apart, and an order that is not a power of two.
#[doc(hidden)]
pub fn trsm_team_shapes() -> Vec<(usize, usize)> {
	alloc::vec![(256, 128), (100, 600), (64, 2000), (130, 300)]
}

/// `X̂` of `op(A)·X = B` for `A` the lower triangle of `a` (unit when `unit`), conjugated, on
/// `Par::Seq` (`width` 1) or a team of `width`, through the driver: with `stacked`,
/// [`trsm_with_scratch`] with a stack of exactly [`trsm_scratch`] ([`Backend::trsm_run`]);
/// otherwise [`crate::trsm::trsm_with_conj`] ([`Backend::trsm_run_alloc`]). With `aliased`, `B`'s
/// columns are 4 KiB apart.
#[cfg(feature = "threadteam")]
fn team_trsm<T: Scalar, B: Backend<T>>(
	backend: &B,
	a: &Mat<T>,
	b: &Mat<T>,
	width: usize,
	stacked: bool,
	aliased: bool,
) -> Mat<T> {
	use colmat_base::utils::team::with_team;
	let (n, k) = (b.nrows(), b.ncols());
	let ld = if aliased {
		aliased_stride::<T>() as usize
	} else {
		n
	};
	let mut buf = Mat::<T>::zeros(ld.max(n), k);
	let mut x = buf.as_mut().subrows_mut(0, n);
	x.copy_from(b);
	let triangular = Triangular::Lower;
	let go = |par: Par<'_>| {
		if stacked {
			let mut mem = MemBuffer::new(
				trsm_scratch(
					backend,
					triangular,
					n,
					k,
					(x.row_stride(), x.col_stride()),
					par.shape(),
				)
				.caller_backed(par.degree()),
			);
			trsm_with_scratch(
				backend,
				a,
				triangular,
				Conj::Yes,
				x.as_mut(),
				par,
				MemStack::new(&mut mem),
			);
		} else {
			crate::trsm::trsm_with_conj(
				backend,
				a,
				triangular,
				Conj::Yes,
				x.as_mut(),
				par,
			);
		}
	};
	let mut go = go;
	if width == 1 {
		go(Par::Seq);
	} else {
		with_team(width, go);
	}
	x.to_owned()
}

/// A diagonally dominant lower triangle of order `n` (as [`triangle`]), NaN above the diagonal.
#[cfg(feature = "threadteam")]
fn lower<T: Scalar>(rng: &mut Rng, n: usize) -> Mat<T> {
	let vals = triangle::<T>(rng, n, Triangular::Lower);
	Mat::from_fn(n, n, |i, j| vals[i + n * j])
}

/// Run-to-run reproducibility of the triangular solve (§5.5): two calls at the same width,
/// `Par::Seq` or a team of 2 to 8, give the same bits, through both entries. The stacked entry
/// takes exactly [`trsm_scratch`], so this also checks that the plan's scratch holds everything
/// the parts that run side by side take.
///
/// # Panics
///
/// When two calls at one width differ, or a stack of the plan's scratch is too short.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn trsm_is_reproducible_per_width<T: Scalar, B: Backend<T>>(backend: &B) {
	let mut rng = Rng(47);
	let name = core::any::type_name::<T>();
	for (s, (n, k)) in trsm_team_shapes().into_iter().enumerate() {
		let a = lower::<T>(&mut rng, n);
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let aliased = s == 1;
		for width in team_widths() {
			for stacked in [false, true] {
				let first = team_trsm(backend, &a, &b, width, stacked, aliased);
				let again = team_trsm(backend, &a, &b, width, stacked, aliased);
				assert!(
					first == again,
					"{name} {n}x{k} width {width} stacked {stacked}: the result changed \
					 between calls"
				);
			}
		}
	}
}

/// Across widths only the error bound is guaranteed (§5.3, §5.5): every width, through both
/// entries, is within the residual bound on every element. Prints how many elements differ from
/// `Par::Seq`.
///
/// # Panics
///
/// On the first element out of its bound.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn trsm_is_within_the_bound_across_widths<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	trsm_is_within_the_bound_across_widths_with::<T, B>(
		backend,
		&TrsmBound::default(),
	);
}

/// [`trsm_is_within_the_bound_across_widths`] with the margins of `bound`; prints how many cases
/// each of its exceptions covered.
///
/// # Panics
///
/// On the first element out of its bound, or on an exception below the default margin.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn trsm_is_within_the_bound_across_widths_with<T: Scalar, B: Backend<T>>(
	backend: &B,
	bound: &TrsmBound,
) {
	let mut tally = Tally::default();
	let mut rng = Rng(53);
	let name = core::any::type_name::<T>();
	for (s, (n, k)) in trsm_team_shapes().into_iter().enumerate() {
		let a = lower::<T>(&mut rng, n);
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		let aliased = s == 1;
		let op =
			OpParts::new(Triangular::Lower, Conj::Yes, n, |r, c| a[(r, c)]);
		let seq = team_trsm(backend, &a, &b, 1, false, aliased);
		for width in team_widths() {
			for stacked in [false, true] {
				let got = team_trsm(backend, &a, &b, width, stacked, aliased);
				let (c, reason) = bound.c(&TrsmCase {
					n,
					k,
					triangular: Triangular::Lower,
					conj: Conj::Yes,
					width,
				});
				tally.add(reason);
				let mut differ = 0usize;
				for j in 0..k {
					let x: Vec<T> = (0..n).map(|p| got[(p, j)]).collect();
					let rhs: Vec<T> = (0..n).map(|p| b[(p, j)]).collect();
					let residuals = op.residuals(&x, &rhs, c);
					for (i, (res, bound)) in residuals.into_iter().enumerate() {
						assert!(
							res <= bound,
							"{name} {n}x{k} width {width} stacked {stacked} c = {c} ({}) ({i}, \
							 {j}): {res} > {bound}",
							reason.unwrap_or("the default")
						);
						differ += usize::from(got[(i, j)] != seq[(i, j)]);
					}
				}
				if differ > 0 {
					std::println!(
						"{name} {n}x{k} width {width} stacked {stacked}: {differ} elements differ \
						 from Par::Seq"
					);
				}
			}
		}
	}
	tally.print(&format!("trsm_is_within_the_bound_across_widths {name}"));
}

/// Validation before writing (§5.4), as [`super::gemm_run_checks_its_inputs`] checks for the
/// product: [`Backend::trsm_run`] panics, and leaves `B` as it was, when `par` is not of the
/// plan's shape, when the views are not of the plan's call (another order, or a right-hand side
/// of other strides), and when the stack is empty while the plan needs scratch; with the right
/// inputs it runs. The driver panics on a triangle that is not square and on a right-hand side
/// of another number of rows.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn trsm_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let (n, k) = (128, 128);
	let mut rng = Rng(59);
	let vals = triangle::<T>(&mut rng, n, Triangular::Lower);
	let a = Mat::<T>::from_fn(n, n, |i, j| vals[i + n * j]);
	// `before` has twice the rows, so that a transposed view of it gives other strides
	let before = Mat::<T>::from_fn(2 * n, k, |_, _| rng.scalar());
	// runs `plan` on the leading `order x order` block of `A` and `order` rows of `B`, with the
	// plan's scratch or, when `empty`, an empty stack, `B` row-major when `row_major`; returns
	// whether it panicked, and `B`
	let attempt = |plan: &B::TrsmPlan,
	               order: usize,
	               empty: bool,
	               row_major: bool,
	               par: Par<'_>| {
		let mut b = before.as_ref().subrows(0, order).to_owned();
		let mut t = before.as_ref().subrows(0, order).transpose().to_owned();
		let req = trsm_stack(backend, plan);
		let mut buf = MemBuffer::new(req);
		let len = if empty { 0 } else { req.size_bytes() };
		let tri = a.as_ref().submatrix(0, 0, order, order).as_dyn_stride();
		let r = catch_unwind(AssertUnwindSafe(|| {
			let rhs = if row_major {
				t.as_mut().transpose_mut().as_dyn_stride_mut()
			} else {
				b.as_mut().as_dyn_stride_mut()
			};
			backend.trsm_run(
				plan,
				tri,
				Conj::No,
				rhs,
				par,
				MemStack::new(&mut buf[..len]),
			)
		}));
		let out = if row_major {
			t.transpose().to_owned()
		} else {
			b
		};
		(r.is_err(), out)
	};
	let name = core::any::type_name::<T>();
	let call = TrsmCall::new(n, k, false, 1, n as isize);
	let unchanged = |b: &Mat<T>| *b == before.as_ref().subrows(0, b.nrows());

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.trsm_plan(call, ParShape::team(4));
		let (panicked, b) = attempt(&plan, n, false, false, Par::Seq);
		assert!(
			panicked && unchanged(&b),
			"{name}: a team plan run on Par::Seq"
		);

		let plan = backend.trsm_plan(call, ParShape::Seq);
		let (panicked, b) =
			with_team(2, |par| attempt(&plan, n, false, false, par));
		assert!(
			panicked && unchanged(&b),
			"{name}: a Seq plan run on a team"
		);
	}

	let plan = backend.trsm_plan(call, ParShape::Seq);

	let (panicked, b) = attempt(&plan, n / 2, false, false, Par::Seq);
	assert!(panicked && unchanged(&b), "{name}: views of another call");

	let (panicked, b) = attempt(&plan, n, false, true, Par::Seq);
	assert!(
		panicked && unchanged(&b),
		"{name}: a right-hand side of other strides"
	);

	let widths: &[usize] = if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	};
	for &width in widths {
		let run = |par: Par<'_>| {
			let plan = backend.trsm_plan(call, par.shape());
			if trsm_stack(backend, &plan).size_bytes() == 0 {
				return None;
			}
			Some(attempt(&plan, n, true, false, par))
		};
		#[cfg(feature = "threadteam")]
		let empty = if width == 1 {
			run(Par::Seq)
		} else {
			colmat_base::utils::team::with_team(width, run)
		};
		#[cfg(not(feature = "threadteam"))]
		let empty = run(Par::Seq);
		if let Some((panicked, b)) = empty {
			assert!(
				panicked && unchanged(&b),
				"{name}: an empty stack for a plan with scratch, at width {width}"
			);
		}
	}

	let (panicked, b) = attempt(&plan, n, false, false, Par::Seq);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&b), "{name}: the right inputs did not write");

	let r = catch_unwind(AssertUnwindSafe(|| {
		let mut x = Mat::<T>::zeros(n, k);
		crate::trsm::trsm(
			backend,
			Mat::<T>::zeros(n, n + 1),
			Triangular::Lower,
			&mut x,
			Par::Seq,
		);
	}));
	assert!(
		r.is_err(),
		"{name}: the driver ran a triangle that is not square"
	);
	let r = catch_unwind(AssertUnwindSafe(|| {
		let mut x = Mat::<T>::zeros(n + 1, k);
		crate::trsm::trsm(backend, &a, Triangular::Upper, &mut x, Par::Seq);
	}));
	assert!(
		r.is_err(),
		"{name}: the driver ran a right-hand side of another number of rows"
	);
}
