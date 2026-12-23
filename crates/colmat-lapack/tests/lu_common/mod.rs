//! The checks of the LU driver (#88), generic over the backend: `colmat-lapack`'s tests run them
//! on `GenericBackend`, `colmat-core`'s on `NativeBackend` (which `colmat-lapack` does not depend
//! on).
#![allow(dead_code)]

use colmat_base::test_support::team_widths;
use colmat_base::{Mat, Par, ParShape};
use colmat_lapack::lu::{
	LuInfo, LuParams, LuPlan, leaf_width, lu_in_place, lu_in_place_scratch,
	lu_in_place_scratch_with, lu_in_place_with, lu_in_place_with_plan,
	lu_solve_in_place, lu_solve_in_place_scratch,
};
use colmat_primitives::Backend;
use colmat_primitives::conformance::{Rng, Scalar, abs};
use dyn_stack::{MemBuffer, MemStack};

/// A factorization: the info, the factor (column-major) and the permutation.
pub struct Factor<T> {
	pub info: LuInfo,
	pub lu: Mat<T>,
	pub perm: Vec<u32>,
	pub perm_inv: Vec<u32>,
}

/// `f` on `Par::Seq` (width 1) or a team of `width`.
pub fn on_width<R>(width: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
	if width == 1 {
		return f(Par::Seq);
	}
	#[cfg(feature = "threadteam")]
	{
		colmat_base::utils::team::with_team(width, f)
	}
	#[cfg(not(feature = "threadteam"))]
	{
		unreachable!("a team of {width} without threadteam")
	}
}

/// Factors `values` on a `Par` of `width` with `params`, with a stack of exactly the scratch the
/// query gives.
pub fn factor_with<T: Scalar, B: Backend<T>>(
	backend: &B,
	values: &Mat<T>,
	width: usize,
	params: &LuParams,
) -> Factor<T> {
	let (m, n) = (values.nrows(), values.ncols());
	let mut lu = values.clone();
	let mut perm = vec![0u32; m];
	let mut perm_inv = vec![0u32; m];
	let info = on_width(width, |par| {
		let view = lu.as_mut().as_dyn_stride_mut();
		let mut buf = MemBuffer::new(
			lu_in_place_scratch_with::<T, B>(
				backend,
				m,
				n,
				view.col_stride(),
				par.shape(),
				params,
			)
			.caller_backed(par.degree()),
		);
		let (info, p) = lu_in_place_with(
			backend,
			view,
			&mut perm,
			&mut perm_inv,
			par,
			MemStack::new(&mut buf),
			params,
		);
		assert!(p.len() == m);
		info
	});
	Factor {
		info,
		lu,
		perm,
		perm_inv,
	}
}

/// [`factor_with`] with the defaults.
pub fn factor<T: Scalar, B: Backend<T>>(
	backend: &B,
	values: &Mat<T>,
	width: usize,
) -> Factor<T> {
	factor_with(backend, values, width, &LuParams::default())
}

/// A matrix of entries within 1 in each part.
pub fn random<T: Scalar>(rng: &mut Rng, m: usize, n: usize) -> Mat<T> {
	Mat::from_fn(m, n, |_, _| rng.scalar())
}

/// The bits of a matrix.
pub fn bits<T: Scalar>(a: &Mat<T>) -> Vec<(u64, u64)> {
	(0..a.ncols())
		.flat_map(|j| (0..a.nrows()).map(move |i| (i, j)))
		.map(|(i, j)| {
			let (re, im) = a[(i, j)].to_parts();
			(re.to_bits(), im.to_bits())
		})
		.collect()
}

/// The scaling of the suite's bounds: doubled for `f64` and for complex scalars.
fn scaled<T: Scalar>(c: f64) -> f64 {
	let mut c = c;
	if T::EPS == f64::EPSILON {
		c *= 2.0;
	}
	if !T::IS_REAL {
		c *= 2.0;
	}
	c
}

/// `L`'s entry `(i, k)`: unit diagonal, zero above.
fn l_at<T: Scalar>(f: &Mat<T>, i: usize, k: usize) -> (f64, f64) {
	if i == k {
		(1.0, 0.0)
	} else if i > k {
		f[(i, k)].to_parts()
	} else {
		(0.0, 0.0)
	}
}

/// `U`'s entry `(k, j)`: zero below the diagonal.
fn u_at<T: Scalar>(f: &Mat<T>, k: usize, j: usize) -> (f64, f64) {
	if k <= j {
		f[(k, j)].to_parts()
	} else {
		(0.0, 0.0)
	}
}

/// Checks a factorization of `values`:
///
/// - `perm` is a permutation, `perm_inv` its inverse, and the parity of the transposition count
///   is the permutation's;
/// - every entry of `L` is within the bound partial pivoting gives (1 for a real scalar; `√2`
///   for a complex one, whose pivot has the largest `|re| + |im|`), up to rounding;
/// - `P·A - L·U` is within `c·ε·(|L|·|U|)` elementwise, `c = 2·(min(m, n) + 2)` doubled as the
///   suite doubles (the backward error of the factorization, Higham, *Accuracy and Stability of
///   Numerical Algorithms*, 2nd ed., Theorem 9.3).
#[track_caller]
pub fn check_factor<T: Scalar>(f: &Factor<T>, values: &Mat<T>, ctx: &str) {
	let (m, n) = (values.nrows(), values.ncols());
	let size = m.min(n);
	let mut seen = vec![false; m];
	for (i, &p) in f.perm.iter().enumerate() {
		let p = p as usize;
		assert!(p < m && !seen[p], "{ctx}: perm is not a permutation");
		seen[p] = true;
		assert!(
			f.perm_inv[p] as usize == i,
			"{ctx}: perm_inv is not perm's inverse"
		);
	}
	// the parity of the permutation, by its cycles
	let mut visited = vec![false; m];
	let mut odd = false;
	for i in 0..m {
		let mut len = 0;
		let mut j = i;
		while !visited[j] {
			visited[j] = true;
			j = f.perm[j] as usize;
			len += 1;
		}
		if len > 0 && len % 2 == 0 {
			odd = !odd;
		}
	}
	assert!(
		odd == (f.info.transposition_count % 2 == 1),
		"{ctx}: {} transpositions for a permutation of the other parity",
		f.info.transposition_count
	);
	let growth =
		if T::IS_REAL { 1.0 } else { 2f64.sqrt() } * (1.0 + 4.0 * T::EPS);
	for k in 0..size {
		for i in k + 1..m {
			let l = abs(f.lu[(i, k)].to_parts());
			assert!(l <= growth, "{ctx}: |L[{i}, {k}]| = {l} > {growth}");
		}
	}
	let c = scaled::<T>(2.0 * (size as f64 + 2.0));
	let got = residuals(f, values);
	for j in 0..n {
		for i in 0..m {
			let (res, mag) = got[i + m * j];
			let bound = c * T::EPS * mag;
			assert!(
				res <= bound,
				"{ctx}: ({i}, {j}) residual {res:e} > {bound:e}"
			);
		}
	}
}

/// The shapes of the factorization checks: empty, the leaf alone and around both leaf widths (8
/// and 16), several levels of the recursion, tall and wide.
pub fn shapes() -> Vec<(usize, usize)> {
	let mut s = vec![
		(0, 0),
		(0, 3),
		(3, 0),
		(1, 1),
		(5, 5),
		(8, 8),
		(9, 9),
		(16, 16),
		(17, 17),
		(40, 40),
		(33, 7),
		(7, 33),
	];
	if !cfg!(miri) {
		s.extend([
			(100, 100),
			(150, 60),
			(60, 150),
			(257, 257),
			(300, 129),
			(129, 300),
		]);
	}
	s
}

/// The factorization on `Par::Seq`, within the bound, on random matrices and on singular ones (a
/// zero column, two equal columns); a NaN column gives a permutation.
#[track_caller]
pub fn factors<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a01);
	for (m, n) in shapes() {
		let values = random::<T>(&mut rng, m, n);
		let f = factor(backend, &values, 1);
		check_factor(&f, &values, &format!("{name} {m}x{n}"));
		if m.min(n) < 3 {
			continue;
		}
		let j = m.min(n) / 2;
		let mut zero = values.clone();
		for i in 0..m {
			zero[(i, j)] = T::from_parts(0.0, 0.0);
		}
		let f = factor(backend, &zero, 1);
		check_factor(&f, &zero, &format!("{name} {m}x{n} zero column {j}"));
		let mut equal = values.clone();
		for i in 0..m {
			equal[(i, j)] = equal[(i, 0)];
		}
		let f = factor(backend, &equal, 1);
		check_factor(
			&f,
			&equal,
			&format!("{name} {m}x{n} column {j} = column 0"),
		);
		let mut nan = values.clone();
		for i in 0..m {
			nan[(i, j)] = T::from_parts(f64::NAN, 0.0);
		}
		let f = factor(backend, &nan, 1);
		let mut seen = vec![false; m];
		for &p in &f.perm {
			assert!(
				!seen[p as usize],
				"{name} {m}x{n} NaN column: not a permutation"
			);
			seen[p as usize] = true;
		}
	}
}

/// On teams of 2 to 8: within the bound at every width, the same bits twice at each width, and
/// the look-ahead taken at the widths where it pays; with it switched off, within the bound too.
#[track_caller]
pub fn factors_on_teams<T: Scalar, B: Backend<T>>(backend: &B) {
	use core::sync::atomic::{AtomicUsize, Ordering};
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a02);
	for (m, n) in [(200usize, 200usize), (513, 513), (600, 300)] {
		let values = random::<T>(&mut rng, m, n);
		for width in team_widths().filter(|&w| w > 1) {
			let ran: &'static AtomicUsize =
				Box::leak(Box::new(AtomicUsize::new(0)));
			let params = LuParams {
				lookahead_ran: Some(ran),
				..LuParams::default()
			};
			let f1 = factor_with(backend, &values, width, &params);
			let f2 = factor(backend, &values, width);
			let ctx = format!("{name} {m}x{n} on {width}");
			assert!(
				f1.info == f2.info && f1.perm == f2.perm,
				"{ctx}: the pivots changed between calls"
			);
			assert!(
				bits(&f1.lu) == bits(&f2.lu),
				"{ctx}: the factor changed between calls"
			);
			check_factor(&f1, &values, &ctx);
			if (m, n) == (513, 513) && width == 8 {
				assert!(
					ran.load(Ordering::Relaxed) > 0,
					"{ctx}: the look-ahead did not run"
				);
			}
			if width < 4 {
				assert!(
					ran.load(Ordering::Relaxed) == 0,
					"{ctx}: the look-ahead ran below 4"
				);
			}
			let off: &'static AtomicUsize =
				Box::leak(Box::new(AtomicUsize::new(0)));
			let params = LuParams {
				lookahead_off: true,
				lookahead_ran: Some(off),
			};
			let f = factor_with(backend, &values, width, &params);
			assert!(
				off.load(Ordering::Relaxed) == 0,
				"{ctx}: the look-ahead ran while off"
			);
			check_factor(&f, &values, &format!("{ctx} without the look-ahead"));
		}
	}
}

/// The solve: `A·X̂ - B` within `c·ε·(|L|·|U|·|X̂| + |B|)` elementwise, with `c = 8·(n + 2)`
/// (the factorization's and the two solves' errors), doubled as the suite doubles; on `Par::Seq`
/// and a team.
#[track_caller]
pub fn solves<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a03);
	let widths: &[usize] = if cfg!(feature = "threadteam") && !cfg!(miri) {
		&[1, 4]
	} else {
		&[1]
	};
	let shapes: &[(usize, usize)] = if cfg!(miri) {
		&[(9, 3)]
	} else {
		&[(9, 3), (100, 7), (257, 40)]
	};
	for &(n, k) in shapes {
		let values = random::<T>(&mut rng, n, n);
		let f = factor(backend, &values, 1);
		// `|L|·|U|`, the scale of the backward error
		let lu_abs = Mat::<f64>::from_fn(n, n, |i, j| {
			(0..=i.min(j))
				.map(|p| abs(l_at(&f.lu, i, p)) * abs(u_at(&f.lu, p, j)))
				.sum()
		});
		let b = random::<T>(&mut rng, n, k);
		for &width in widths {
			let mut x = b.clone();
			on_width(width, |par| {
				let perm = {
					colmat_base::perm::PermRef::new_checked(
						&f.perm,
						&f.perm_inv,
						n,
					)
				};
				let mut buf = MemBuffer::new(
					lu_solve_in_place_scratch::<u32, T, B>(
						backend,
						n,
						k,
						(x.row_stride(), x.col_stride()),
						par.shape(),
					)
					.caller_backed(par.degree()),
				);
				lu_solve_in_place(
					backend,
					f.lu.as_ref().as_dyn_stride(),
					perm,
					x.as_mut().as_dyn_stride_mut(),
					par,
					MemStack::new(&mut buf),
				)
			});
			let c = scaled::<T>(8.0 * (n as f64 + 2.0));
			for j in 0..k {
				for i in 0..n {
					let mut acc = (0.0, 0.0);
					let mut mag = 0.0;
					for p in 0..n {
						let a = values[(i, p)].to_parts();
						let xp = x[(p, j)].to_parts();
						acc.0 += a.0 * xp.0 - a.1 * xp.1;
						acc.1 += a.0 * xp.1 + a.1 * xp.0;
						mag += lu_abs[(f.perm_inv[i] as usize, p)] * abs(xp);
					}
					let bij = b[(i, j)].to_parts();
					let res = abs((acc.0 - bij.0, acc.1 - bij.1));
					let bound = c * T::EPS * (mag + abs(bij));
					assert!(
						res <= bound,
						"{name} {n}x{k} on {width}: ({i}, {j}) residual {res:e} > {bound:e}"
					);
				}
			}
		}
	}
}

/// The scratch query is a function of its inputs; an empty matrix asks for nothing.
pub fn scratch_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	for (m, n, s) in [
		(0usize, 0usize, 0isize),
		(40, 40, 40),
		(300, 300, 304),
		(300, 129, 300),
		(129, 300, 129),
	] {
		let a = lu_in_place_scratch::<T, B>(backend, m, n, s, ParShape::Seq);
		assert!(
			a == lu_in_place_scratch::<T, B>(backend, m, n, s, ParShape::Seq)
		);
	}
	assert!(
		lu_in_place_scratch::<T, B>(backend, 0, 0, 0, ParShape::Seq)
			== colmat_base::workspace::ScratchReq::EMPTY
	);
}

/// A row-major `a`, and a stack one byte short of the scratch, panic before `a` is written.
pub fn rejects_its_wrong_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a04);
	for n in [2usize, 40, 100] {
		let values = random::<T>(&mut rng, n, n);
		let mut perm = vec![0u32; n];
		let mut perm_inv = vec![0u32; n];
		let mut rm = values.transpose().to_owned();
		let mut buf = MemBuffer::new(
			lu_in_place_scratch::<T, B>(
				backend,
				n,
				n,
				n as isize,
				ParShape::Seq,
			)
			.caller_backed(1),
		);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			lu_in_place(
				backend,
				rm.as_mut().transpose_mut().as_dyn_stride_mut(),
				&mut perm,
				&mut perm_inv,
				Par::Seq,
				MemStack::new(&mut buf),
			);
		}));
		assert!(r.is_err(), "{name} {n}: a row-major matrix was taken");
		assert!(
			bits(&rm.transpose().to_owned()) == bits(&values),
			"{name} {n}: a row-major a was written"
		);

		let mut a = values.clone();
		let bytes = lu_in_place_scratch::<T, B>(
			backend,
			n,
			n,
			a.col_stride(),
			ParShape::Seq,
		)
		.caller_backed_bytes(1);
		let mut short = vec![core::mem::MaybeUninit::<u8>::uninit(); bytes - 1];
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			lu_in_place(
				backend,
				a.as_mut().as_dyn_stride_mut(),
				&mut perm,
				&mut perm_inv,
				Par::Seq,
				MemStack::new(&mut short),
			);
		}));
		assert!(r.is_err(), "{name} {n}: a short stack was taken");
		assert!(
			bits(&a) == bits(&values),
			"{name} {n}: a was written before the panic"
		);
	}
}

/// The leaf width the factorization uses for `T`.
pub fn leaf<T: Scalar>() -> usize {
	leaf_width::<T>()
}

/// `Seq` and teams of a few widths, with the host's dispatch costs.
fn bound_pars() -> Vec<ParShape> {
	#[allow(unused_mut)]
	let mut out = vec![ParShape::Seq];
	#[cfg(feature = "threadteam")]
	for w in [2, 3, 4, 8] {
		out.push(ParShape::team(w));
	}
	out
}

/// The plan's scratch, a bound computed without walking the recursion (#83), holds the
/// scratch a walk of the whole recursion finds, class by class, over square, tall and wide
/// shapes that cross the leaf width, the look-ahead panel and the chunk sizes, with and
/// without the look-ahead.
pub fn scratch_bound_holds_the_walk<T: Scalar, B: Backend<T>>(backend: &B) {
	use colmat_lapack::lu::{LuPlan, lu_in_place_scratch_walk};
	let sizes = [0usize, 1, 7, 8, 9, 16, 17, 33, 64, 65, 100, 129, 200, 300];
	for par in bound_pars() {
		for lookahead_off in [false, true] {
			let params = LuParams {
				lookahead_off,
				..LuParams::default()
			};
			for m in sizes {
				for n in sizes {
					for cs in [m.max(1), 1024 * m.div_ceil(1024).max(1)] {
						let cs = cs as isize;
						let bound = LuPlan::new_with::<T, B>(
							backend, m, n, cs, par, &params,
						)
						.scratch();
						let walk = lu_in_place_scratch_walk::<T, B>(
							backend, m, n, cs, par, &params,
						);
						assert!(
							bound.holds(&walk),
							"lu {m} x {n} (cs {cs}, look-ahead off: {lookahead_off}) on \
							 {par:?}: {bound:?} does not hold {walk:?}"
						);
					}
				}
			}
		}
	}
}

/// [`lu_in_place_with_plan`] (#83, step 3 (c)): one plan, made once, factors two matrices of its
/// shape, column stride and parallelism, each with the info, the bits and the permutation of
/// [`lu_in_place`]; square, tall and wide, on `Par::Seq` and, with `threadteam`, a team of 4.
#[track_caller]
pub fn with_plan_matches_the_entry<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a07);
	let widths: &[usize] = if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	};
	for (m, n) in [
		(0usize, 0usize),
		(1, 1),
		(33, 33),
		(65, 40),
		(40, 65),
		(129, 129),
		(257, 257),
	] {
		let values = [random::<T>(&mut rng, m, n), random::<T>(&mut rng, m, n)];
		for &width in widths {
			let expected = values.each_ref().map(|v| factor(backend, v, width));
			let got = on_width(width, |mut par| {
				let cs = values[0].col_stride();
				let plan = LuPlan::new::<T, B>(backend, m, n, cs, par.shape());
				let mut buf =
					MemBuffer::new(plan.scratch().caller_backed(par.degree()));
				values.each_ref().map(|v| {
					let mut lu = v.clone();
					assert!(lu.col_stride() == cs);
					let mut perm = vec![0u32; m];
					let mut perm_inv = vec![0u32; m];
					let (info, _) = lu_in_place_with_plan(
						backend,
						&plan,
						lu.as_mut().as_dyn_stride_mut(),
						&mut perm,
						&mut perm_inv,
						par.reborrow(),
						MemStack::new(&mut buf),
					);
					Factor {
						info,
						lu,
						perm,
						perm_inv,
					}
				})
			});
			for (i, (f, e)) in got.iter().zip(&expected).enumerate() {
				let ctx = format!("{name} {m}x{n} on {width}, matrix {i}");
				assert!(
					f.info.transposition_count == e.info.transposition_count,
					"{ctx}: the transposition count differs from the entry's"
				);
				assert!(
					bits(&f.lu) == bits(&e.lu),
					"{ctx}: the bits differ from the entry's"
				);
				assert!(
					f.perm == e.perm && f.perm_inv == e.perm_inv,
					"{ctx}: the permutation differs from the entry's"
				);
			}
		}
	}
}

/// [`lu_in_place_with_plan`] panics before `a` is written when the plan is for another shape,
/// another column stride or, with `threadteam`, another parallelism.
#[track_caller]
pub fn with_plan_rejects_another_plan<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0x1a08);
	let n = 40;
	let values = random::<T>(&mut rng, n, n);
	let cs = values.col_stride();
	let attempt = |plan: &LuPlan, width: usize| {
		let mut a = values.clone();
		let mut perm = vec![0u32; n];
		let mut perm_inv = vec![0u32; n];
		let mut buf = MemBuffer::new(
			plan.scratch().caller_backed(width).or(
				lu_in_place_scratch::<T, B>(backend, n, n, cs, ParShape::Seq)
					.caller_backed(width),
			),
		);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			on_width(width, |par| {
				lu_in_place_with_plan(
					backend,
					plan,
					a.as_mut().as_dyn_stride_mut(),
					&mut perm,
					&mut perm_inv,
					par,
					MemStack::new(&mut buf),
				);
			})
		}));
		(r.is_err(), bits(&a) == bits(&values))
	};
	let cases = [
		(
			"row count",
			LuPlan::new::<T, B>(backend, n + 1, n, cs, ParShape::Seq),
		),
		(
			"column count",
			LuPlan::new::<T, B>(backend, n, n + 1, cs, ParShape::Seq),
		),
		(
			"column stride",
			LuPlan::new::<T, B>(backend, n, n, cs + 1, ParShape::Seq),
		),
	];
	for (what, plan) in cases {
		assert!(
			attempt(&plan, 1) == (true, true),
			"{name}: a plan of another {what} was taken, or a was written"
		);
	}
	#[cfg(feature = "threadteam")]
	{
		let plan = LuPlan::new::<T, B>(backend, n, n, cs, ParShape::Seq);
		assert!(
			attempt(&plan, 2) == (true, true),
			"{name}: a Seq plan was taken on a team, or a was written"
		);
	}
	let plan = LuPlan::new::<T, B>(backend, n, n, cs, ParShape::Seq);
	assert!(
		attempt(&plan, 1) == (false, false),
		"{name}: the right plan did not factor"
	);
}

/// `|(P·A - L·U)[i, j]|` and `(|L|·|U|)[i, j]`, column-major. Column by column: each column of
/// `L` scaled by `U[k, j]` is added for `k` ascending, so every entry sums its terms in the same
/// order as the dot product `sum_k L[i, k]·U[k, j]` would, and gives the same bits.
fn residuals<T: Scalar>(f: &Factor<T>, values: &Mat<T>) -> Vec<(f64, f64)> {
	let (m, n) = (values.nrows(), values.ncols());
	let size = m.min(n);
	// `L` (unit diagonal, zero above) and its magnitudes, column-major, read once
	let l: Vec<(f64, f64)> = (0..size)
		.flat_map(|k| (0..m).map(move |i| (i, k)))
		.map(|(i, k)| l_at(&f.lu, i, k))
		.collect();
	let l_abs: Vec<f64> = l.iter().map(|&x| abs(x)).collect();
	let mut out = Vec::with_capacity(m * n);
	let mut acc = vec![(0.0f64, 0.0f64); m];
	let mut mag = vec![0.0f64; m];
	for j in 0..n {
		acc.fill((0.0, 0.0));
		mag.fill(0.0);
		for k in 0..size.min(j + 1) {
			let u = u_at(&f.lu, k, j);
			let u_abs = abs(u);
			let col = &l[k * m + k..(k + 1) * m];
			let col_abs = &l_abs[k * m + k..(k + 1) * m];
			for ((a, g), (&x, &x_abs)) in acc[k..]
				.iter_mut()
				.zip(&mut mag[k..])
				.zip(col.iter().zip(col_abs))
			{
				a.0 += x.0 * u.0 - x.1 * u.1;
				a.1 += x.0 * u.1 + x.1 * u.0;
				*g += x_abs * u_abs;
			}
		}
		for i in 0..m {
			let a = values[(f.perm[i] as usize, j)].to_parts();
			out.push((abs((acc[i].0 - a.0, acc[i].1 - a.1)), mag[i]));
		}
	}
	out
}
