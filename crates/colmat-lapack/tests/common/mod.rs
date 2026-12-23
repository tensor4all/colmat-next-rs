//! The checks of the Cholesky driver (#75), generic over the backend: `colmat-lapack`'s tests
//! run them on `GenericBackend`, `colmat-core`'s on `NativeBackend` (which `colmat-lapack` does not
//! depend on).
#![allow(dead_code)]

use colmat_base::test_support::team_widths;
use colmat_base::{Mat, Par, ParShape};
use colmat_lapack::cholesky::{
	LltBlocking, LltError, LltInfo, LltPlan, llt_in_place,
	llt_in_place_scratch, llt_in_place_with_plan, llt_solve_in_place,
	llt_solve_in_place_scratch,
};
use colmat_primitives::Backend;
use colmat_primitives::conformance::{PotrfLeafBound, Rng, Scalar, abs};
use colmat_primitives::potrf::Regularization;
use colmat_traits::ComplexField;
use colmat_traits::math_utils::*;
use dyn_stack::{MemBuffer, MemStack};

/// The value above the diagonal, which the factorization must neither read nor write: finite,
/// so that a write shows as changed bits (a NaN sentinel hid them, #89), and about `10^18`, so
/// that a read that reaches the lower triangle shows in its residual.
pub fn above<T: Scalar>() -> T {
	T::from_parts(-6.5e18, 2.25e18)
}

/// A diagonally dominant Hermitian matrix of order `n`: a real diagonal between 1 and 2, the
/// other entries within `1/n` in each part; [`above`] above the diagonal.
pub fn hermitian<T: Scalar>(rng: &mut Rng, n: usize) -> Mat<T> {
	let scale = 1.0 / n.max(1) as f64;
	let mut m = Mat::<T>::from_fn(n, n, |_, _| above());
	for j in 0..n {
		for i in j..n {
			let (re, im) = (rng.next(), rng.next());
			m[(i, j)] = if i == j {
				T::from_parts(1.5 + 0.5 * re, 0.0)
			} else {
				T::from_parts(re * scale, im * scale)
			};
		}
	}
	m
}

/// The count of a successful factorization, or its error.
pub fn regularized(r: &Result<LltInfo, LltError>) -> Result<usize, LltError> {
	r.map(|info| info.dynamic_regularization_count)
}

/// `A`'s entry `(i, j)` of a matrix stored on its lower triangle.
pub fn full<T: Scalar>(a: &Mat<T>, i: usize, j: usize) -> T {
	if i >= j { a[(i, j)] } else { a[(j, i)].conj() }
}

/// Factors `values` (lower triangle) on `par` of width `width`: the result and the factor,
/// column-major. With `row_major`, `values` is first stored row-major and, since the driver takes
/// a column-major matrix only (#75), copied into a column-major buffer at the call site, and the
/// factor copied back.
pub fn factor<T: Scalar, B: Backend<T>>(
	backend: &B,
	values: &Mat<T>,
	row_major: bool,
	width: usize,
	regularization: &Regularization<T::Real>,
) -> (Result<LltInfo, LltError>, Mat<T>) {
	let n = values.nrows();
	// the row-major storage: `rm`'s transpose is `values`, row stride != 1
	let mut rm = values.transpose().to_owned();
	let mut cm = if row_major {
		rm.transpose().to_owned()
	} else {
		values.clone()
	};
	let run = |par: Par<'_>| {
		let view = cm.as_mut().as_dyn_stride_mut();
		let mut buf = MemBuffer::new(
			llt_in_place_scratch::<T, B>(
				backend,
				n,
				view.col_stride(),
				par.shape(),
			)
			.caller_backed(par.degree()),
		);
		llt_in_place(
			backend,
			view,
			regularization.clone(),
			par,
			MemStack::new(&mut buf),
		)
	};
	let r = on_width(width, run);
	if row_major {
		rm.as_mut().transpose_mut().copy_from(cm.as_ref());
		(r, rm.transpose().to_owned())
	} else {
		(r, cm)
	}
}

/// The width of the top-level blocks of the recursion over an order `n` above the leaf width.
pub fn top_block<T: ComplexField>(n: usize) -> usize {
	Ord::min(n.next_power_of_two() / 2, LltBlocking::of::<T>().block)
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

/// Checks the factor `l` of `values`: [`above`] still above the diagonal, bit for bit, and every residual of the
/// lower triangle of `L·Lᴴ - A` within the leaf's bound, except the diagonal of the pivots in
/// `regularized`, whose entry must be `sqrt(delta)`.
#[track_caller]
pub fn check_factor<T: Scalar>(
	l: &Mat<T>,
	values: &Mat<T>,
	regularized: &[usize],
	delta: f64,
	ctx: &str,
) {
	let n = l.nrows();
	let c = PotrfLeafBound::default_c(n);
	let got = lower_residuals(l, values, c);
	for j in 0..n {
		for i in 0..j {
			let (re, im) = l[(i, j)].to_parts();
			let (want_re, want_im) = above::<T>().to_parts();
			assert!(
				re.to_bits() == want_re.to_bits()
					&& im.to_bits() == want_im.to_bits(),
				"{ctx}: ({i}, {j}) above the diagonal was written: {:?}",
				l[(i, j)]
			);
		}
		if regularized.contains(&j) {
			let want = T::from_parts(delta, 0.0).to_parts().0.sqrt();
			let (re, im) = l[(j, j)].to_parts();
			assert!(
				(re - want).abs() <= 4.0 * T::EPS * want && im == 0.0,
				"{ctx}: the regularized pivot {j}: L[{j}, {j}] = {re}, not sqrt(delta)"
			);
		}
		for i in j..n {
			if i == j && regularized.contains(&j) {
				continue;
			}
			let (res, bound) = got[i + n * j];
			assert!(
				res <= bound,
				"{ctx}: ({i}, {j}) residual {res:e} > {bound:e}"
			);
		}
	}
}

/// The orders of the factorization checks: the leaf alone, around the leaf and block widths
/// of both blockings (32/64 and 64/128), and several levels of the recursion.
pub fn orders() -> Vec<usize> {
	let mut s = vec![0, 1, 5, 31, 32, 33, 63, 64, 65, 100, 129];
	if !cfg!(miri) {
		s.extend([200, 257, 513]);
	}
	s
}

/// The factorization on `Par::Seq`, column-major and row-major, without regularization and with
/// one that replaces nothing: within the residual bound, nothing written above the diagonal.
#[track_caller]
pub fn factors<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc401);
	let quiet = Regularization::new(
		T::Real::from_f64_impl(1e-3),
		T::Real::from_f64_impl(1e-2),
	);
	for n in orders() {
		let values = hermitian::<T>(&mut rng, n);
		for row_major in [false, true] {
			for reg in [Regularization::default(), quiet.clone()] {
				let (r, l) = factor(backend, &values, row_major, 1, &reg);
				let ctx = format!("{name} {n} row-major {row_major} {reg:?}");
				assert!(regularized(&r) == Ok(0), "{ctx}: {r:?}");
				check_factor(&l, &values, &[], 0.0, &ctx);
			}
		}
	}
}

/// On teams of 2 to 8: within the bound at every width, and the same bits twice at each width.
#[track_caller]
pub fn factors_on_teams<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc402);
	for n in [200usize, 513] {
		let values = hermitian::<T>(&mut rng, n);
		for width in team_widths().filter(|&w| w > 1) {
			let (r1, l1) = factor(
				backend,
				&values,
				false,
				width,
				&Regularization::default(),
			);
			let (r2, l2) = factor(
				backend,
				&values,
				false,
				width,
				&Regularization::default(),
			);
			let ctx = format!("{name} {n} on {width}");
			assert!(regularized(&r1) == Ok(0), "{ctx}: {r1:?}");
			assert!(r1 == r2, "{ctx}: {r1:?} then {r2:?}");
			let bits = |l: &Mat<T>| -> Vec<(u64, u64)> {
				(0..n)
					.flat_map(|j| (j..n).map(move |i| (i, j)))
					.map(|(i, j)| {
						let (re, im) = l[(i, j)].to_parts();
						(re.to_bits(), im.to_bits())
					})
					.collect()
			};
			assert!(
				bits(&l1) == bits(&l2),
				"{ctx}: the result changed between calls"
			);
			check_factor(&l1, &values, &[], 0.0, &ctx);
		}
	}
}

/// The regularization through the recursion (tensor4all/colmat-rs#332): `ones(n, n)` with
/// `epsilon = 1e-3` and `delta = 1e-2` gives `n - 1` replaced pivots, `L[j, j] = sqrt(delta)`
/// and the residual elsewhere, where colmat-rs gives non-finite entries above its leaf width;
/// without regularization it fails at the pivot 1. A negative pivot in a later block reports its
/// index in the whole matrix.
#[track_caller]
pub fn regularizes<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let reg = Regularization::new(
		T::Real::from_f64_impl(1e-3),
		T::Real::from_f64_impl(1e-2),
	);
	let ns: &[usize] = if cfg!(miri) { &[40] } else { &[40, 100, 200] };
	let mut rng = Rng(0xc403);
	for &n in ns {
		for row_major in [false, true] {
			let ctx = format!("{name} {n} row-major {row_major}");
			let ones = Mat::<T>::from_fn(n, n, |i, j| {
				if i >= j {
					T::from_parts(1.0, 0.0)
				} else {
					above()
				}
			});
			let (r, l) = factor(backend, &ones, row_major, 1, &reg);
			assert!(regularized(&r) == Ok(n - 1), "{ctx} ones: {r:?}");
			let all: Vec<usize> = (1..n).collect();
			check_factor(&l, &ones, &all, 1e-2, &format!("{ctx} ones"));
			let (r, _) = factor(
				backend,
				&ones,
				row_major,
				1,
				&Regularization::default(),
			);
			assert!(
				r == Err(LltError::NonPositivePivot { index: 1 }),
				"{ctx} ones without regularization: {r:?}"
			);

			let p = n * 7 / 10;
			let mut values = hermitian::<T>(&mut rng, n);
			let (re, _) = values[(p, p)].to_parts();
			values[(p, p)] = T::from_parts(-re, 0.0);
			let (r, l) = factor(
				backend,
				&values,
				row_major,
				1,
				&Regularization::default(),
			);
			assert!(
				r == Err(LltError::NonPositivePivot { index: p }),
				"{ctx}: a negative pivot {p}: {r:?}"
			);
			// the columns before the top-level block of `p` hold `L`: the bits of the factor of
			// the matrix with the pivot left positive, which they do not depend on
			let start = if n > LltBlocking::of::<T>().leaf {
				p - p % top_block::<T>(n)
			} else {
				0
			};
			values[(p, p)] = T::from_parts(re, 0.0);
			let (r, want) = factor(
				backend,
				&values,
				row_major,
				1,
				&Regularization::default(),
			);
			assert!(r.is_ok(), "{ctx}: {r:?}");
			for j in 0..start {
				for i in j..n {
					let (a, b) =
						(l[(i, j)].to_parts(), want[(i, j)].to_parts());
					assert!(
						a.0.to_bits() == b.0.to_bits()
							&& a.1.to_bits() == b.1.to_bits(),
						"{ctx}: a negative pivot {p}: ({i}, {j}) is not L's"
					);
				}
			}
		}
	}
}

/// The solve: `A·X̂ - B` within `c·ε·(|A|·|X̂| + |B|)` elementwise, with `c = 8·(n + 2)` (the
/// factorization's and the two solves' errors on a well-conditioned `A`), doubled as the suite
/// doubles for `f64` and for complex scalars; on `Par::Seq` and a team.
#[track_caller]
pub fn solves<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc404);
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
		let values = hermitian::<T>(&mut rng, n);
		let (r, l) =
			factor(backend, &values, false, 1, &Regularization::default());
		assert!(r.is_ok());
		let b = Mat::<T>::from_fn(n, k, |_, _| rng.scalar());
		for &width in widths {
			let mut x = b.clone();
			on_width(width, |par| {
				let mut buf = MemBuffer::new(
					llt_solve_in_place_scratch::<T, B>(
						backend,
						n,
						k,
						(x.row_stride(), x.col_stride()),
						par.shape(),
					)
					.caller_backed(par.degree()),
				);
				llt_solve_in_place(
					backend,
					l.as_ref().as_dyn_stride(),
					x.as_mut().as_dyn_stride_mut(),
					par,
					MemStack::new(&mut buf),
				)
			});
			let c = 8.0 * (n as f64 + 2.0);
			for j in 0..k {
				for i in 0..n {
					let mut acc = (0.0, 0.0);
					let mut mag = 0.0;
					for p in 0..n {
						let a = full(&values, i, p).to_parts();
						let xp = x[(p, j)].to_parts();
						acc.0 += a.0 * xp.0 - a.1 * xp.1;
						acc.1 += a.0 * xp.1 + a.1 * xp.0;
						mag += abs(a) * abs(xp);
					}
					let bij = b[(i, j)].to_parts();
					let res = abs((acc.0 - bij.0, acc.1 - bij.1));
					let mut bound = c * T::EPS * (mag + abs(bij));
					if T::EPS == f64::EPSILON {
						bound *= 2.0;
					}
					if !T::IS_REAL {
						bound *= 2.0;
					}
					assert!(
						res <= bound,
						"{name} {n}x{k} on {width}: ({i}, {j}) residual {res:e} > {bound:e}"
					);
				}
			}
		}
	}
}

/// The scratch query is a function of its inputs, and empty for an empty matrix.
pub fn scratch_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	for (n, s) in [(0usize, 0isize), (40, 40), (300, 300), (300, 304)] {
		let a = llt_in_place_scratch::<T, B>(backend, n, s, ParShape::Seq);
		assert!(
			a == llt_in_place_scratch::<T, B>(backend, n, s, ParShape::Seq)
		);
	}
	assert!(
		llt_in_place_scratch::<T, B>(backend, 0, 0, ParShape::Seq)
			== colmat_base::workspace::ScratchReq::EMPTY
	);
}

/// A row-major `a` panics before it is written (#75: column-major only).
pub fn rejects_a_row_major_matrix<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc405);
	for n in [2usize, 40, 100] {
		let values = hermitian::<T>(&mut rng, n);
		let mut rm = values.transpose().to_owned();
		let mut buf = MemBuffer::new(
			llt_in_place_scratch::<T, B>(backend, n, n as isize, ParShape::Seq)
				.caller_backed(1),
		);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			llt_in_place(
				backend,
				rm.as_mut().transpose_mut().as_dyn_stride_mut(),
				Regularization::default(),
				Par::Seq,
				MemStack::new(&mut buf),
			)
		}));
		assert!(r.is_err(), "{name} {n}: a row-major matrix was taken");
		for j in 0..n {
			for i in 0..n {
				let (a, b) = (rm[(j, i)].to_parts(), values[(i, j)].to_parts());
				assert!(
					a.0.to_bits() == b.0.to_bits()
						&& a.1.to_bits() == b.1.to_bits(),
					"{name} {n}: ({i}, {j}) was written"
				);
			}
		}
	}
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
/// scratch a walk of the whole recursion finds, class by class, over orders that cross the
/// leaf and block widths and over column strides that do and do not alias L1 sets.
pub fn scratch_bound_holds_the_walk<T: Scalar, B: Backend<T>>(backend: &B) {
	use colmat_lapack::cholesky::{LltPlan, llt_in_place_scratch_walk};
	for par in bound_pars() {
		for n in [
			0usize, 1, 8, 16, 31, 32, 33, 64, 65, 100, 128, 129, 200, 256, 300,
			513,
		] {
			for cs in [n.max(1), n + 3, 1024 * n.div_ceil(1024).max(1)] {
				let cs = cs as isize;
				let bound = LltPlan::new::<T, B>(backend, n, cs, par).scratch();
				let walk =
					llt_in_place_scratch_walk::<T, B>(backend, n, cs, par);
				assert!(
					bound.holds(&walk),
					"llt {n} (cs {cs}) on {par:?}: {bound:?} does not hold {walk:?}"
				);
			}
		}
	}
}

/// The bits of the lower triangle of `l`.
fn lower_bits<T: Scalar>(l: &Mat<T>) -> Vec<(u64, u64)> {
	let n = l.nrows();
	(0..n)
		.flat_map(|j| (j..n).map(move |i| (i, j)))
		.map(|(i, j)| {
			let (re, im) = l[(i, j)].to_parts();
			(re.to_bits(), im.to_bits())
		})
		.collect()
}

/// [`llt_in_place_with_plan`] (#83, step 3 (c)): one plan, made once, factors two matrices of
/// its order, column stride and parallelism, each with the result and the bits of
/// [`llt_in_place`]; on `Par::Seq` and, with `threadteam`, a team of 4.
#[track_caller]
pub fn with_plan_matches_the_entry<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc407);
	let widths: &[usize] = if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	};
	for n in [0usize, 1, 33, 65, 129, 257] {
		let values = [hermitian::<T>(&mut rng, n), hermitian::<T>(&mut rng, n)];
		for &width in widths {
			let expected = values.each_ref().map(|v| {
				factor(backend, v, false, width, &Regularization::default())
			});
			let got = on_width(width, |mut par| {
				let cs = values[0].col_stride();
				let plan = LltPlan::new::<T, B>(backend, n, cs, par.shape());
				let mut buf =
					MemBuffer::new(plan.scratch().caller_backed(par.degree()));
				values.each_ref().map(|v| {
					let mut a = v.clone();
					assert!(a.col_stride() == cs);
					let r = llt_in_place_with_plan(
						backend,
						&plan,
						a.as_mut().as_dyn_stride_mut(),
						Regularization::default(),
						par.reborrow(),
						MemStack::new(&mut buf),
					);
					(r, a)
				})
			});
			for (i, ((r, l), (er, el))) in got.iter().zip(&expected).enumerate()
			{
				let ctx = format!("{name} {n} on {width}, matrix {i}");
				assert!(r == er, "{ctx}: {r:?}, the entry gave {er:?}");
				assert!(
					lower_bits(l) == lower_bits(el),
					"{ctx}: the bits differ from the entry's"
				);
			}
		}
	}
}

/// [`llt_in_place_with_plan`] panics before `a` is written when the plan is for another order,
/// another column stride or, with `threadteam`, another parallelism.
#[track_caller]
pub fn with_plan_rejects_another_plan<T: Scalar, B: Backend<T>>(backend: &B) {
	let name = core::any::type_name::<T>();
	let mut rng = Rng(0xc408);
	let n = 40;
	let values = hermitian::<T>(&mut rng, n);
	let cs = values.col_stride();
	let attempt = |plan: &LltPlan, width: usize| {
		let mut a = values.clone();
		let mut buf = MemBuffer::new(
			plan.scratch().caller_backed(width).or(
				llt_in_place_scratch::<T, B>(backend, n, cs, ParShape::Seq)
					.caller_backed(width),
			),
		);
		let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
			on_width(width, |par| {
				llt_in_place_with_plan(
					backend,
					plan,
					a.as_mut().as_dyn_stride_mut(),
					Regularization::default(),
					par,
					MemStack::new(&mut buf),
				)
			})
		}));
		(r.is_err(), lower_bits(&a) == lower_bits(&values))
	};
	let cases = [
		(
			"order",
			LltPlan::new::<T, B>(backend, n + 1, cs, ParShape::Seq),
			1,
		),
		(
			"column stride",
			LltPlan::new::<T, B>(backend, n, cs + 1, ParShape::Seq),
			1,
		),
	];
	for (what, plan, width) in cases {
		assert!(
			attempt(&plan, width) == (true, true),
			"{name}: a plan of another {what} was taken, or a was written"
		);
	}
	#[cfg(feature = "threadteam")]
	{
		let plan = LltPlan::new::<T, B>(backend, n, cs, ParShape::Seq);
		assert!(
			attempt(&plan, 2) == (true, true),
			"{name}: a Seq plan was taken on a team, or a was written"
		);
	}
	let plan = LltPlan::new::<T, B>(backend, n, cs, ParShape::Seq);
	assert!(
		attempt(&plan, 1) == (false, false),
		"{name}: the right plan did not factor"
	);
}

/// The residual of every entry of the lower triangle of `L·Lᴴ - A` and its bound with the margin
/// `c`, column-major (zero above the diagonal): what `potrf_leaf_residual` gives entry by entry.
/// Column by column: column `k` of `L` scaled by `conj(L[j, k])` is added for `k` ascending, so
/// every entry sums its terms in the same order as that helper and gives the same bits.
fn lower_residuals<T: Scalar>(
	l: &Mat<T>,
	values: &Mat<T>,
	c: f64,
) -> Vec<(f64, f64)> {
	let n = l.nrows();
	// `L`'s lower triangle and its magnitudes, column-major, read once
	let parts: Vec<(f64, f64)> = (0..n)
		.flat_map(|k| (0..n).map(move |i| (i, k)))
		.map(|(i, k)| {
			if i >= k {
				l[(i, k)].to_parts()
			} else {
				(0.0, 0.0)
			}
		})
		.collect();
	let mags: Vec<f64> = parts.iter().map(|&x| abs(x)).collect();
	let mut out = vec![(0.0f64, 0.0f64); n * n];
	let mut acc = vec![(0.0f64, 0.0f64); n];
	let mut mag = vec![0.0f64; n];
	for j in 0..n {
		acc[j..].fill((0.0, 0.0));
		mag[j..].fill(0.0);
		for k in 0..=j {
			let (mr, mi) = parts[j + n * k];
			let m_abs = mags[j + n * k];
			let col = &parts[n * k + j..n * (k + 1)];
			let col_abs = &mags[n * k + j..n * (k + 1)];
			for ((a, g), (&(lr, li), &l_abs)) in acc[j..]
				.iter_mut()
				.zip(&mut mag[j..])
				.zip(col.iter().zip(col_abs))
			{
				// l_ik · conj(l_jk)
				a.0 += lr * mr + li * mi;
				a.1 += li * mr - lr * mi;
				*g += l_abs * m_abs;
			}
		}
		for i in j..n {
			let a = values[(i, j)].to_parts();
			let res = abs((acc[i].0 - a.0, acc[i].1 - a.1));
			let mut bound = c * T::EPS * mag[i];
			if T::EPS == f64::EPSILON {
				bound *= 2.0;
			}
			if !T::IS_REAL {
				bound *= 2.0;
			}
			out[i + n * j] = (res, bound);
		}
	}
	out
}
