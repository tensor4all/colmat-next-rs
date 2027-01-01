//! The conformance suite of [`Backend`] (feature `conformance`): checks of the contract
//! (`docs/design/kernel-selection.md` §5 and §11.5) that any backend can run, in this repository
//! or in a third party's CI.
//!
//! Step 3 of the backend boundary (#60, §11.6). This repository runs it on
//! [`GenericBackend`](crate::GenericBackend) (`colmat-primitives`) and on `colmat-kernels`'s
//! `NativeBackend`, for `f32`, `f64`, `c32` and `c64`. The suite is proposed in this trial; like
//! the trait, it makes no stability promise (§11.5).
//!
//! # Use
//!
//! Each check is a function that panics on the first violation, generic over the scalar (a
//! [`Scalar`]) and the backend. [`backend_conformance_tests!`](crate::backend_conformance_tests)
//! writes one `#[test]` per check and scalar:
//!
//! ```ignore
//! // in a test file of the backend's crate, with
//! // `colmat-primitives = { ..., features = ["conformance"] }` among the dev-dependencies
//! colmat_primitives::backend_conformance_tests!(my_crate::MyBackend::new(); on_f64: f64, on_c64: c64);
//! ```
//!
//! # What it checks
//!
//! For the matrix product:
//!
//! - **the result and its error bound** ([`gemm_matches_the_reference`]): every element against
//!   a reference summed in `f64`, within the bound below, on 16 layouts of each operand (column-
//!   and row-major, unit or doubled inner stride, each axis forward or reversed), both
//!   accumulations, every conjugation, through [`Backend::gemm_run`] with a stack of exactly
//!   [`Backend::gemm_scratch`], through [`Backend::gemm_run_alloc`], and through the driver
//!   ([`crate::matmul`]); nothing outside `dst` is written, and with [`Accum::Replace`] `dst` is
//!   not read (it starts as NaN);
//! - **run-to-run reproducibility** ([`gemm_is_reproducible_per_width`]): the same call at the
//!   same width, `Par::Seq` or a team of 2 to 8, gives the same bits twice (§5.5);
//! - **across widths, the bound only** ([`gemm_is_within_the_bound_across_widths`]): every width
//!   is within the reference bound; how many elements differ from `Par::Seq` is printed, not
//!   checked (§5.3, §5.5);
//! - **the plan** ([`gemm_plan_is_a_function_of_its_inputs`]): two plans of the same call and
//!   `ParShape` are equal, and the estimate's width is between 1 and the `ParShape`'s degree;
//! - **validation before writing** ([`gemm_run_checks_its_inputs`]): `gemm_run` panics, and
//!   leaves `dst` as it was, on views of another call, on a `Par` of another shape, and on an
//!   empty stack when the plan needs scratch (§5.4); the driver panics on mismatched shapes. A
//!   stack only slightly short is not tried: a [`StackReq`] counts the
//!   worst case of its alignment, so an aligned buffer a little shorter may still hold it.
//!
//! For the triangular-output product ([`Backend::gemmt_run`], #66), the same five checks
//! (`gemmt_*`), on the four triangles through the driver and on the lower ones through the
//! backend; in the reference check every element outside the triangle starts as NaN, so that
//! reading it fails the bound, and must still be NaN.
//!
//! The bound of element `(i, j)` is `(k + 2)·ε·|α|·Σ_p |a_ip|·|b_pj| + ε·(|dst_ij| + |ref|)`: the
//! standard bound of a sum of `k` products in any order (Higham, *Accuracy and Stability of
//! Numerical Algorithms*, 2nd ed., §3.1), one rounding for `α`, one for the addition to `dst`
//! and one for the result. It is doubled when `ε` is that of `f64`, where the reference rounds
//! like the product, and doubled again for a complex scalar, whose products round each
//! component.
//!
//! The prechecked run methods ([`Backend::gemm_run_prechecked`],
//! [`Backend::gemmt_run_prechecked`], [`Backend::trsm_run_prechecked`], #83) give the bits of
//! the checked methods on the same plan and a stack of exactly its scratch, on `Par::Seq` and
//! on teams: one check per primitive ([`gemm_run_prechecked_matches_run`],
//! [`gemmt_run_prechecked_matches_run`], [`trsm_run_prechecked_matches_run`]).
//!
//! For the triangular solve ([`Backend::trsm_run`], #66), the same five checks (`trsm_*`), on the
//! four triangles (lower or upper, unit or not) through the driver and on the lower ones through
//! the backend, with a right-hand side whose columns are 4 KiB apart among the layouts.
//!
//! - **The residual, not a reference solution**, since the error of a solution grows with the
//!   triangle's condition: every element of `op(A)·X̂ - B` must be within
//!   `c·ε·(|op(A)|·|X̂| + |B|)`, the componentwise residual bound of substitution (Higham, ibid.,
//!   Theorem 8.5: `γ_n·|T|·|x̂|`); doubled when `ε` is that of `f64` (the residual is summed in
//!   `f64`), and again for a complex scalar.
//! - **The margin `c` is a value per case** ([`TrsmBound`]). By default it is `2·(n + 2)`, a
//!   margin chosen in this trial for the rounding of the reciprocals of the diagonal and the
//!   blocking of the recursion. A backend documented to need a larger bound on some cases
//!   states each exception, with its reason, and passes the bound to the checks; an exception
//!   only raises `c`, and the checks print how many cases each exception covered, so the bound
//!   is never loosened silently (#60).
//! - **Diagonally dominant triangles** (a diagonal of real part between 1 and 2 in modulus, the
//!   other entries of the triangle within `1/n`), so that the solutions stay of the size of `B`
//!   on every scalar and order the suite takes.
//! - **NaN where the solve must not read**: every entry of `A` outside the triangle, and its
//!   diagonal for a unit solve. One read carries a NaN into `X̂` and out of the bound.
//!
//! For the Cholesky leaf ([`Backend::potrf_leaf_run`], #60 step 5), five checks
//! (`potrf_leaf_*`), on the 16 layouts and through [`Backend::potrf_leaf_run`],
//! [`Backend::potrf_leaf_run_alloc`] and [`potrf_leaf`](crate::potrf::potrf_leaf):
//!
//! - **The residual:** every element of the lower triangle of `L·Lᴴ - A` must be within
//!   `c·ε·(|L|·|Lᴴ|)`, the componentwise backward error of the Cholesky factorization (Higham,
//!   ibid., Theorem 10.3: `γ_{n+1}·|L|·|Lᴴ|`), doubled as for the solve. `c` is a value per case
//!   ([`PotrfLeafBound`]), `2·(n + 2)` by default, as for the solve. The matrices are diagonally
//!   dominant and Hermitian, with a finite sentinel of about `10^18` above the diagonal, which
//!   must keep its bits after the leaf (not written; a read that reached the lower triangle would
//!   break its residual). A NaN sentinel hid writes, as arithmetic on a NaN gives a NaN (#89).
//! - **The regularization** ([`potrf_leaf_regularizes`]): the count of replaced pivots, their
//!   diagonal entry `sqrt(delta)` exactly (colmat-rs#332), the residual elsewhere, and the index
//!   of the first failing pivot without it.
//! - **Run-to-run reproducibility**, **the plan** as a function of its inputs (width 1), and
//!   **validation before writing**.
//!
//! For the row transpositions ([`Backend::swap_rows_run`], #78), four checks (`swap_rows_*`). A
//! swap computes nothing, so the result must be the reference, which applies the swaps one at a
//! time, bit for bit:
//!
//! - **the result** ([`swap_rows_matches_the_reference`]): on the 16 layouts, with offsets of 0,
//!   offsets to the last row and random ones, empty `trans`, one row or one column, through
//!   [`Backend::swap_rows_run`], [`Backend::swap_rows_run_alloc`] and
//!   [`swap_rows`](crate::swap::swap_rows); nothing outside `mat` is written;
//! - **on teams** (`swap_rows_matches_the_reference_on_teams`, feature `threadteam`): teams of 2
//!   to 8, column-major, row-major and strided, with fewer columns than participants among the
//!   shapes, give the reference's bits, and so those of `Par::Seq`;
//! - **the plan** as a function of its inputs (a width between 1 and the degree), and
//!   **validation before writing**, an offset past the last row included.
//!
//! For the LU leaf ([`Backend::lu_leaf_run`], #78), five checks (`lu_leaf_*`):
//!
//! - **the result** ([`lu_leaf_matches_the_reference`]): panels of 1 to 16 columns and 1 to 300
//!   rows, alone or with columns on either side, on the 16 layouts and through the three
//!   entries. `P·A = L·U` within `c·ε·(|L|·|U|)` elementwise (Higham, ibid., Theorem 9.3:
//!   `γ_w·|L̂|·|Û|`), with `c = 2·(w + 2)` and the doubling of the other checks; the columns
//!   outside the panel are swapped exactly as `trans` says; the count is the number of nonzero
//!   offsets; and every layout and entry gives the column-major run's `trans` and bits;
//! - **the pivot rules** ([`lu_leaf_pivots`]): ties choose the first row, in every lane position
//!   of the widest registers, with sign and real/imaginary mixes, in a leaf's first search and
//!   in the search fused with the update; a NaN is never a pivot; a zero column gives offset 0
//!   and stays unscaled; a subnormal pivot gives exact quotients;
//! - **run-to-run reproducibility**, **the plan** as a function of its inputs (width 1), and
//!   **validation before writing**, a staged run included.
//!
//! The suite checks the products that the driver hands to a backend: `m`, `n` and `k` of at
//! least 2 (the driver computes the empty, vector and rank-one cases itself). Through the driver
//! it covers every shape.
//!
//! # Not checked
//!
//! - **Running on the given members only** (§11.4): a backend that starts threads of its own is
//!   not detected.
//! - **Allocating nothing beyond the planned scratch**: that needs a counting global allocator in
//!   the test binary. `colmat-core`'s `tests/no_alloc.rs` does it for the default backends.
//!
//! # Under Miri
//!
//! [`gemm_matches_the_reference`] visits each layout of each operand once per shape, and the
//! checks that need a team or large products are not run (the macro marks them ignored):
//! threadteam's pool calls foreign functions Miri does not support.
//!
//! # Features
//!
//! `conformance` needs `std` (the checks catch panics). The checks that need a team, and the
//! team cases of the others, are compiled with `threadteam` only, so a backend's tests without
//! it check `Par::Seq`.
//!
//! Moved from `colmat-core`'s matrix-product tests (#23, #53, #59; `colmat-kernels` since #60
//! step 2) and written against the trait in #60 (step 3).

mod gemmt;
mod lu;
mod monotone;
mod potrf;
mod prechecked;
// the check runs on teams, so it exists with them only
#[cfg(feature = "threadteam")]
mod scratch;
mod swap;
mod trsm;
pub use gemmt::*;
pub use lu::*;
pub use monotone::*;
pub use potrf::*;
pub use prechecked::*;
#[cfg(feature = "threadteam")]
pub use scratch::*;
pub use swap::*;
pub use trsm::*;

use crate::backend::{Backend, GemmCall};
use crate::matmul as on;
use crate::{Accum, Conj, Mat, Par, ParShape};
extern crate std;
use alloc::format;
use alloc::vec::Vec;
#[cfg(feature = "threadteam")]
use colmat_base::test_support::team_widths;
use colmat_base::test_support::{Strided, layouts};
use colmat_traits::{Complex, ComplexField, c32, c64};
use dyn_stack::StackReq;
use dyn_stack::{MemBuffer, MemStack};

/// The stack a run of a family's plan takes: its scratch on the caller-backed route at the
/// plan's estimate width (`ScratchReq::caller_backed`, #79).
macro_rules! family_stack {
	($($name:ident: $plan:ident, $scratch:ident, $estimate:ident;)*) => {$(
		pub(crate) fn $name<T: ComplexField, B: Backend<T>>(
			backend: &B,
			plan: &B::$plan,
		) -> StackReq {
			backend
				.$scratch(plan)
				.caller_backed(backend.$estimate(plan).width)
		}
	)*};
}

family_stack! {
	gemmt_stack: GemmtPlan, gemmt_scratch, gemmt_estimate;
	trsm_stack: TrsmPlan, trsm_scratch, trsm_estimate;
	potrf_leaf_stack: PotrfLeafPlan, potrf_leaf_scratch, potrf_leaf_estimate;
	swap_rows_stack: SwapRowsPlan, swap_rows_scratch, swap_rows_estimate;
	lu_leaf_stack: LuLeafPlan, lu_leaf_scratch, lu_leaf_estimate;
}

/// [`family_stack`]'s for the product, whose query also takes the largest domain width: the
/// plan's width, the participants being one domain on the caller-backed route.
pub(crate) fn gemm_stack<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &B::GemmPlan,
) -> StackReq {
	let width = backend.gemm_estimate(plan).width;
	backend.gemm_scratch(plan, width).caller_backed(width)
}

/// What the suite needs of a scalar: a value from two `f64`, its two components as `f64`, and
/// its precision. Implemented here for `f32`, `f64`, `c32` and `c64`; another scalar implements
/// it in its own crate.
///
/// The reference is summed in `f64`, so a scalar more precise than `f64` is held to the
/// reference's precision, not to its own: [`Scalar::EPS`] should then be `f64::EPSILON`.
pub trait Scalar:
	ComplexField + Copy + PartialEq + core::fmt::Debug + Send + Sync + 'static
{
	/// The unit roundoff's upper bound used in the error bound: the scalar's machine epsilon.
	const EPS: f64;
	/// The value `re + i·im` (`re` for a real scalar), rounded to the scalar.
	fn from_parts(re: f64, im: f64) -> Self;
	/// The real and imaginary parts, as `f64` (the imaginary part is 0 for a real scalar).
	fn to_parts(self) -> (f64, f64);
}

impl Scalar for f64 {
	const EPS: f64 = f64::EPSILON;
	fn from_parts(re: f64, _: f64) -> Self {
		re
	}
	fn to_parts(self) -> (f64, f64) {
		(self, 0.0)
	}
}
impl Scalar for f32 {
	const EPS: f64 = f32::EPSILON as f64;
	fn from_parts(re: f64, _: f64) -> Self {
		re as f32
	}
	fn to_parts(self) -> (f64, f64) {
		(self as f64, 0.0)
	}
}
impl Scalar for c64 {
	const EPS: f64 = f64::EPSILON;
	fn from_parts(re: f64, im: f64) -> Self {
		Complex::new(re, im)
	}
	fn to_parts(self) -> (f64, f64) {
		(self.re, self.im)
	}
}
impl Scalar for c32 {
	const EPS: f64 = f32::EPSILON as f64;
	fn from_parts(re: f64, im: f64) -> Self {
		Complex::new(re as f32, im as f32)
	}
	fn to_parts(self) -> (f64, f64) {
		(self.re as f64, self.im as f64)
	}
}

/// A small deterministic generator (SplitMix64) of values in `[-1, 1)`, so the suite needs no
/// dependency. Also used by this repository's own tests; not part of the suite's interface.
#[doc(hidden)]
pub struct Rng(pub u64);
impl Rng {
	#[allow(clippy::should_implement_trait)]
	pub fn next(&mut self) -> f64 {
		self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		z ^= z >> 31;
		(z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
	}
	/// A scalar whose parts are each drawn from `[-1, 1)`.
	pub fn scalar<T: Scalar>(&mut self) -> T {
		let re = self.next();
		T::from_parts(re, self.next())
	}
}

type C = (f64, f64);
fn mul((a, b): C, (c, d): C) -> C {
	(a * c - b * d, a * d + b * c)
}
fn conj_if((a, b): C, conj: Conj) -> C {
	if conj.is_conj() { (a, -b) } else { (a, b) }
}
/// The modulus of a complex number given by its parts. Not part of the suite's interface.
#[doc(hidden)]
pub fn abs((a, b): C) -> f64 {
	a.hypot(b)
}

/// The reference value of one element of `dst ← [dst +] α·op(lhs)·op(rhs)` and its error bound
/// (see the [module documentation](self)): `lhs(p)` and `rhs(p)` are the elements of the row of
/// `lhs` and the column of `rhs`. Not part of the suite's interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn reference<T: Scalar>(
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
			conj_if(lhs(p).to_parts(), conj_lhs),
			conj_if(rhs(p).to_parts(), conj_rhs),
		);
		let ab = mul(a, b);
		acc = (acc.0 + ab.0, acc.1 + ab.1);
		// `|a|·|b|` with one square root instead of two `hypot`s, which took most of the
		// suite's time; the operands are the suite's own, in `[-1, 1]`, so nothing overflows
		mag += ((a.0 * a.0 + a.1 * a.1) * (b.0 * b.0 + b.1 * b.1)).sqrt();
	}
	close(dst0, accum, alpha, k, acc, mag)
}

/// The reference value and its bound from the sum `acc` of the `k` products and the sum `mag` of
/// their moduli.
fn close<T: Scalar>(
	dst0: T,
	accum: Accum,
	alpha: T,
	k: usize,
	acc: C,
	mag: f64,
) -> (C, f64) {
	let mut out = mul(alpha.to_parts(), acc);
	let mut bound = (k as f64 + 2.0) * T::EPS * abs(alpha.to_parts()) * mag;
	if accum == Accum::Add {
		let d = dst0.to_parts();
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

/// A column-major matrix as separate `f64` parts, conjugated as asked, with the squared modulus
/// of every element: what [`reference_columns`] reads.
struct Parts {
	re: Vec<f64>,
	im: Vec<f64>,
	sq: Vec<f64>,
}

impl Parts {
	fn new<T: Scalar>(vals: impl Iterator<Item = T>, conj: Conj) -> Self {
		let len = vals.size_hint().0;
		let mut p = Self {
			re: Vec::with_capacity(len),
			im: Vec::with_capacity(len),
			sq: Vec::with_capacity(len),
		};
		for v in vals {
			let (re, im) = conj_if(v.to_parts(), conj);
			p.re.push(re);
			p.im.push(im);
			p.sq.push(re * re + im * im);
		}
		p
	}
}

/// [`reference`] of every element of an `m x n` product, column-major, bit for bit: the same
/// sums in the same order of `p`, taken a column of the result at a time, so that they vectorize
/// and read `lhs` along its columns. `dst0`, `lhs` (`m x k`) and `rhs` (`k x n`) are column-major.
#[allow(clippy::too_many_arguments)]
fn reference_columns<T: Scalar>(
	(m, n, k): (usize, usize, usize),
	dst0: impl Fn(usize, usize) -> T,
	accum: Accum,
	lhs: impl Fn(usize, usize) -> T,
	conj_lhs: Conj,
	rhs: impl Fn(usize, usize) -> T,
	conj_rhs: Conj,
	alpha: T,
) -> Vec<(C, f64)> {
	let a = Parts::new((0..m * k).map(|ip| lhs(ip % m, ip / m)), conj_lhs);
	let mut out = Vec::with_capacity(m * n);
	let (mut re, mut im, mut mag) = (
		alloc::vec![0.0; m],
		alloc::vec![0.0; m],
		alloc::vec![0.0; m],
	);
	for j in 0..n {
		re.fill(0.0);
		im.fill(0.0);
		mag.fill(0.0);
		for p in 0..k {
			let (br, bi) = conj_if(rhs(p, j).to_parts(), conj_rhs);
			let b_sq = br * br + bi * bi;
			let col = p * m..(p + 1) * m;
			let (ar, ai, a_sq) =
				(&a.re[col.clone()], &a.im[col.clone()], &a.sq[col]);
			let (re, im, mag) = (&mut re[..m], &mut im[..m], &mut mag[..m]);
			for i in 0..m {
				re[i] += ar[i] * br - ai[i] * bi;
				im[i] += ar[i] * bi + ai[i] * br;
				mag[i] += (a_sq[i] * b_sq).sqrt();
			}
		}
		out.extend((0..m).map(|i| {
			close(dst0(i, j), accum, alpha, k, (re[i], im[i]), mag[i])
		}));
	}
	out
}

/// How a product reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Entry {
	/// [`Backend::gemm_run`], with a stack of exactly the plan's scratch.
	Run,
	/// [`Backend::gemm_run_alloc`].
	RunAlloc,
	/// The driver, [`on::matmul_with_scratch`], with a stack of exactly [`on::matmul_scratch`].
	Driver,
}

/// Runs `dst ← [dst +] α·op(lhs)·op(rhs)` on strided buffers of the given layouts, and checks
/// every element against the reference, the padding of all three buffers, and, for `Replace`,
/// that `dst` was not read.
#[allow(clippy::too_many_arguments)]
#[track_caller]
fn check<T: Scalar, B: Backend<T>>(
	backend: &B,
	entry: Entry,
	rng: &mut Rng,
	(m, n, k): (usize, usize, usize),
	(ld, ll, lr): ((isize, isize), (isize, isize), (isize, isize)),
	accum: Accum,
	conj_lhs: Conj,
	conj_rhs: Conj,
) {
	let pad = T::from_parts(7.25, -3.5);
	let lhs_vals: Vec<T> = (0..m * k).map(|_| rng.scalar()).collect();
	let rhs_vals: Vec<T> = (0..k * n).map(|_| rng.scalar()).collect();
	let dst_vals: Vec<T> = (0..m * n)
		.map(|_| match accum {
			Accum::Replace => T::from_parts(f64::NAN, f64::NAN),
			Accum::Add => rng.scalar(),
		})
		.collect();
	let alpha: T = rng.scalar();
	let lhs = Strided::new(m, k, ll, pad, |i, p| lhs_vals[i + m * p]);
	let rhs = Strided::new(k, n, lr, pad, |p, j| rhs_vals[p + k * j]);
	let mut dst = Strided::new(m, n, ld, pad, |i, j| dst_vals[i + m * j]);
	let plan = || backend.gemm_plan(GemmCall::new(m, n, k), ParShape::Seq);
	match entry {
		Entry::Run => {
			let plan = plan();
			let mut buf = MemBuffer::new(gemm_stack(backend, &plan));
			backend.gemm_run(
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
		Entry::RunAlloc => backend.gemm_run_alloc(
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
				on::matmul_scratch(backend, m, n, k, ParShape::Seq)
					.caller_backed(1),
			);
			on::matmul_with_scratch(
				backend,
				dst.view_mut(),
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
		"{entry:?} {} {m}x{n}x{k} {ld:?} {ll:?} {lr:?} {accum:?} {conj_lhs:?} {conj_rhs:?}",
		core::any::type_name::<T>()
	);
	let want = reference_columns(
		(m, n, k),
		|i, j| dst_vals[i + m * j],
		accum,
		|i, p| lhs_vals[i + m * p],
		conj_lhs,
		|p, j| rhs_vals[p + k * j],
		conj_rhs,
		alpha,
	);
	for j in 0..n {
		for i in 0..m {
			let (want, bound) = want[i + m * j];
			let got = dst.get(i, j).to_parts();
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

/// The shapes of [`gemm_matches_the_reference`]: empty, depth 0, the vector and rank-one cases
/// (the driver's), tiles smaller and larger than a micro-kernel, both sides of a `16^3` small
/// product, and depths past one block. Without Miri, larger ones too.
fn shapes() -> Vec<(usize, usize, usize)> {
	let mut s = alloc::vec![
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
		s.extend([
			(33, 5, 300),
			(9, 9, 260),
			(70, 3, 3),
			(16, 16, 16),
			(17, 16, 16),
		]);
	}
	s
}

/// The result and its error bound (see the [module documentation](self)): through the driver,
/// every third layout triple of every shape (every ninth for the deep shapes, of more than
/// 10 000 multiply-adds) with each of the eight modes (accumulation and conjugations); through
/// [`Backend::gemm_run`] and [`Backend::gemm_run_alloc`] alternately, one triple in three of
/// those, on the shapes the driver hands to a backend. Under Miri, each layout of each operand once
/// per shape, with one mode, through `gemm_run` where the shape reaches the backend and through
/// the driver otherwise.
///
/// # Panics
///
/// On the first element out of its bound, or a write outside `dst`.
#[track_caller]
pub fn gemm_matches_the_reference<T: Scalar, B: Backend<T>>(backend: &B) {
	let mut rng = Rng(0x5eed);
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
		let backend_shape = m >= 2 && n >= 2 && k >= 2;
		let (ds, ls, rs) = (layouts(m, n), layouts(m, k), layouts(k, n));
		if cfg!(miri) {
			let entry = if backend_shape {
				Entry::Run
			} else {
				Entry::Driver
			};
			for t in 0..ds.len() {
				let (accum, conj_lhs, conj_rhs) = modes(t);
				let lay =
					(ds[t], ls[(5 * t) % ls.len()], rs[(11 * t) % rs.len()]);
				check(
					backend,
					entry,
					&mut rng,
					(m, n, k),
					lay,
					accum,
					conj_lhs,
					conj_rhs,
				);
			}
			continue;
		}
		// the deep shapes cost `k` per element of the reference: one triple in three times more
		let every = if m * n * k > 10_000 { 9 } else { 3 };
		let mut idx = 0usize;
		for ld in &ds {
			for ll in &ls {
				for lr in &rs {
					idx += 1;
					let mut entries = Vec::new();
					if idx.is_multiple_of(every) {
						entries.push(Entry::Driver);
					}
					if backend_shape && idx.is_multiple_of(3 * every) {
						entries.push(if idx.is_multiple_of(6 * every) {
							Entry::RunAlloc
						} else {
							Entry::Run
						});
					}
					for entry in entries {
						for t in 0..8 {
							let (accum, conj_lhs, conj_rhs) = modes(t);
							check(
								backend,
								entry,
								&mut rng,
								(m, n, k),
								(*ld, *ll, *lr),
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

/// A plan is a pure function of the call and the `ParShape` (§5.2, §5.5): two plans of the same
/// inputs are equal, and the estimate's width is at least 1 and at most the `ParShape`'s degree.
///
/// # Panics
///
/// When two plans of the same inputs differ, or an estimate's width is out of range.
#[track_caller]
pub fn gemm_plan_is_a_function_of_its_inputs<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	#[cfg(feature = "threadteam")]
	let pars = [ParShape::Seq, ParShape::team(2), ParShape::team(4)];
	#[cfg(not(feature = "threadteam"))]
	let pars = [ParShape::Seq];
	for (m, n, k) in [
		(2, 2, 2),
		(3, 5, 7),
		(16, 16, 16),
		(100, 100, 100),
		(300, 200, 100),
	] {
		let call = GemmCall::new(m, n, k);
		for par in pars {
			let p = backend.gemm_plan(call, par);
			assert!(
				p == backend.gemm_plan(call, par),
				"{m}x{n}x{k} {par:?}: two plans differ: {p:?}"
			);
			let e = backend.gemm_estimate(&p);
			assert!(
				(1..=par.degree()).contains(&e.width),
				"{m}x{n}x{k} {par:?}: the estimate's width {} is not in 1..={}",
				e.width,
				par.degree()
			);
			assert!(
				e == backend.gemm_estimate(&p),
				"{m}x{n}x{k} {par:?}: two estimates of one plan differ"
			);
			assert!(
				gemm_stack(backend, &p) == gemm_stack(backend, &p),
				"{m}x{n}x{k} {par:?}: two scratch queries of one plan differ"
			);
		}
	}
}

/// The shapes of the team checks for `T`: products the driver hands to the backend (both splits
/// of the output, a thin one, a deep one), and the driver's own matrix-vector and rank-one
/// shapes, large enough to pay for a team; `257 x 3 x 513` and `130 x 130 x 1024`, whose tiles
/// of at most `64 x 64` `t4a-gemm` blocked differently from the whole product until
/// tensor4all/t4a-gemm#25 (#45); and shapes whose whole product passes `t4a-gemm`'s SME gate
/// while its tiles on a team may not (#53), which only an SME host (an Apple M4 or later) tells
/// apart.
#[doc(hidden)]
pub fn team_shapes<T>() -> Vec<(usize, usize, usize)> {
	let mut s = alloc::vec![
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

/// `dst ← α·lhs·rhs` on `Par::Seq` (`width` 1) or a team of `width`, through the driver: with
/// `stacked`, [`on::matmul_with_scratch`] (the backend's [`Backend::gemm_run`]); otherwise
/// [`on::matmul`] ([`Backend::gemm_run_alloc`]).
#[cfg(feature = "threadteam")]
fn team_product<T: Scalar, B: Backend<T>>(
	backend: &B,
	a: &Mat<T>,
	b: &Mat<T>,
	width: usize,
	stacked: bool,
) -> Mat<T> {
	use colmat_base::utils::team::with_team;
	let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
	let alpha = T::from_parts(1.5, -0.25);
	let mut dst = Mat::<T>::zeros(m, n);
	let mut go = |par: Par<'_>| {
		if stacked {
			let mut buf = MemBuffer::new(
				on::matmul_scratch(backend, m, n, k, par.shape())
					.caller_backed(par.degree()),
			);
			on::matmul_with_scratch(
				backend,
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
			on::matmul(backend, &mut dst, Accum::Replace, a, b, alpha, par);
		}
	};
	if width == 1 {
		go(Par::Seq);
	} else {
		with_team(width, go);
	}
	dst
}

/// Run-to-run reproducibility (§5.5): two calls with the same shape and the same width,
/// `Par::Seq` or a team of 2 to 8, give the same bits, through both entries.
///
/// Whether a shape runs on a team at all depends on the backend's plan, the host and the type;
/// the suite does not require it.
///
/// # Panics
///
/// When two calls at one width differ.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn gemm_is_reproducible_per_width<T: Scalar, B: Backend<T>>(backend: &B) {
	let mut rng = Rng(11);
	let name = core::any::type_name::<T>();
	for (m, n, k) in team_shapes::<T>() {
		let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
		for width in team_widths() {
			for stacked in [false, true] {
				let first = team_product(backend, &a, &b, width, stacked);
				let again = team_product(backend, &a, &b, width, stacked);
				assert!(
					first == again,
					"{name} {m}x{n}x{k} width {width} stacked {stacked}: the result changed \
					 between calls"
				);
			}
		}
	}
}

/// Across widths only the error bound is guaranteed (§5.3, §5.5): `Par::Seq` and every team of
/// 2 to 8, through both entries, are each within the reference bound of every element, so any
/// two of them agree within twice that bound. Prints how many elements of a team result differ
/// from `Par::Seq` and the largest difference relative to the bound.
///
/// # Panics
///
/// On the first element out of its bound.
#[cfg(feature = "threadteam")]
#[track_caller]
pub fn gemm_is_within_the_bound_across_widths<T: Scalar, B: Backend<T>>(
	backend: &B,
) {
	let mut rng = Rng(17);
	let name = core::any::type_name::<T>();
	let alpha = T::from_parts(1.5, -0.25);
	for (m, n, k) in team_shapes::<T>() {
		let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
		let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
		let want = reference_columns(
			(m, n, k),
			|_, _| T::from_parts(0.0, 0.0),
			Accum::Replace,
			|i, p| a[(i, p)],
			Conj::No,
			|p, j| b[(p, j)],
			Conj::No,
			alpha,
		);
		let seq = team_product(backend, &a, &b, 1, false);
		for width in team_widths() {
			for stacked in [false, true] {
				let got = team_product(backend, &a, &b, width, stacked);
				let (mut differ, mut worst) = (0usize, 0.0f64);
				for j in 0..n {
					for i in 0..m {
						let ((w, bound), g) =
							(want[i + m * j], got[(i, j)].to_parts());
						let err = abs((g.0 - w.0, g.1 - w.1));
						assert!(
							err <= bound,
							"{name} {m}x{n}x{k} width {width} stacked {stacked} ({i}, {j}): \
							 {err} > {bound}"
						);
						if got[(i, j)] != seq[(i, j)] {
							let s = seq[(i, j)].to_parts();
							differ += 1;
							worst =
								worst.max(abs((g.0 - s.0, g.1 - s.1)) / bound);
						}
					}
				}
				if differ > 0 {
					std::println!(
						"{name} {m}x{n}x{k} width {width} stacked {stacked}: {differ} of {} \
						 elements differ from Par::Seq, at most {worst:.3} of the bound",
						m * n
					);
				}
			}
		}
	}
}

/// Validation before writing (§5.4, #59): [`Backend::gemm_run`] panics, and leaves `dst` as it
/// was, when `par` is not of the plan's shape (planned for a team of four and run on one thread;
/// planned for one thread and run on a team of two), when the views are not of the plan's call,
/// and when the stack is empty while the plan needs scratch (at `Par::Seq` and on a team of
/// four); with the right inputs it runs. [`Backend::gemm_run_prechecked`] panics on that empty
/// stack too, at `Par::Seq`, though it may write first (#83). The driver panics on operands of
/// mismatched shapes.
///
/// # Panics
///
/// When a check does not hold.
#[track_caller]
pub fn gemm_run_checks_its_inputs<T: Scalar, B: Backend<T>>(backend: &B) {
	use std::panic::{AssertUnwindSafe, catch_unwind};
	let (m, n, k) = (128, 128, 128);
	let mut rng = Rng(31);
	let a = Mat::<T>::from_fn(m, k, |_, _| rng.scalar());
	let b = Mat::<T>::from_fn(k, n, |_, _| rng.scalar());
	let before = Mat::<T>::from_fn(m, n, |_, _| rng.scalar());
	let one = T::from_parts(1.0, 0.0);
	// runs `plan` on the first `rows` rows, with the plan's scratch or, when `empty`, an empty
	// stack; returns whether it panicked, and `dst`
	// `prechecked` runs `Backend::gemm_run_prechecked` instead
	let attempt_with = |plan: &B::GemmPlan,
	                    rows: usize,
	                    empty: bool,
	                    prechecked: bool,
	                    par: Par<'_>| {
		let mut dst = before.as_ref().subrows(0, rows).to_owned();
		let req = gemm_stack(backend, plan);
		let mut buf = MemBuffer::new(req);
		let len = if empty { 0 } else { req.size_bytes() };
		let lhs = a.as_ref().subrows(0, rows);
		let r = catch_unwind(AssertUnwindSafe(|| {
			let (dst, lhs, rhs) = (
				dst.as_mut().as_dyn_stride_mut(),
				lhs.as_dyn_stride(),
				b.as_ref().as_dyn_stride(),
			);
			let stack = MemStack::new(&mut buf[..len]);
			if prechecked {
				backend.gemm_run_prechecked(
					plan,
					dst,
					Accum::Add,
					lhs,
					Conj::No,
					rhs,
					Conj::No,
					&one,
					par,
					stack,
				)
			} else {
				backend.gemm_run(
					plan,
					dst,
					Accum::Add,
					lhs,
					Conj::No,
					rhs,
					Conj::No,
					&one,
					par,
					stack,
				)
			}
		}));
		(r.is_err(), dst)
	};
	let attempt =
		|plan: &B::GemmPlan, rows: usize, empty: bool, par: Par<'_>| {
			attempt_with(plan, rows, empty, false, par)
		};
	let name = core::any::type_name::<T>();
	let call = GemmCall::new(m, n, k);
	let unchanged =
		|dst: &Mat<T>| *dst == before.as_ref().subrows(0, dst.nrows());

	#[cfg(feature = "threadteam")]
	{
		use colmat_base::utils::team::with_team;
		let plan = backend.gemm_plan(call, ParShape::team(4));
		let (panicked, dst) = attempt(&plan, m, false, Par::Seq);
		assert!(
			panicked && unchanged(&dst),
			"{name}: a team plan run on Par::Seq"
		);

		let plan = backend.gemm_plan(call, ParShape::Seq);
		let (panicked, dst) = with_team(2, |par| attempt(&plan, m, false, par));
		assert!(
			panicked && unchanged(&dst),
			"{name}: a Seq plan run on a team"
		);

		// a plain-pool token has no workspace: another route, so another plan (#79)
		let (panicked, dst) = with_team(2, |par| {
			assert!(
				par.shape().has_workspace(),
				"{name}: `with_team` hands out a team with a workspace"
			);
			let plan =
				backend.gemm_plan(call, par.shape().with_workspace(None));
			attempt(&plan, m, false, par)
		});
		assert!(
			panicked && unchanged(&dst),
			"{name}: a plan of a plain-pool token run on a team with a workspace"
		);
	}

	let plan = backend.gemm_plan(call, ParShape::Seq);

	let (panicked, dst) = attempt(&plan, m / 2, false, Par::Seq);
	assert!(panicked && unchanged(&dst), "{name}: views of another call");

	let widths: &[usize] = if cfg!(feature = "threadteam") {
		&[1, 4]
	} else {
		&[1]
	};
	for &width in widths {
		let run = |par: Par<'_>| {
			let plan = backend.gemm_plan(call, par.shape());
			if gemm_stack(backend, &plan).size_bytes() == 0 {
				return None;
			}
			Some(attempt(&plan, m, true, par))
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

	// The prechecked method must still panic on a short stack, though it may write first
	// (#98 review): with debug assertions a backend that skips its check asserts the
	// stack instead.
	if gemm_stack(backend, &plan).size_bytes() != 0 {
		let (panicked, _) = attempt_with(&plan, m, true, true, Par::Seq);
		assert!(
			panicked,
			"{name}: gemm_run_prechecked ran on an empty stack for a plan with scratch"
		);
	}

	let (panicked, dst) = attempt(&plan, m, false, Par::Seq);
	assert!(!panicked, "{name}: the right inputs panicked");
	assert!(!unchanged(&dst), "{name}: the right inputs did not write");

	let r = catch_unwind(AssertUnwindSafe(|| {
		let mut c = Mat::<T>::zeros(m, 2);
		let b = Mat::<T>::zeros(k + 1, 2);
		on::matmul(backend, &mut c, Accum::Replace, &a, &b, one, Par::Seq);
	}));
	assert!(
		r.is_err(),
		"{name}: the driver ran operands of mismatched shapes"
	);
}

/// One `#[test]` per check of the suite and per scalar, on a backend: `$backend` is an
/// expression evaluated in each test, and each `$module: $T` writes a module `$module` of tests
/// for the scalar `$T` (a [`Scalar`]). The module and `$T` are resolved in the calling module.
///
/// ```ignore
/// colmat_primitives::backend_conformance_tests!(MyBackend::new(); on_f64: f64, on_c64: c64);
/// ```
///
/// writes `mod on_f64 { #[test] fn gemm_matches_the_reference() { ... } ... }` and the same for
/// `c64`, with one test per check of every primitive (`gemm_*`, `gemmt_*`, `trsm_*`,
/// `potrf_leaf_*`, `swap_rows_*`, `lu_leaf_*`). A module
/// may not be named after a primitive type (`f64`), which it would shadow.
///
/// A backend with documented exceptions to the residual bound of the triangular solve or of the
/// Cholesky leaf passes them as a [`TrsmBound`](crate::conformance::TrsmBound) (`trsm_bound:`)
/// or a [`PotrfLeafBound`](crate::conformance::PotrfLeafBound) (`potrf_leaf_bound:`, after
/// `trsm_bound:` when both are given), expressions evaluated in each test that takes them:
///
/// ```ignore
/// colmat_primitives::backend_conformance_tests!(
///     MyBackend::new();
///     trsm_bound: my_crate::documented_trsm_bound();
///     on_f64: f64, on_c64: c64
/// );
/// ```
///
/// Without `colmat-primitives`'s feature `threadteam`, the checks that need a team are not
/// written, and the others check `Par::Seq` only. Under Miri, where threadteam's pool does not
/// run, the checks that need a team are ignored, and so are the checks of validation, whose
/// products of order 128 are too slow there.
#[cfg(feature = "threadteam")]
#[macro_export]
macro_rules! backend_conformance_tests {
	(
		$backend:expr;
		trsm_bound: $bound:expr;
		potrf_leaf_bound: $pbound:expr;
		$($module:ident: $T:ty),+ $(,)?
	) => {
		$(
			mod $module {
				#[allow(unused_imports)]
				use super::*;
				type Scalar = $T;

				#[test]
				fn gemm_matches_the_reference() {
					$crate::conformance::gemm_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn scratch_is_monotone() {
					$crate::conformance::scratch_is_monotone::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemm_plan_is_a_function_of_its_inputs() {
					$crate::conformance::gemm_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn gemmt_matches_the_reference() {
					$crate::conformance::gemmt_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemmt_plan_is_a_function_of_its_inputs() {
					$crate::conformance::gemmt_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn gemm_run_prechecked_matches_run() {
					$crate::conformance::gemm_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemmt_run_prechecked_matches_run() {
					$crate::conformance::gemmt_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn trsm_run_prechecked_matches_run() {
					$crate::conformance::trsm_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn trsm_matches_the_reference() {
					$crate::conformance::trsm_matches_the_reference_with::<Scalar, _>(
						&$backend, &$bound,
					);
				}
				#[test]
				fn trsm_plan_is_a_function_of_its_inputs() {
					$crate::conformance::trsm_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn potrf_leaf_matches_the_reference() {
					$crate::conformance::potrf_leaf_matches_the_reference_with::<Scalar, _>(
						&$backend, &$pbound,
					);
				}
				#[test]
				fn potrf_leaf_regularizes() {
					$crate::conformance::potrf_leaf_regularizes::<Scalar, _>(&$backend);
				}
				#[test]
				fn potrf_leaf_is_reproducible() {
					$crate::conformance::potrf_leaf_is_reproducible::<Scalar, _>(&$backend);
				}
				#[test]
				fn potrf_leaf_plan_is_a_function_of_its_inputs() {
					$crate::conformance::potrf_leaf_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				fn swap_rows_matches_the_reference() {
					$crate::conformance::swap_rows_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn swap_rows_plan_is_a_function_of_its_inputs() {
					$crate::conformance::swap_rows_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				fn lu_leaf_matches_the_reference() {
					$crate::conformance::lu_leaf_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_pivots() {
					$crate::conformance::lu_leaf_pivots::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_is_reproducible() {
					$crate::conformance::lu_leaf_is_reproducible::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_plan_is_a_function_of_its_inputs() {
					$crate::conformance::lu_leaf_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn runs_on_the_scratch_of_its_estimate_width() {
					$crate::conformance::runs_on_the_scratch_of_its_estimate_width::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemm_run_checks_its_inputs() {
					$crate::conformance::gemm_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemmt_run_checks_its_inputs() {
					$crate::conformance::gemmt_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn trsm_run_checks_its_inputs() {
					$crate::conformance::trsm_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn potrf_leaf_run_checks_its_inputs() {
					$crate::conformance::potrf_leaf_run_checks_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn swap_rows_run_checks_its_inputs() {
					$crate::conformance::swap_rows_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn lu_leaf_run_checks_its_inputs() {
					$crate::conformance::lu_leaf_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn swap_rows_matches_the_reference_on_teams() {
					$crate::conformance::swap_rows_matches_the_reference_on_teams::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemm_is_reproducible_per_width() {
					$crate::conformance::gemm_is_reproducible_per_width::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemm_is_within_the_bound_across_widths() {
					$crate::conformance::gemm_is_within_the_bound_across_widths::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemmt_is_reproducible_per_width() {
					$crate::conformance::gemmt_is_reproducible_per_width::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn gemmt_is_within_the_bound_across_widths() {
					$crate::conformance::gemmt_is_within_the_bound_across_widths::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn trsm_is_reproducible_per_width() {
					$crate::conformance::trsm_is_reproducible_per_width::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "threadteam's pool does not run under Miri")]
				fn trsm_is_within_the_bound_across_widths() {
					$crate::conformance::trsm_is_within_the_bound_across_widths_with::<
						Scalar,
						_,
					>(&$backend, &$bound);
				}
			}
		)+
	};
	($backend:expr; trsm_bound: $bound:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $bound;
			potrf_leaf_bound: $crate::conformance::PotrfLeafBound::default();
			$($module: $T),+
		);
	};
	($backend:expr; potrf_leaf_bound: $pbound:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $crate::conformance::TrsmBound::default();
			potrf_leaf_bound: $pbound;
			$($module: $T),+
		);
	};
	($backend:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $crate::conformance::TrsmBound::default();
			potrf_leaf_bound: $crate::conformance::PotrfLeafBound::default();
			$($module: $T),+
		);
	};
}

/// One `#[test]` per check of the suite and per scalar, on a backend: `$backend` is an
/// expression evaluated in each test, and each `$module: $T` writes a module `$module` of tests
/// for the scalar `$T` (a [`Scalar`]). The module and `$T` are resolved in the calling module.
///
/// ```ignore
/// colmat_primitives::backend_conformance_tests!(MyBackend::new(); on_f64: f64, on_c64: c64);
/// ```
///
/// writes `mod on_f64 { #[test] fn gemm_matches_the_reference() { ... } ... }` and the same for
/// `c64`, with one test per check of every primitive (`gemm_*`, `gemmt_*`, `trsm_*`,
/// `potrf_leaf_*`, `swap_rows_*`, `lu_leaf_*`). A module
/// may not be named after a primitive type (`f64`), which it would shadow.
///
/// A backend with documented exceptions to the residual bound of the triangular solve or of the
/// Cholesky leaf passes them as a [`TrsmBound`](crate::conformance::TrsmBound) (`trsm_bound:`)
/// or a [`PotrfLeafBound`](crate::conformance::PotrfLeafBound) (`potrf_leaf_bound:`, after
/// `trsm_bound:` when both are given), expressions evaluated in each test that takes them:
///
/// ```ignore
/// colmat_primitives::backend_conformance_tests!(
///     MyBackend::new();
///     trsm_bound: my_crate::documented_trsm_bound();
///     on_f64: f64, on_c64: c64
/// );
/// ```
///
/// Without `colmat-primitives`'s feature `threadteam`, the checks that need a team are not
/// written, and the others check `Par::Seq` only. Under Miri, where threadteam's pool does not
/// run, the checks that need a team are ignored, and so are the checks of validation, whose
/// products of order 128 are too slow there.
#[cfg(not(feature = "threadteam"))]
#[macro_export]
macro_rules! backend_conformance_tests {
	(
		$backend:expr;
		trsm_bound: $bound:expr;
		potrf_leaf_bound: $pbound:expr;
		$($module:ident: $T:ty),+ $(,)?
	) => {
		$(
			mod $module {
				#[allow(unused_imports)]
				use super::*;
				type Scalar = $T;

				#[test]
				fn gemm_matches_the_reference() {
					$crate::conformance::gemm_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn scratch_is_monotone() {
					$crate::conformance::scratch_is_monotone::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemm_plan_is_a_function_of_its_inputs() {
					$crate::conformance::gemm_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn gemmt_matches_the_reference() {
					$crate::conformance::gemmt_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemmt_plan_is_a_function_of_its_inputs() {
					$crate::conformance::gemmt_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn gemm_run_prechecked_matches_run() {
					$crate::conformance::gemm_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn gemmt_run_prechecked_matches_run() {
					$crate::conformance::gemmt_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn trsm_run_prechecked_matches_run() {
					$crate::conformance::trsm_run_prechecked_matches_run::<Scalar, _>(&$backend);
				}
				#[test]
				fn trsm_matches_the_reference() {
					$crate::conformance::trsm_matches_the_reference_with::<Scalar, _>(
						&$backend, &$bound,
					);
				}
				#[test]
				fn trsm_plan_is_a_function_of_its_inputs() {
					$crate::conformance::trsm_plan_is_a_function_of_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn potrf_leaf_matches_the_reference() {
					$crate::conformance::potrf_leaf_matches_the_reference_with::<Scalar, _>(
						&$backend, &$pbound,
					);
				}
				#[test]
				fn potrf_leaf_regularizes() {
					$crate::conformance::potrf_leaf_regularizes::<Scalar, _>(&$backend);
				}
				#[test]
				fn potrf_leaf_is_reproducible() {
					$crate::conformance::potrf_leaf_is_reproducible::<Scalar, _>(&$backend);
				}
				#[test]
				fn potrf_leaf_plan_is_a_function_of_its_inputs() {
					$crate::conformance::potrf_leaf_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				fn swap_rows_matches_the_reference() {
					$crate::conformance::swap_rows_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn swap_rows_plan_is_a_function_of_its_inputs() {
					$crate::conformance::swap_rows_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				fn lu_leaf_matches_the_reference() {
					$crate::conformance::lu_leaf_matches_the_reference::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_pivots() {
					$crate::conformance::lu_leaf_pivots::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_is_reproducible() {
					$crate::conformance::lu_leaf_is_reproducible::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_plan_is_a_function_of_its_inputs() {
					$crate::conformance::lu_leaf_plan_is_a_function_of_its_inputs::<
						Scalar,
						_,
					>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "a product of order 128 is too slow under Miri")]
				fn gemm_run_checks_its_inputs() {
					$crate::conformance::gemm_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "a product of order 128 is too slow under Miri")]
				fn gemmt_run_checks_its_inputs() {
					$crate::conformance::gemmt_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				#[cfg_attr(miri, ignore = "a solve of order 128 is too slow under Miri")]
				fn trsm_run_checks_its_inputs() {
					$crate::conformance::trsm_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				fn potrf_leaf_run_checks_its_inputs() {
					$crate::conformance::potrf_leaf_run_checks_its_inputs::<Scalar, _>(
						&$backend,
					);
				}
				#[test]
				fn swap_rows_run_checks_its_inputs() {
					$crate::conformance::swap_rows_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
				#[test]
				fn lu_leaf_run_checks_its_inputs() {
					$crate::conformance::lu_leaf_run_checks_its_inputs::<Scalar, _>(&$backend);
				}
			}
		)+
	};
	($backend:expr; trsm_bound: $bound:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $bound;
			potrf_leaf_bound: $crate::conformance::PotrfLeafBound::default();
			$($module: $T),+
		);
	};
	($backend:expr; potrf_leaf_bound: $pbound:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $crate::conformance::TrsmBound::default();
			potrf_leaf_bound: $pbound;
			$($module: $T),+
		);
	};
	($backend:expr; $($module:ident: $T:ty),+ $(,)?) => {
		$crate::backend_conformance_tests!(
			$backend;
			trsm_bound: $crate::conformance::TrsmBound::default();
			potrf_leaf_bound: $crate::conformance::PotrfLeafBound::default();
			$($module: $T),+
		);
	};
}
