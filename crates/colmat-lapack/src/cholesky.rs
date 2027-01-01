//! The Cholesky factorization `A = L·Lᴴ` of a Hermitian positive definite matrix (#75), and the
//! solve with its factor, on any backend.
//!
//! # The factorization
//!
//! [`llt_in_place`] factors the lower triangle of an `n x n` column-major `a` (row stride 1) in
//! place, with the contract of the backend's leaf ([`colmat_primitives::potrf`]):
//!
//! - **On success:** the lower triangle holds `L`, with `L·Lᴴ = A + E`. `E` is real and diagonal,
//!   and nonzero exactly at the pivots the dynamic regularization replaced, whose number is
//!   [`LltInfo::dynamic_regularization_count`]; there `L[j, j] = sqrt(delta)`. Without
//!   regularization, `E = 0`.
//! - **On failure:** [`LltError::NonPositivePivot`] holds the index, in the whole matrix, of the
//!   first pivot that is not positive (after the regularization, if on). The columns before the
//!   start of the top-level block that holds it hold `L` (a block of the top level is
//!   `min(n.next_power_of_two() / 2, block)` wide, see below); the rest of the lower triangle is
//!   unspecified.
//! - The entries above the diagonal are neither read nor written.
//!
//! A row-major `a` is not taken: factoring it in place would need a copy, which belongs with the
//! owned factor of the facade (the maintainer on #75). The caller copies it into a column-major
//! buffer.
//!
//! A caller that factors many matrices of one shape, column stride and parallelism can build
//! the [`LltPlan`] once and pass it to [`llt_in_place_with_plan`], which skips the plan and its scratch bound
//! at every call and gives the bits of [`llt_in_place`] (#83, step 3 (c), proposed in this trial).
//!
//! It is colmat-rs's right-looking recursion (`cholesky_recursion_right_looking`), which
//! colmat-rs's LLT runs (its left-looking branch is switched off, `true ||`):
//!
//! - an order at or below the leaf width is factored by the backend's leaf
//!   ([`Backend::potrf_leaf_run`]), on the calling thread;
//! - a larger one is cut into blocks of `min(n.next_power_of_two() / 2, block)` columns; for each,
//!   in order, its diagonal block is factored by the same recursion (with that block's width as
//!   its block), the panel below it is solved (`A10ᵀ ← conj(A00)⁻¹·A10ᵀ`, the backend's `trsm`)
//!   and the trailing lower triangle is updated (`A11 ← A11 - A10·A10ᴴ`, the backend's `gemmt`),
//!   both on the team of `par`.
//!
//! The blocking is colmat-rs's ([`LltBlocking::of`]): leaves of 32 and blocks of 64 for `f64`
//! and `c64` (colmat-rs#192, with its measurements in `llt/factor.rs`), leaves of 64 and blocks
//! of 128 otherwise. It is a constant of this driver (`kernel-selection.md` §11.11).
//!
//! # The solve
//!
//! [`llt_solve_in_place`] solves `A·X = B` in place with the factor: `L·Y = B`, then `Lᴴ·X = Y`,
//! two calls of the backend's `trsm` (colmat-rs `llt::solve::solve_in_place_with_conj`).
//!
//! # Scratch
//!
//! The scratch of a call is the largest scratch of the primitives it runs, over the whole
//! recursion. The primitives' plans see the strides (`trsm`'s right-hand side, the leaf's
//! staging), so the query takes the column stride of `a` (`kernel-selection.md` §11.10). At a
//! level of order `m` with blocks of `bs`, the block starting at `j` (of width
//! `b = min(bs, m - j)`, with `rest = m - j - b`) runs:
//!
//! - its diagonal block: the same recursion on order `b`, down to the leaf
//!   (`PotrfLeafCall::new(b, 1, col_stride)`);
//! - the panel solve: `trsm` with a `b x b` lower triangle and the `b x rest` right-hand side
//!   `A10ᵀ`, of strides `(col_stride, 1)`;
//! - the trailing update: `gemmt` of order `rest` and depth `b`.
//!
//! A call allocates nothing else if the backend keeps its contract.
//!
//! # Provenance
//!
//! Ported from colmat-rs `faer/src/linalg/cholesky/ldlt/factor.rs` (`cholesky_recursion_right_looking`,
//! `cholesky_block_left_looking`) and `faer/src/linalg/cholesky/llt/{factor,solve}.rs` at
//! `45a5be2` (MIT, faer's notice in `LICENSE-faer`). Changed in this trial:
//!
//! - the leaf, the panel solve and the trailing update are the backend's primitives (#60);
//! - the leaf sets a regularized pivot's diagonal to `sqrt(delta)` (tensor4all/colmat-rs#332,
//!   which colmat-rs fixed in `55bf149f`), so a regularized factorization above the leaf width no
//!   longer turns into non-finite entries;
//! - only a column-major `a` is taken (the maintainer on #75);
//! - the leaf's pivots' roots are the leaf's scratch, not a temporary of the driver;
//! - the blocking is chosen by the size of the real type (8 bytes: `f64`, `c64`) where colmat-rs
//!   tests for its native `f64` and `c64`; the two agree on this repository's scalars.

use colmat_base::mat::{MatMut, MatRef};
use colmat_base::workspace::{ScratchReq, take_region};
use colmat_base::{Accum, Conj, Par, ParShape};
use colmat_primitives::backend::{Backend, GemmtCall, PotrfLeafCall, TrsmCall};
use colmat_primitives::gemmt::gemmt_scratch;
use colmat_primitives::potrf::{NonPositivePivot, Regularization};
use colmat_primitives::trsm::{Triangular, trsm_scratch, trsm_with_scratch};
use colmat_traits::ComplexField;
use colmat_traits::math_utils::*;
use dyn_stack::MemStack;
use reborrow::*;

pub use colmat_primitives::potrf::Regularization as LltRegularization;

/// What a successful factorization reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LltInfo {
	/// The number of pivots the dynamic regularization replaced (colmat-rs's
	/// `LltInfo::dynamic_regularization_count`).
	pub dynamic_regularization_count: usize,
}

/// Why a factorization failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LltError {
	/// The pivot `index` (from 0, in the whole matrix) is not positive (see the [module
	/// documentation](self) for what `a` then holds).
	NonPositivePivot {
		/// Its index.
		index: usize,
	},
}

impl core::fmt::Display for LltError {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		match self {
			Self::NonPositivePivot { index } => {
				write!(f, "the pivot {index} is not positive")
			},
		}
	}
}

impl core::error::Error for LltError {}

/// The blocking of the recursion: the widest order the leaf takes, and the widest block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LltBlocking {
	/// An order at or below it is factored by the leaf.
	pub leaf: usize,
	/// The widest block of a level of the recursion.
	pub block: usize,
}

impl LltBlocking {
	/// colmat-rs's blocking for `T`: leaves of 32 and blocks of 64 when the real type is 8 bytes
	/// (`f64`, `c64`; colmat-rs#192), leaves of 64 and blocks of 128 otherwise (colmat-rs's LDLT
	/// defaults, which its LLT keeps for the other scalars).
	///
	/// With the `tuning` feature (#101), `COLMAT_LLT_LEAF` and `COLMAT_LLT_BLOCK` override
	/// `leaf` and `block` respectively; when unset, the defaults above apply unchanged.
	pub fn of<T: ComplexField>() -> Self {
		let default = if core::mem::size_of::<T::Real>() == 8 {
			Self {
				leaf: 32,
				block: 64,
			}
		} else {
			Self {
				leaf: 64,
				block: 128,
			}
		};
		#[cfg(feature = "tuning")]
		{
			let cfg = colmat_primitives::tuning::current();
			Self {
				leaf: cfg
					.llt_leaf
					.map_or(default.leaf, core::num::NonZeroUsize::get),
				block: cfg
					.llt_block
					.map_or(default.block, core::num::NonZeroUsize::get),
			}
		}
		#[cfg(not(feature = "tuning"))]
		default
	}
}

/// The block width of one level of the recursion over an order `n` above the leaf width, with
/// `block` the widest (colmat-rs `cholesky_recursion_right_looking`).
#[inline]
fn level_block(n: usize, block: usize) -> usize {
	Ord::min(n.next_power_of_two() / 2, block)
}

/// The plan of [`llt_in_place`]: the order and column stride of `a`, the parallelism, the
/// blocking, and the scratch the factorization takes. `Copy`, and cheap to make: the scratch is
/// a bound computed from a few plans at the largest shapes the recursion runs, not a walk of the
/// recursion (#83).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LltPlan {
	n: usize,
	col_stride: isize,
	par: ParShape,
	blocking: LltBlocking,
	#[cfg(feature = "tuning")]
	tuning: colmat_primitives::tuning::TuningConfig,
	scratch: ScratchReq,
}

impl LltPlan {
	/// The plan of [`llt_in_place`] for an `n x n` column-major `a` of column stride
	/// `col_stride` on a `Par` of shape `par`, on `backend`.
	///
	/// Its scratch holds the request of every plan the recursion runs: the leaves are at most
	/// `min(n, leaf)` wide, the panel solves at most `level_block(n)` of order with at most `n`
	/// right-hand sides (strides swapped), the trailing updates at most `n` of order and
	/// `level_block(n)` deep, all on `par`. The backend's scratch is monotone in each
	/// ([`Backend::trsm_scratch`]), so the plans at those shapes stand for all.
	pub fn new<T: ComplexField, B: Backend<T>>(
		backend: &B,
		n: usize,
		col_stride: isize,
		par: ParShape,
	) -> Self {
		colmat_primitives::probe_hooks::note_driver_plan();
		let blocking = LltBlocking::of::<T>();
		let leaf = Ord::min(n, blocking.leaf);
		let mut scratch = if leaf == 0 {
			ScratchReq::EMPTY
		} else {
			backend.potrf_leaf_scratch(&backend.potrf_leaf_plan(
				PotrfLeafCall::new(leaf, 1, col_stride),
				ParShape::Seq,
			))
		};
		if n > blocking.leaf {
			let block = level_block(n, blocking.block);
			scratch = scratch
				.or(backend.trsm_scratch(&backend.trsm_plan(
					TrsmCall::new(block, n, false, col_stride, 1),
					par,
				)))
				.or(backend.gemmt_scratch(
					&backend.gemmt_plan(GemmtCall::new(n, block, false), par),
				));
		}
		Self {
			n,
			col_stride,
			par,
			blocking,
			#[cfg(feature = "tuning")]
			tuning: colmat_primitives::tuning::current(),
			scratch,
		}
	}

	/// The scratch of the factorization, in three classes: [`llt_in_place`] takes it
	/// caller-backed on the degree of the plan's `par`.
	#[inline]
	pub fn scratch(&self) -> ScratchReq {
		self.scratch
	}

	/// The order the plan is for.
	#[inline]
	pub fn n(&self) -> usize {
		self.n
	}

	/// The column stride the plan is for.
	#[inline]
	pub fn col_stride(&self) -> isize {
		self.col_stride
	}

	/// The parallelism the plan is for.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// The blocking of the recursion.
	#[inline]
	pub fn blocking(&self) -> LltBlocking {
		self.blocking
	}
}

/// The scratch of [`llt_in_place`] for an `n x n` column-major `a` of column stride `col_stride`
/// on a `Par` of shape `par`, on `backend`, in three classes ([`ScratchReq`], #79):
/// [`LltPlan::scratch`]. The stack of [`llt_in_place`] holds it caller-backed on the degree of
/// `par` ([`ScratchReq::caller_backed`]).
pub fn llt_in_place_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	col_stride: isize,
	par: ParShape,
) -> ScratchReq {
	LltPlan::new::<T, B>(backend, n, col_stride, par).scratch()
}

/// The scratch of [`llt_in_place`] by a walk of the whole recursion, every step's plan built:
/// what [`llt_in_place_scratch`] was before #83, the reference its bound is tested against.
/// Not part of the interface.
#[doc(hidden)]
pub fn llt_in_place_scratch_walk<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	col_stride: isize,
	par: ParShape,
) -> ScratchReq {
	let blocking = LltBlocking::of::<T>();
	node_scratch(
		backend,
		n,
		blocking.block,
		blocking.leaf,
		(1, col_stride),
		par,
	)
}

fn node_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	block: usize,
	leaf: usize,
	(rs, cs): (isize, isize),
	par: ParShape,
) -> ScratchReq {
	if n == 0 {
		return ScratchReq::EMPTY;
	}
	if n <= leaf {
		let plan = backend
			.potrf_leaf_plan(PotrfLeafCall::new(n, rs, cs), ParShape::Seq);
		return backend.potrf_leaf_scratch(&plan);
	}
	let bs = level_block(n, block);
	let mut req = ScratchReq::EMPTY;
	let mut j = 0;
	while j < n {
		let b = Ord::min(bs, n - j);
		let rest = n - j - b;
		req = req.or(node_scratch(backend, b, b, leaf, (rs, cs), par));
		// the panel solve's right-hand side is `A10ᵀ`: `b x rest`, strides swapped
		req = req.or(trsm_scratch(
			backend,
			Triangular::Lower,
			b,
			rest,
			(cs, rs),
			par,
		));
		req = req.or(gemmt_scratch(backend, rest, b, false, par));
		j += b;
	}
	req
}

/// Factors the lower triangle of the `n x n` column-major `a` in place, `L·Lᴴ = A + E` (see the
/// [module documentation](self)), on `backend` and the team of `par`, with all working memory
/// taken from `stack`, which holds [`llt_in_place_scratch`] of `a`'s order and column stride
/// caller-backed on the degree of `par`
/// ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)).
///
/// # Panics
///
/// When `a` is not square, its row stride is not 1, `stack` cannot hold the scratch, or the
/// workspace of the team refuses its slots
/// ([`reserve_workspace`](colmat_base::workspace::reserve_workspace)); before `a` is written.
pub fn llt_in_place<T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	regularization: Regularization<T::Real>,
	par: Par<'_>,
	stack: &mut MemStack,
) -> Result<LltInfo, LltError> {
	let n = a.nrows();
	equator::assert!(all(a.ncols() == n, a.row_stride() == 1));
	let plan = LltPlan::new::<T, B>(backend, n, a.col_stride(), par.shape());
	run(backend, &plan, a, regularization, par, stack)
}

/// [`llt_in_place`] on a plan the caller has built with [`LltPlan::new`]: for a caller that
/// factors many matrices of one order, column stride and parallelism, the plan and its scratch
/// bound are made once instead of at every call (#83, step 3 (c), proposed in this trial). The
/// stack holds [`LltPlan::scratch`] caller-backed on the degree of `par`. The result is that of
/// [`llt_in_place`], bit for bit.
///
/// # Panics
///
/// When `a` is not `n x n` for the plan's `n`, its row stride is not 1, its column stride is not
/// the plan's, `par` is not of the plan's shape, `stack` cannot hold the scratch, or (with
/// `tuning`) the active tuning configuration differs from the one the plan was built with; before
/// `a` is written.
pub fn llt_in_place_with_plan<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &LltPlan,
	a: MatMut<'_, T, usize, usize>,
	regularization: Regularization<T::Real>,
	par: Par<'_>,
	stack: &mut MemStack,
) -> Result<LltInfo, LltError> {
	equator::assert!(all(
		a.nrows() == plan.n,
		a.ncols() == plan.n,
		a.row_stride() == 1,
		a.col_stride() == plan.col_stride,
		par.shape() == plan.par,
	));
	run(backend, plan, a, regularization, par, stack)
}

/// The factorization on a plan of `a`'s order and column stride and of `par`'s shape, checked
/// by the caller; the stack is checked here.
fn run<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &LltPlan,
	a: MatMut<'_, T, usize, usize>,
	regularization: Regularization<T::Real>,
	mut par: Par<'_>,
	stack: &mut MemStack,
) -> Result<LltInfo, LltError> {
	#[cfg(feature = "tuning")]
	assert!(
		colmat_primitives::tuning::current() == plan.tuning,
		"the active tuning configuration differs from the one the LLT plan was built with"
	);
	let blocking = plan.blocking;
	let req = plan.scratch;
	let width = par.degree().max(1);
	colmat_primitives::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(width)));
	#[cfg(feature = "trace-plans")]
	colmat_primitives::trace::note(
		colmat_primitives::trace::Primitive::Llt,
		plan,
	);
	colmat_base::workspace::reserve_workspace(&mut par, &req);
	let (region, _) = take_region(stack, req.caller_backed_bytes(width));
	let stack = MemStack::new(region);
	node(
		backend,
		a,
		blocking.block,
		plan,
		&regularization,
		par,
		stack,
	)
	.map(|dynamic_regularization_count| LltInfo {
		dynamic_regularization_count,
	})
	.map_err(|index| LltError::NonPositivePivot { index })
}

fn node<T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	block: usize,
	plan: &LltPlan,
	regularization: &Regularization<T::Real>,
	mut par: Par<'_>,
	stack: &mut MemStack,
) -> Result<usize, usize> {
	let (leaf, bound) = (plan.blocking.leaf, plan.scratch);
	let n = a.nrows();
	if n == 0 {
		return Ok(0);
	}
	if n <= leaf {
		let call = PotrfLeafCall::new(n, a.row_stride(), a.col_stride());
		let leaf_plan = backend.potrf_leaf_plan(call, ParShape::Seq);
		debug_assert!(bound.holds(&backend.potrf_leaf_scratch(&leaf_plan)));
		return backend
			.potrf_leaf_run(
				&leaf_plan,
				a,
				regularization.clone(),
				Par::Seq,
				stack,
			)
			.map(|info| info.regularized)
			.map_err(|NonPositivePivot { index, .. }| index);
	}
	let bs = level_block(n, block);
	let mut a = a;
	let mut count = 0;
	let mut j = 0;
	while j < n {
		let b = Ord::min(bs, n - j);
		let (mut a00, _, mut a10, mut a11) =
			a.rb_mut().get_mut(j.., j..).split_at_mut(b, b);
		match node(
			backend,
			a00.rb_mut(),
			b,
			plan,
			regularization,
			par.reborrow(),
			stack,
		) {
			Ok(c) => count += c,
			Err(index) => return Err(j + index),
		}
		let rest = n - j - b;
		if rest > 0 {
			// the panel: `A10ᵀ ← conj(A00)⁻¹·A10ᵀ`, the backend's solve with a lower triangle
			let rhs = a10.rb_mut().transpose_mut();
			let call = TrsmCall::new(
				b,
				rest,
				false,
				rhs.row_stride(),
				rhs.col_stride(),
			);
			let solve = backend.trsm_plan(call, par.shape());
			debug_assert!(bound.holds(&backend.trsm_scratch(&solve)));
			// the entry checked the stack against `bound` (#83)
			backend.trsm_run_prechecked(
				&solve,
				a00.rb(),
				Conj::Yes,
				rhs,
				par.reborrow(),
				stack,
			);
			// the trailing update: `A11 ← A11 - A10·A10ᴴ` on its lower triangle
			let update =
				backend.gemmt_plan(GemmtCall::new(rest, b, false), par.shape());
			debug_assert!(bound.holds(&backend.gemmt_scratch(&update)));
			backend.gemmt_run_prechecked(
				&update,
				a11.rb_mut(),
				Accum::Add,
				a10.rb(),
				Conj::No,
				a10.rb().transpose(),
				Conj::Yes,
				&-one::<T>(),
				par.reborrow(),
				stack,
			);
		}
		j += b;
	}
	Ok(count)
}

/// The scratch of [`llt_solve_in_place`] for an `n x n` factor and `n x k` right-hand sides of
/// strides `(row_stride, col_stride)` on a `Par` of shape `par`, on `backend`.
pub fn llt_solve_in_place_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	strides: (isize, isize),
	par: ParShape,
) -> ScratchReq {
	trsm_scratch(backend, Triangular::Lower, n, k, strides, par)
		.or(trsm_scratch(backend, Triangular::Upper, n, k, strides, par))
}

/// Solves `A·X = B` in place for `A = L·Lᴴ`, with `l` the factor of [`llt_in_place`] (its
/// lower triangle; the entries above the diagonal are not read): `rhs ← (L·Lᴴ)⁻¹·rhs`, on
/// `backend` and the team of `par`, with all working memory taken from `stack`, which holds
/// [`llt_solve_in_place_scratch`] caller-backed on the degree of `par`.
///
/// # Panics
///
/// When `l` is not square or `rhs` has another number of rows, or `stack` cannot hold the
/// scratch; before `rhs` is written.
pub fn llt_solve_in_place<T: ComplexField, B: Backend<T>>(
	backend: &B,
	l: MatRef<'_, T, usize, usize>,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par<'_>,
	stack: &mut MemStack,
) {
	let n = l.nrows();
	equator::assert!(all(l.ncols() == n, rhs.nrows() == n));
	colmat_primitives::probe_hooks::note_stack_check();
	let req = llt_solve_in_place_scratch(
		backend,
		n,
		rhs.ncols(),
		(rhs.row_stride(), rhs.col_stride()),
		par.shape(),
	);
	equator::assert!(stack.can_hold(req.caller_backed(par.degree().max(1))));
	let mut rhs = rhs;
	let mut par = par;
	// for both solves, before the first writes `rhs`
	colmat_base::workspace::reserve_workspace(&mut par, &req);
	trsm_with_scratch(
		backend,
		l,
		Triangular::Lower,
		Conj::No,
		rhs.rb_mut(),
		par.reborrow(),
		stack,
	);
	trsm_with_scratch(
		backend,
		l.transpose(),
		Triangular::Upper,
		Conj::Yes,
		rhs.rb_mut(),
		par,
		stack,
	);
}
