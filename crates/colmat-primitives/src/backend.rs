//! The backend of the primitives: [`Backend`] (#60, design in `kernel-selection.md` §11).
//!
//! A backend is a value that implements every primitive for a scalar `T`. The drivers take it
//! as a parameter (`&B` with `B: Backend<T>`), so a third party can give `f64` another kernel
//! without a scalar type of its own. [`GenericBackend`](crate::generic::GenericBackend)
//! implements it for every [`ComplexField`] on the scalar's arithmetic and its SIMD provider;
//! `colmat-kernels`'s `NativeBackend` implements it for `f32`, `f64`, `c32` and `c64` with the
//! kernels colmat-rs uses. Dispatch is static: a driver is monomorphised per backend.
//!
//! The trait holds the matrix product (P1; design record §5), its triangular-output variant
//! ([`Backend::gemmt_run`], the `herk`/`syrk` update; #66), the triangular solve
//! ([`Backend::trsm_run`], #66), the leaf of the Cholesky factorization
//! ([`Backend::potrf_leaf_run`], #60 step 5), and the row transpositions and the leaf of the LU
//! factorization ([`Backend::swap_rows_run`], [`Backend::lu_leaf_run`], #78). The contract of the product is what a driver may rely on
//! whichever backend runs it, and the triangular-output product keeps it on the lower triangle:
//!
//! - `dst` is `m x n`, `lhs` is `m x k`, `rhs` is `k x n`, with any strides; `dst` does not alias
//!   `lhs` or `rhs` (the borrows guarantee it);
//! - the result is `dst ← α·conj?(lhs)·conj?(rhs)` for [`Accum::Replace`] and
//!   `dst ← dst + α·conj?(lhs)·conj?(rhs)` for [`Accum::Add`]; with `Replace`, `dst` is not read;
//! - [`Backend::gemm_run`] runs exactly the [`Backend::gemm_plan`] it is given: the plan was made
//!   for the views' shape and for the [`ParShape`] of `par`, and `gemm_run` panics before it
//!   writes when either differs; [`Backend::gemm_run_alloc`] finds its memory itself and may
//!   allocate;
//! - the call runs on at most the plan's estimate width of the participants of `par`
//!   ([`Estimate::width`], at most the degree of `par`), and starts no thread of its own;
//! - `stack` holds the caller-backed scratch of the plan at that width (see "Scratch" below),
//!   and the call allocates nothing beyond it;
//! - the same plan, views and team width give the same bits on every call (#53).
//!
//! The conformance suite (`conformance`, feature `conformance`) checks this contract on a
//! backend, except running on the participants only and allocating nothing beyond the scratch.
//!
//! The driver ([`crate::matmul`]) handles the empty, vector and rank-one cases before it calls
//! the backend, so a backend that supplies only a packed product still gets the skinny and
//! strided paths (design document §7a, "Candidate boundary").
//!
//! New in this trial: the hook `Gemm<T>` of #23, which replaced the `IS_NATIVE_*` selection of
//! colmat-rs (`faer/src/linalg/matmul/mod.rs` at `71337cdc`, lines 1396-1595, debts K1 and K2),
//! split into a plan, scratch and run triple in #59, and taken off the scalar in #60.
//!
//! # Plans
//!
//! Each primitive is split into choosing and running (design in #52, `kernel-selection.md` §4
//! and §5.2, proposed in this trial). [`Backend::gemm_plan`] chooses once per call, from the
//! shape and the [`ParShape`] alone. [`Backend::gemm_scratch`], [`Backend::gemm_estimate`] and
//! [`Backend::gemm_run`] all take that plan, so the scratch query, the cost estimate and the run
//! cannot disagree. A plan is a pure function of its inputs on one host, which is what the
//! run-to-run reproducibility of a product rests on (#53). Its type is the backend's own.
//!
//! # Scratch
//!
//! Each family's scratch query returns a [`ScratchReq`]: what one invocation of the plan takes
//! once (`shared`), once per L3 domain (`per_domain`, empty until GEMM's team-driven entry) and
//! once per participant (`per_member`), as `tensor4all-meta`
//! `docs/design/numa-workspace-v1.md` §6.1 specifies and #79 agreed (stage 1, proposed in this
//! trial). The runs keep their `stack` and take every class from it, the caller-backed route of
//! §6.3: `stack` holds
//! [`scratch.caller_backed(width)`](colmat_base::workspace::ScratchReq::caller_backed) with
//! `width` the plan's [`Estimate::width`], and the run cuts it into `shared`, `per_domain` once,
//! then one `per_member` slot per participant ([`CallerBacked`]). A participant uses its own slot
//! only, and the tiles it runs one after the other reuse it. A larger width serves too.
//!
//! [`CallerBacked`]: colmat_base::workspace::CallerBacked
//!
//! The trait makes no stability promise until Cholesky, LU and QR run on it (#54, stage 4):
//! adding a primitive breaks the backends of third parties (§11.5).

use crate::potrf::{LeafInfo, NonPositivePivot, Regularization};
use colmat_base::mat::{MatMut, MatRef};
use colmat_base::workspace::ScratchReq;
use colmat_base::{Accum, Conj, Par, ParShape};
use colmat_traits::ComplexField;
use dyn_stack::{MemBuffer, MemStack};

/// The call a matrix-product plan is made for: an `m x n` product of depth `k`.
///
/// Nothing the backends of this repository choose today depends on the strides, the conjugation
/// or the accumulation, so the call holds the shape only. Fields may be added (the layout class,
/// say, `kernel-selection.md` §11.10), so it is built with [`GemmCall::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GemmCall {
	/// The rows of `dst` and `lhs`.
	pub m: usize,
	/// The columns of `dst` and `rhs`.
	pub n: usize,
	/// The columns of `lhs` and the rows of `rhs`.
	pub k: usize,
}

impl GemmCall {
	/// The call of an `m x n` product of depth `k`.
	#[inline]
	pub const fn new(m: usize, n: usize, k: usize) -> Self {
		Self { m, n, k }
	}
}

/// The call a triangular-output plan is made for: the lower triangle of an `n x n` product of
/// depth `k`, with the diagonal or without it (`strict`).
///
/// A backend computes the lower triangle only; the driver ([`crate::gemmt`]) reaches the upper
/// one by transposing. Built with [`GemmtCall::new`], since fields may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GemmtCall {
	/// The rows and columns of `dst`, the rows of `lhs` and the columns of `rhs`.
	pub n: usize,
	/// The columns of `lhs` and the rows of `rhs`.
	pub k: usize,
	/// Whether the diagonal is left out (a strictly lower triangle).
	pub strict: bool,
}

impl GemmtCall {
	/// The call of the lower triangle of an `n x n` product of depth `k`, without the diagonal
	/// when `strict`.
	#[inline]
	pub const fn new(n: usize, k: usize, strict: bool) -> Self {
		Self { n, k, strict }
	}
}

/// The call a triangular-solve plan is made for: `op(A)·X = B` solved in place for `n x k`
/// `B`, with `A` lower triangular of order `n`, its diagonal taken as ones when `unit`, and the
/// strides of `B` (the right-hand side).
///
/// A backend solves with a lower triangle only; the driver ([`crate::trsm`]) reaches an upper
/// one by reversing the rows and columns of `A` and the rows of `B`. The strides are in the call
/// because a plan may choose by them: `NativeBackend` stages a right-hand side whose column
/// stride crowds one L1 set into a buffer of another stride (`kernel-selection.md` §12 row 16,
/// "the trsm plan chooses how the right-hand side is staged", §7). Built with
/// [`TrsmCall::new`], since fields may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrsmCall {
	/// The order of `A` and the rows of `B`.
	pub n: usize,
	/// The columns of `B`: the number of right-hand sides.
	pub k: usize,
	/// Whether the diagonal of `A` is taken as ones (and not read).
	pub unit: bool,
	/// The row stride of `B`.
	pub rhs_row_stride: isize,
	/// The column stride of `B`.
	pub rhs_col_stride: isize,
}

impl TrsmCall {
	/// The call of a solve with a lower triangle of order `n` (unit diagonal when `unit`) for
	/// `k` right-hand sides with strides `(rhs_row_stride, rhs_col_stride)`.
	#[inline]
	pub const fn new(
		n: usize,
		k: usize,
		unit: bool,
		rhs_row_stride: isize,
		rhs_col_stride: isize,
	) -> Self {
		Self {
			n,
			k,
			unit,
			rhs_row_stride,
			rhs_col_stride,
		}
	}
}

/// The call a Cholesky-leaf plan is made for: the lower triangle of an `n x n` `a` factored in
/// place, and the strides of `a`.
///
/// The strides are in the call because a plan may choose by them: `NativeBackend` copies a leaf
/// that is not column-major into a buffer of its scratch (colmat-rs `leaf_stage`; the maintainer
/// on #60: "the non-column-major staging buffer becomes plan scratch"). Built with
/// [`PotrfLeafCall::new`], since fields may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PotrfLeafCall {
	/// The order of `a`.
	pub n: usize,
	/// The row stride of `a`.
	pub row_stride: isize,
	/// The column stride of `a`.
	pub col_stride: isize,
}

impl PotrfLeafCall {
	/// The call of a leaf of order `n` with strides `(row_stride, col_stride)`.
	#[inline]
	pub const fn new(n: usize, row_stride: isize, col_stride: isize) -> Self {
		Self {
			n,
			row_stride,
			col_stride,
		}
	}
}

/// The call a row-transposition plan is made for: `len` transpositions applied to an `m x n`
/// `mat` with strides `(row_stride, col_stride)`.
///
/// The strides are in the call because the plan chooses its walk by them: whole rows for a
/// row-major `mat`, a column at a time otherwise (colmat-rs `apply_transpositions`). Built with
/// [`SwapRowsCall::new`], since fields may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SwapRowsCall {
	/// The rows of `mat`.
	pub m: usize,
	/// The columns of `mat`.
	pub n: usize,
	/// The number of transpositions: the length of `trans`.
	pub len: usize,
	/// The row stride of `mat`.
	pub row_stride: isize,
	/// The column stride of `mat`.
	pub col_stride: isize,
}

impl SwapRowsCall {
	/// The call of `len` transpositions on an `m x n` `mat` with strides
	/// `(row_stride, col_stride)`.
	#[inline]
	pub const fn new(
		m: usize,
		n: usize,
		len: usize,
		row_stride: isize,
		col_stride: isize,
	) -> Self {
		Self {
			m,
			n,
			len,
			row_stride,
			col_stride,
		}
	}
}

/// The call an LU-leaf plan is made for: the columns `start..end` of an `m x n` `a` factored
/// with partial pivoting, and the strides of `a`.
///
/// The strides are in the call because a plan may choose by them: `NativeBackend` copies a
/// row-major panel into a column-major buffer of its scratch (colmat-rs
/// `lu_in_place_unblocked_row_major`; #78). Built with [`LuLeafCall::new`], since fields may be
/// added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LuLeafCall {
	/// The rows of `a`.
	pub m: usize,
	/// The columns of `a`.
	pub n: usize,
	/// The first column of the panel.
	pub start: usize,
	/// One past the last column of the panel.
	pub end: usize,
	/// The row stride of `a`.
	pub row_stride: isize,
	/// The column stride of `a`.
	pub col_stride: isize,
}

impl LuLeafCall {
	/// The call of the panel `start..end` of an `m x n` `a` with strides
	/// `(row_stride, col_stride)`.
	#[inline]
	pub const fn new(
		m: usize,
		n: usize,
		start: usize,
		end: usize,
		row_stride: isize,
		col_stride: isize,
	) -> Self {
		Self {
			m,
			n,
			start,
			end,
			row_stride,
			col_stride,
		}
	}
}

/// What an estimate tells a driver: the serial time of a plan, and the width it runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Estimate {
	/// The plan's time on one thread, from the cost model's rate.
	pub serial: core::time::Duration,
	/// The team width the plan runs at: 1 on one thread.
	pub width: usize,
}

impl Estimate {
	/// The estimate of a plan of serial time `serial` that runs at `width`.
	#[inline]
	pub const fn new(serial: core::time::Duration, width: usize) -> Self {
		Self { serial, width }
	}
}

/// The primitives of a backend for `T`, each as a plan, scratch, estimate and run family (see
/// the [module documentation](self) for the contract).
///
/// So far the matrix product (P1), `dst ← α·op(lhs)·op(rhs)` or `dst ← dst + α·op(lhs)·op(rhs)`,
/// the same product on the lower triangle of `dst` (`gemmt`), the solve with a lower triangle
/// (`trsm`), the leaf of the Cholesky factorization (`potrf_leaf`), and the row transpositions
/// and the leaf of the LU factorization (`swap_rows`, `lu_leaf`).
pub trait Backend<T: ComplexField>: Send + Sync {
	/// The backend's choice for one matrix product. `Eq`, so that the conformance suite can
	/// check that a plan is a function of its inputs (#60 step 3).
	type GemmPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn gemm_plan(&self, call: GemmCall, par: ParShape) -> Self::GemmPlan;

	/// The scratch [`Backend::gemm_run`] needs for `plan`, in three classes ([`ScratchReq`],
	/// spec §6.1).
	///
	/// `max_domain_width` is the largest number of the region's participants that share one L3
	/// domain. It sizes `per_domain` once GEMM's team-driven entry lands
	/// (`docs/design/numa-workspace-v1.md` §5); until then `per_domain` is empty and the
	/// argument has no effect. On the caller-backed route the participants are one domain, so a
	/// driver passes the plan's width (#79).
	///
	/// **Monotone** (#83): each class is non-decreasing in `m`, `n` and `k`, and does not grow
	/// when `par` narrows (a team of fewer participants with the same dispatch costs, or
	/// `ParShape::Seq`). A driver sizes the stack of many products by one query at their
	/// largest shape ([`matmul_scratch_bound`](crate::matmul::matmul_scratch_bound)); the
	/// conformance suite checks it. An upper bound on what the run takes is enough.
	fn gemm_scratch(
		&self,
		plan: &Self::GemmPlan,
		max_domain_width: usize,
	) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn gemm_estimate(&self, plan: &Self::GemmPlan) -> Estimate;

	/// The product, as `plan` says. See the [module documentation](self).
	///
	/// # Panics
	///
	/// When the views are not of `plan`'s call, or `par` is not of its parallelism; when
	/// `stack` cannot hold the caller-backed
	/// [`Backend::gemm_scratch`] of `plan` at its width. Each before `dst` is written.
	#[allow(clippy::too_many_arguments)]
	fn gemm_run(
		&self,
		plan: &Self::GemmPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
		stack: &mut MemStack,
	);

	/// The product with working memory the backend finds itself: what the allocating entries
	/// ([`matmul`](crate::matmul::matmul) and
	/// [`matmul_with_conj`](crate::matmul::matmul_with_conj)) call, so that a backend may keep
	/// its memory between calls (in thread-locals, say) instead of having it allocated for every
	/// call. It may allocate; otherwise the contract is that of [`Backend::gemm_run`].
	///
	/// The default allocates the caller-backed [`Backend::gemm_scratch`] at the plan's width
	/// (nothing when it is empty) and calls [`Backend::gemm_run`].
	///
	/// New in this trial (#34).
	#[allow(clippy::too_many_arguments)]
	fn gemm_run_alloc(
		&self,
		plan: &Self::GemmPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
	) {
		let width = self.gemm_estimate(plan).width;
		let req = self.gemm_scratch(plan, width).caller_backed(width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.gemm_run(
			plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		)
	}

	/// [`Backend::gemm_run`] for a caller that has already checked that `stack` holds the
	/// caller-backed [`Backend::gemm_scratch`] of `plan` at its width, or a bound on it: a
	/// driver whose public entry checked its plan's bound, or a recursion whose entry checked
	/// its own (#83, proposed in this trial). It is public API for driver authors.
	///
	/// A backend may then skip its own stack check. A short stack must still panic, but it may
	/// do so after parts of `dst` are written. The result is that of [`Backend::gemm_run`] bit
	/// for bit. The default calls [`Backend::gemm_run`], check included.
	///
	/// # Panics
	///
	/// As [`Backend::gemm_run`], except that a short stack may panic after `dst` is written.
	#[allow(clippy::too_many_arguments)]
	fn gemm_run_prechecked(
		&self,
		plan: &Self::GemmPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
		stack: &mut MemStack,
	) {
		crate::probe_hooks::note_prechecked(crate::probe_hooks::Op::Gemm);
		self.gemm_run(
			plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		)
	}

	/// The backend's choice for one triangular-output product. `Eq` as [`Backend::GemmPlan`].
	type GemmtPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn gemmt_plan(&self, call: GemmtCall, par: ParShape) -> Self::GemmtPlan;

	/// The scratch [`Backend::gemmt_run`] needs for `plan`, in three classes ([`ScratchReq`]).
	///
	/// Monotone in `n` and `k` for a given `strict`, and not growing as `par` narrows, as
	/// [`Backend::gemm_scratch`] (#83).
	fn gemmt_scratch(&self, plan: &Self::GemmtPlan) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn gemmt_estimate(&self, plan: &Self::GemmtPlan) -> Estimate;

	/// The lower triangle of the product, as `plan` says: `dst ← α·op(lhs)·op(rhs)` for
	/// [`Accum::Replace`] and `dst ← dst + α·op(lhs)·op(rhs)` for [`Accum::Add`], on the entries
	/// `i >= j` of `dst` (`i > j` for a strict call). The other entries of `dst` are neither read
	/// nor written, and with `Replace` none is read. `dst` is `n x n`, `lhs` is `n x k` and `rhs`
	/// is `k x n`; the rest of the contract is that of [`Backend::gemm_run`].
	///
	/// With `rhs = lhsᴴ` (or `lhsᵀ`) this is the update of a Hermitian (or symmetric) rank-`k`
	/// product, `herk`/`syrk`.
	///
	/// # Panics
	///
	/// As [`Backend::gemm_run`]: when the views are not of `plan`'s call, or `par` is not of its
	/// parallelism; when `stack` cannot hold the caller-backed
	/// [`Backend::gemmt_scratch`] of `plan` at its width. Each before
	/// `dst` is written.
	#[allow(clippy::too_many_arguments)]
	fn gemmt_run(
		&self,
		plan: &Self::GemmtPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
		stack: &mut MemStack,
	);

	/// [`Backend::gemmt_run`] with working memory the backend finds itself, as
	/// [`Backend::gemm_run_alloc`] is to [`Backend::gemm_run`]. The default allocates
	/// the caller-backed [`Backend::gemmt_scratch`] at the plan's width (nothing when it is empty) and calls [`Backend::gemmt_run`].
	#[allow(clippy::too_many_arguments)]
	fn gemmt_run_alloc(
		&self,
		plan: &Self::GemmtPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
	) {
		let req = self
			.gemmt_scratch(plan)
			.caller_backed(self.gemmt_estimate(plan).width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.gemmt_run(
			plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		)
	}

	/// [`Backend::gemmt_run`] for a caller that has already checked that `stack` holds the
	/// caller-backed [`Backend::gemmt_scratch`] of `plan` at its width, or a bound on it: a
	/// driver whose public entry checked its plan's bound (#83, proposed in this trial). It is
	/// public API for driver authors.
	///
	/// A backend may then skip its own stack check. A short stack must still panic, but it may
	/// do so after parts of `dst` are written. The result is that of [`Backend::gemmt_run`] bit
	/// for bit. The default calls [`Backend::gemmt_run`], check included.
	///
	/// # Panics
	///
	/// As [`Backend::gemmt_run`], except that a short stack may panic after `dst` is written.
	#[allow(clippy::too_many_arguments)]
	fn gemmt_run_prechecked(
		&self,
		plan: &Self::GemmtPlan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
		stack: &mut MemStack,
	) {
		crate::probe_hooks::note_prechecked(crate::probe_hooks::Op::Gemmt);
		self.gemmt_run(
			plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		)
	}

	/// The backend's choice for one triangular solve. `Eq` as [`Backend::GemmPlan`].
	type TrsmPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn trsm_plan(&self, call: TrsmCall, par: ParShape) -> Self::TrsmPlan;

	/// The scratch [`Backend::trsm_run`] needs for `plan`, in three classes ([`ScratchReq`]).
	///
	/// Monotone in `n` and `k` for given strides, and not growing as `par` narrows, as
	/// [`Backend::gemm_scratch`] (#83).
	fn trsm_scratch(&self, plan: &Self::TrsmPlan) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn trsm_estimate(&self, plan: &Self::TrsmPlan) -> Estimate;

	/// The solve, as `plan` says: `rhs ← op(tri)⁻¹·rhs`, with `tri` lower triangular of order
	/// `n` and `op` the conjugation `conj_tri`; `rhs` is `n x k`. The entries of `tri` above the
	/// diagonal are not read, nor is its diagonal for a `unit` call, which takes it as ones.
	/// `rhs` does not alias `tri` (the borrows guarantee it). The rest of the contract is that
	/// of [`Backend::gemm_run`]: no allocation beyond `stack`, the participants of `par` only,
	/// and the same bits for the same plan, views and team width.
	///
	/// # Panics
	///
	/// When the views are not of `plan`'s call (its order, its right-hand sides and the strides
	/// of `rhs`), or `par` is not of its parallelism; when `stack` cannot hold
	/// the caller-backed [`Backend::trsm_scratch`] of `plan` at its width. Each before `rhs` is written.
	fn trsm_run(
		&self,
		plan: &Self::TrsmPlan,
		tri: MatRef<'_, T, usize, usize>,
		conj_tri: Conj,
		rhs: MatMut<'_, T, usize, usize>,
		par: Par<'_>,
		stack: &mut MemStack,
	);

	/// [`Backend::trsm_run`] with working memory the backend finds itself, as
	/// [`Backend::gemm_run_alloc`] is to [`Backend::gemm_run`]. The default allocates
	/// the caller-backed [`Backend::trsm_scratch`] at the plan's width (nothing when it is empty) and calls [`Backend::trsm_run`].
	fn trsm_run_alloc(
		&self,
		plan: &Self::TrsmPlan,
		tri: MatRef<'_, T, usize, usize>,
		conj_tri: Conj,
		rhs: MatMut<'_, T, usize, usize>,
		par: Par<'_>,
	) {
		let req = self
			.trsm_scratch(plan)
			.caller_backed(self.trsm_estimate(plan).width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.trsm_run(plan, tri, conj_tri, rhs, par, stack)
	}

	/// [`Backend::trsm_run`] for a caller that has already checked that `stack` holds the
	/// caller-backed [`Backend::trsm_scratch`] of `plan` at its width, or a bound on it, as
	/// [`Backend::gemmt_run_prechecked`] is to [`Backend::gemmt_run`]. The default calls
	/// [`Backend::trsm_run`], check included.
	///
	/// # Panics
	///
	/// As [`Backend::trsm_run`], except that a short stack may panic after `rhs` is written.
	fn trsm_run_prechecked(
		&self,
		plan: &Self::TrsmPlan,
		tri: MatRef<'_, T, usize, usize>,
		conj_tri: Conj,
		rhs: MatMut<'_, T, usize, usize>,
		par: Par<'_>,
		stack: &mut MemStack,
	) {
		crate::probe_hooks::note_prechecked(crate::probe_hooks::Op::Trsm);
		self.trsm_run(plan, tri, conj_tri, rhs, par, stack)
	}

	/// The backend's choice for one Cholesky leaf. `Eq` as [`Backend::GemmPlan`].
	type PotrfLeafPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn potrf_leaf_plan(
		&self,
		call: PotrfLeafCall,
		par: ParShape,
	) -> Self::PotrfLeafPlan;

	/// The scratch [`Backend::potrf_leaf_run`] needs for `plan`, in three classes ([`ScratchReq`]).
	///
	/// Monotone in `n` for a column-major leaf (row stride 1), the one the Cholesky driver
	/// runs, which sizes its leaves by the widest (#83).
	fn potrf_leaf_scratch(&self, plan: &Self::PotrfLeafPlan) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn potrf_leaf_estimate(&self, plan: &Self::PotrfLeafPlan) -> Estimate;

	/// The leaf, as `plan` says: the lower triangle of `a` factored in place, `A + E = L·Lᴴ`,
	/// with the dynamic `regularization`. The contract (what is read and written, `E`, the
	/// failure) is in [`crate::potrf`]; the rest is that of [`Backend::gemm_run`]: no allocation
	/// beyond `stack`, the participants of `par` only, and the same bits for the same plan and
	/// view.
	///
	/// # Panics
	///
	/// When `a` is not of `plan`'s call (its order and its strides), or `par` is not of its
	/// parallelism; when `stack` cannot hold the caller-backed
	/// [`Backend::potrf_leaf_scratch`] of `plan` at its width. Each
	/// before `a` is written.
	fn potrf_leaf_run(
		&self,
		plan: &Self::PotrfLeafPlan,
		a: MatMut<'_, T, usize, usize>,
		regularization: Regularization<T::Real>,
		par: Par<'_>,
		stack: &mut MemStack,
	) -> Result<LeafInfo, NonPositivePivot>;

	/// [`Backend::potrf_leaf_run`] with working memory the backend finds itself, as
	/// [`Backend::gemm_run_alloc`] is to [`Backend::gemm_run`]. The default allocates
	/// the caller-backed [`Backend::potrf_leaf_scratch`] at the plan's width (nothing when it is empty) and calls
	/// [`Backend::potrf_leaf_run`].
	fn potrf_leaf_run_alloc(
		&self,
		plan: &Self::PotrfLeafPlan,
		a: MatMut<'_, T, usize, usize>,
		regularization: Regularization<T::Real>,
		par: Par<'_>,
	) -> Result<LeafInfo, NonPositivePivot> {
		let req = self
			.potrf_leaf_scratch(plan)
			.caller_backed(self.potrf_leaf_estimate(plan).width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.potrf_leaf_run(plan, a, regularization, par, stack)
	}

	/// The backend's choice for one sequence of row transpositions. `Eq` as
	/// [`Backend::GemmPlan`].
	type SwapRowsPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn swap_rows_plan(
		&self,
		call: SwapRowsCall,
		par: ParShape,
	) -> Self::SwapRowsPlan;

	/// The scratch [`Backend::swap_rows_run`] needs for `plan`: empty for the backends of this
	/// repository.
	///
	/// Monotone in the rows, columns and swaps for given strides, and not growing as `par`
	/// narrows, as [`Backend::gemm_scratch`]: the LU driver sizes its swaps by the largest
	/// (#83).
	fn swap_rows_scratch(&self, plan: &Self::SwapRowsPlan) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn swap_rows_estimate(&self, plan: &Self::SwapRowsPlan) -> Estimate;

	/// The transpositions, as `plan` says: for `j` in `0..trans.len()`, in order, row `j` of
	/// `mat` swapped with row `j + trans[j]`, on every column, the columns split over the
	/// participants of `par`. The contract (the offsets, the bits) is in [`crate::swap`]; the
	/// rest is that of [`Backend::gemm_run`]: no allocation beyond `stack`, the participants of
	/// `par` only.
	///
	/// # Panics
	///
	/// When `mat` is not of `plan`'s call (its shape and its strides), `trans` is not of its
	/// length or holds an offset `trans[j]` with `j + trans[j]` past the last row, or `par` is
	/// not of its parallelism; when `stack` cannot hold the caller-backed
	/// [`Backend::swap_rows_scratch`] of `plan` at its width. Each before `mat` is written.
	fn swap_rows_run(
		&self,
		plan: &Self::SwapRowsPlan,
		mat: MatMut<'_, T, usize, usize>,
		trans: &[usize],
		par: Par<'_>,
		stack: &mut MemStack,
	);

	/// [`Backend::swap_rows_run`] with working memory the backend finds itself, as
	/// [`Backend::gemm_run_alloc`] is to [`Backend::gemm_run`]. The default allocates
	/// the caller-backed [`Backend::swap_rows_scratch`] at the plan's width (nothing when it is empty) and calls
	/// [`Backend::swap_rows_run`].
	fn swap_rows_run_alloc(
		&self,
		plan: &Self::SwapRowsPlan,
		mat: MatMut<'_, T, usize, usize>,
		trans: &[usize],
		par: Par<'_>,
	) {
		let req = self
			.swap_rows_scratch(plan)
			.caller_backed(self.swap_rows_estimate(plan).width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.swap_rows_run(plan, mat, trans, par, stack)
	}

	/// The backend's choice for one LU leaf. `Eq` as [`Backend::GemmPlan`].
	type LuLeafPlan: Copy
		+ PartialEq
		+ Eq
		+ core::fmt::Debug
		+ Send
		+ Sync
		+ 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn lu_leaf_plan(&self, call: LuLeafCall, par: ParShape)
	-> Self::LuLeafPlan;

	/// The scratch [`Backend::lu_leaf_run`] needs for `plan`, in three classes ([`ScratchReq`]).
	///
	/// Monotone in `m` and the number of columns for a column-major panel, the one the LU
	/// driver runs, which sizes its leaves by the largest (#83).
	fn lu_leaf_scratch(&self, plan: &Self::LuLeafPlan) -> ScratchReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn lu_leaf_estimate(&self, plan: &Self::LuLeafPlan) -> Estimate;

	/// The leaf, as `plan` says: the columns `start..end` of `a` factored in place with partial
	/// pivoting, the pivots' rows swapped across every column of `a`, `trans[..end - start]`
	/// written; returns the number of transpositions that are not the identity. The contract
	/// (the pivot choice, the scaling, the update) is in [`crate::lu`]; the rest is that of
	/// [`Backend::gemm_run`]: no allocation beyond `stack`, the participants of `par` only, and
	/// the same bits for the same plan and view.
	///
	/// # Panics
	///
	/// When `a` is not of `plan`'s call (its shape and its strides), `start..end` is not its
	/// panel, `trans` does not hold `end - start` offsets, or `par` is not of its parallelism;
	/// when `stack` cannot hold the caller-backed
	/// [`Backend::lu_leaf_scratch`] of `plan` at its width. Each before `a` is
	/// written.
	#[allow(clippy::too_many_arguments)]
	fn lu_leaf_run(
		&self,
		plan: &Self::LuLeafPlan,
		a: MatMut<'_, T, usize, usize>,
		start: usize,
		end: usize,
		trans: &mut [usize],
		par: Par<'_>,
		stack: &mut MemStack,
	) -> usize;

	/// [`Backend::lu_leaf_run`] with working memory the backend finds itself, as
	/// [`Backend::gemm_run_alloc`] is to [`Backend::gemm_run`]. The default allocates
	/// the caller-backed [`Backend::lu_leaf_scratch`] at the plan's width (nothing when it is empty) and calls
	/// [`Backend::lu_leaf_run`].
	fn lu_leaf_run_alloc(
		&self,
		plan: &Self::LuLeafPlan,
		a: MatMut<'_, T, usize, usize>,
		start: usize,
		end: usize,
		trans: &mut [usize],
		par: Par<'_>,
	) -> usize {
		let req = self
			.lu_leaf_scratch(plan)
			.caller_backed(self.lu_leaf_estimate(plan).width);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		self.lu_leaf_run(plan, a, start, end, trans, par, stack)
	}
}
