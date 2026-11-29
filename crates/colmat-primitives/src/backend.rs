//! The backend of the primitives: [`Backend`] (#60, design in `kernel-selection.md` §11).
//!
//! A backend is a value that implements every primitive for a scalar `T`. The drivers take it
//! as a parameter (`&B` with `B: Backend<T>`), so a third party can give `f64` another kernel
//! without a scalar type of its own. [`GenericBackend`](crate::generic::GenericBackend)
//! implements it for every [`ComplexField`] on the scalar's arithmetic and its SIMD provider;
//! `colmat-kernels`'s `NativeBackend` implements it for `f32`, `f64`, `c32` and `c64` with the
//! kernels colmat-rs uses. Dispatch is static: a driver is monomorphised per backend.
//!
//! The trait holds the matrix product (P1; design record §5) and its triangular-output variant
//! ([`Backend::gemmt_run`], the `herk`/`syrk` update; #66). The contract of the product is what
//! a driver may rely on whichever backend runs it, and the triangular-output product keeps it
//! on the lower triangle:
//!
//! - `dst` is `m x n`, `lhs` is `m x k`, `rhs` is `k x n`, with any strides; `dst` does not alias
//!   `lhs` or `rhs` (the borrows guarantee it);
//! - the result is `dst ← α·conj?(lhs)·conj?(rhs)` for [`Accum::Replace`] and
//!   `dst ← dst + α·conj?(lhs)·conj?(rhs)` for [`Accum::Add`]; with `Replace`, `dst` is not read;
//! - [`Backend::gemm_run`] runs exactly the [`Backend::gemm_plan`] it is given: the plan was made
//!   for the views' shape and for the [`ParShape`] of `par`, and `gemm_run` panics before it
//!   writes when either differs; `stack` holds at least [`Backend::gemm_scratch`] of that plan,
//!   and the call allocates nothing beyond it; [`Backend::gemm_run_alloc`] finds its memory
//!   itself and may allocate;
//! - the call runs on the participants of `par` only, and starts no thread of its own;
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
//! The trait makes no stability promise until Cholesky, LU and QR run on it (#54, stage 4):
//! adding a primitive breaks the backends of third parties (§11.5).

use colmat_base::mat::{MatMut, MatRef};
use colmat_base::{Accum, Conj, Par, ParShape};
use colmat_traits::ComplexField;
use dyn_stack::{MemBuffer, MemStack, StackReq};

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
/// and the same product on the lower triangle of `dst` (`gemmt`).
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

	/// The scratch [`Backend::gemm_run`] needs for `plan`.
	fn gemm_scratch(&self, plan: &Self::GemmPlan) -> StackReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn gemm_estimate(&self, plan: &Self::GemmPlan) -> Estimate;

	/// The product, as `plan` says. See the [module documentation](self).
	///
	/// # Panics
	///
	/// When the views are not of `plan`'s call, or `par` is not of its parallelism; when
	/// `stack` cannot hold [`Backend::gemm_scratch`] of `plan`. Each before `dst` is written.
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
	/// The default allocates [`Backend::gemm_scratch`] (nothing when it is empty) and calls
	/// [`Backend::gemm_run`].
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
		let req = self.gemm_scratch(plan);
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

	/// The scratch [`Backend::gemmt_run`] needs for `plan`.
	fn gemmt_scratch(&self, plan: &Self::GemmtPlan) -> StackReq;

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
	/// parallelism; when `stack` cannot hold [`Backend::gemmt_scratch`] of `plan`. Each before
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
	/// [`Backend::gemmt_scratch`] (nothing when it is empty) and calls [`Backend::gemmt_run`].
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
		let req = self.gemmt_scratch(plan);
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
}
