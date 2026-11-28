//! Kernel hooks (S2): the operations a scalar's kernel provider may specialise.
//!
//! A scalar names its provider in [`ComplexField::Kernels`]; each hook here is a trait that the
//! provider implements for that scalar. [`GenericKernels`] implements every hook for every
//! scalar, so a type that names it reaches every path through its arithmetic and its SIMD
//! provider alone. [`NativeKernels`] implements them for `f32`, `f64`, `c32` and `c64` with the
//! kernels colmat-rs uses. A driver asks for [`KernelField`], which bundles the bounds, and never
//! asks which type it has.
//!
//! The first hook is [`Gemm`] (P1, the matrix product; design record §5). Its contract is what a
//! driver may rely on whichever provider runs it:
//!
//! - `dst` is `m x n`, `lhs` is `m x k`, `rhs` is `k x n`, with any strides; `dst` does not alias
//!   `lhs` or `rhs` (the borrows guarantee it);
//! - the result is `dst ← α·conj?(lhs)·conj?(rhs)` for [`Accum::Replace`] and
//!   `dst ← dst + α·conj?(lhs)·conj?(rhs)` for [`Accum::Add`]; with `Replace`, `dst` is not read;
//! - [`Gemm::run`] runs exactly the [`Gemm::plan`] it is given: the plan was made for the views'
//!   shape and for the [`ParShape`] of `par`, and `run` panics before it writes when either
//!   differs; `stack` holds at least [`Gemm::scratch`] of that plan, and the call allocates
//!   nothing beyond it; [`Gemm::run_alloc`] finds its memory itself and may allocate;
//! - the call runs on the participants of `par` only.
//!
//! The driver ([`crate::linalg::matmul`]) handles the empty, vector and rank-one cases before it
//! calls the hook, so a provider that supplies only a packed product still gets the skinny and
//! strided paths (design document §7a, "Candidate boundary").
//!
//! New in this trial (#23); replaces the `IS_NATIVE_*` selection of colmat-rs
//! (`faer/src/linalg/matmul/mod.rs` at `71337cdc`, lines 1396-1595, debts K1 and K2).
//!
//! # Plans
//!
//! The hook is split into choosing and running (#59; design in #52, `kernel-selection.md` §4
//! and §5.2, proposed in this trial). [`Gemm::plan`] chooses once per call, from the shape and
//! the [`ParShape`] alone: the path, the team width and the tile grid. [`Gemm::scratch`],
//! [`Gemm::estimate`] and [`Gemm::run`] all take that plan, so the scratch query, the cost
//! estimate and the run cannot disagree. A plan is a pure function of its inputs on one host,
//! which is what the run-to-run reproducibility of a product rests on (#53).
//!
//! The plan does not record the kernel of each tile. `t4a-gemm` chooses between NEON and SME on
//! Apple M4 and later, and `t4a-private-gemm-x86` among its tile shapes, by their own gates on
//! each call; the plan names the backend only ([`GemmPath`]), and does not copy those gates.
//! Whether those crates should take a chosen kernel instead is an open question of #52 (§10).
//!
//! The per-hook triple is the shape of this step only. Whether every hook shares one
//! `Primitive` trait with associated `Call` and `Plan` types is a question for #2.

use crate::mat::{MatMut, MatRef};
use crate::{Accum, Conj, Par, ParShape};
use colmat_traits::ComplexField;
pub use colmat_traits::{GenericKernels, NativeKernels};
use dyn_stack::{MemBuffer, MemStack, StackReq};

/// The call a [`Gemm`] plan is made for: an `m x n` product of depth `k`.
///
/// Nothing the providers choose today depends on the strides, the conjugation or the
/// accumulation, so the call holds the shape only. Fields may be added (the layout class, say),
/// so it is built with [`GemmCall::new`].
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

/// The kernel family a [`GemmPlan`] runs: the backend, not the kernel of each tile (see the
/// [module documentation](self), "Plans").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GemmPath {
	/// The generic packed kernels of this crate ([`GenericKernels`], and the native types under
	/// Miri).
	Generic,
	/// `nano-gemm`'s unrolled kernels, for a native product of at most `16^3` multiply-adds.
	NanoGemm,
	/// `t4a-gemm`, which chooses NEON or SME (Apple M4 and later) itself.
	T4aGemm,
	/// `t4a-private-gemm-x86` with AVX2 and FMA.
	X86Avx2,
	/// `t4a-private-gemm-x86` with AVX-512F.
	X86Avx512,
}

/// What a [`Gemm::estimate`] tells a driver: the serial time of the product, and the width it
/// runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Estimate {
	/// The product's time on one thread, from the cost model's rate.
	pub serial: core::time::Duration,
	/// The team width the product runs at: 1 on one thread.
	pub width: usize,
}

/// The plan of [`GenericKernels`] and [`NativeKernels`]: the call and the parallelism it was
/// made for, the path, the team width, and the tile grid of the team split.
///
/// A plan is chosen once per call by [`Gemm::plan`] and read by [`Gemm::scratch`],
/// [`Gemm::estimate`] and [`Gemm::run`]. Only this crate makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmPlan {
	pub(crate) call: GemmCall,
	pub(crate) par: ParShape,
	pub(crate) path: GemmPath,
	pub(crate) serial: core::time::Duration,
	pub(crate) width: usize,
	pub(crate) tile: (usize, usize),
	pub(crate) grid: (usize, usize),
}

impl GemmPlan {
	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> GemmCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// The kernel family.
	#[inline]
	pub fn path(&self) -> GemmPath {
		self.path
	}

	/// The team width the product runs at: 1 on one thread.
	#[inline]
	pub fn width(&self) -> usize {
		self.width
	}

	/// The rows and columns of a full tile of the team split; `(m, n)` for one tile.
	#[inline]
	pub fn tile(&self) -> (usize, usize) {
		self.tile
	}

	/// The tile rows and tile columns of the team split; `(1, 1)` for one tile.
	#[inline]
	pub fn grid(&self) -> (usize, usize) {
		self.grid
	}

	/// Panics, before anything is written, when the views are not of the plan's call or `par`
	/// is not of the plan's parallelism (#59): a stack sized for this plan may be too small
	/// for any other.
	#[track_caller]
	pub(crate) fn check<T>(
		&self,
		dst: &MatMut<'_, T, usize, usize>,
		lhs: &MatRef<'_, T, usize, usize>,
		rhs: &MatRef<'_, T, usize, usize>,
		par: &Par<'_>,
	) {
		let GemmCall { m, n, k } = self.call;
		equator::assert!(all(
			dst.nrows() == m,
			dst.ncols() == n,
			lhs.nrows() == m,
			lhs.ncols() == k,
			rhs.nrows() == k,
			rhs.ncols() == n,
			par.shape() == self.par,
		));
	}
}

/// P1, the matrix product: `dst ← α·op(lhs)·op(rhs)` or `dst ← dst + α·op(lhs)·op(rhs)`.
///
/// See the [module documentation](self) for the contract.
pub trait Gemm<T: ComplexField>:
	Copy + Default + Send + Sync + 'static
{
	/// The provider's choice for one call.
	type Plan: Copy + core::fmt::Debug + Send + Sync + 'static;

	/// The plan of `call` on a `Par` of shape `par`: a pure function of the two on this host.
	fn plan(call: GemmCall, par: ParShape) -> Self::Plan;

	/// The scratch [`Gemm::run`] needs for `plan`.
	fn scratch(plan: &Self::Plan) -> StackReq;

	/// The serial time and the width of `plan`, for a driver's decisions.
	fn estimate(plan: &Self::Plan) -> Estimate;

	/// The product, as `plan` says. See the [module documentation](self).
	///
	/// # Panics
	///
	/// When the views are not of `plan`'s call, or `par` is not of its parallelism; when
	/// `stack` cannot hold [`Gemm::scratch`] of `plan`. Each before `dst` is written.
	#[allow(clippy::too_many_arguments)]
	fn run(
		plan: &Self::Plan,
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

	/// The product with working memory the provider finds itself: what the allocating entries
	/// ([`matmul`](crate::linalg::matmul::matmul) and
	/// [`matmul_with_conj`](crate::linalg::matmul::matmul_with_conj)) call, so that a provider
	/// may keep its memory between calls (in thread-locals, say) instead of having it
	/// allocated for every call. It may allocate; otherwise the contract is that of
	/// [`Gemm::run`].
	///
	/// The default allocates [`Gemm::scratch`] (nothing when it is empty) and calls
	/// [`Gemm::run`].
	///
	/// New in this trial (#34).
	#[allow(clippy::too_many_arguments)]
	fn run_alloc(
		plan: &Self::Plan,
		dst: MatMut<'_, T, usize, usize>,
		accum: Accum,
		lhs: MatRef<'_, T, usize, usize>,
		conj_lhs: Conj,
		rhs: MatRef<'_, T, usize, usize>,
		conj_rhs: Conj,
		alpha: &T,
		par: Par<'_>,
	) {
		let req = Self::scratch(plan);
		let mut empty = [];
		let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
		let stack = match &mut buf {
			Some(buf) => MemStack::new(buf),
			None => MemStack::new(&mut empty),
		};
		Self::run(
			plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		)
	}
}

/// A scalar whose kernel provider implements every hook: what the drivers of this crate ask for.
/// Implemented for every [`ComplexField`] whose provider does, so a scalar writes nothing for it.
pub trait KernelField: ComplexField<Kernels: Gemm<Self>> {}

impl<T: ComplexField<Kernels: Gemm<T>>> KernelField for T {}
