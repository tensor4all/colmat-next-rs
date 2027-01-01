//! The matrix product (P1): `dst ← α·op(lhs)·op(rhs)` or `dst ← dst + α·op(lhs)·op(rhs)`.
//!
//! The driver over any [`Backend`]: each entry takes the backend first. `colmat-core` offers the
//! same entries on each scalar's default backend.
//!
//! - [`matmul_with_scratch`] takes all its working memory from a [`MemStack`] sized with
//!   [`matmul_scratch`], and allocates nothing else (design record §5, "Workspace"), from the
//!   first call on (#34);
//! - [`matmul`] and [`matmul_with_conj`] allocate the driver's own scratch, once per call, and
//!   let the backend find its memory itself ([`Backend::gemm_run_alloc`]): the packed kernels of
//!   `colmat-kernels` keep theirs in thread-locals.
//!
//! The driver handles the empty, vector and rank-one cases with the generic kernels of
//! [`generic`], whatever the backend, and hands every other product to the
//! backend: it asks it for a plan of the call ([`Backend::gemm_plan`]), and runs that plan.
//!
//! Ported from colmat-rs `faer/src/linalg/matmul/mod.rs` at `71337cdc` (`matmul_imp`,
//! `matmul`, `matmul_with_conj` and `precondition`, lines 1260-1680 and 2019-2200; MIT, faer's
//! notice in `LICENSE-faer`). Changed in this trial (#23): the choice of a native kernel moved
//! from `IS_NATIVE_*` tests and `transmute_copy` to the backend (debts K1, K2), the entries take
//! or size scratch, and the triangular products and the uninitialised-output entry are not
//! ported in this step. Moved from `colmat-core`'s `linalg/matmul/mod.rs`, and the backend
//! made a parameter, in #60 (step 2).

use crate::backend::{Backend, GemmCall};
use crate::generic;
use crate::mat::{AsMatMut, AsMatRef, MatMut, MatRef};
use crate::{Accum, Conj, Par, ParShape, Shape};
use colmat_base::workspace::{ScratchReq, take_region};
use colmat_traits::math_utils::zero;
use colmat_traits::{ComplexField, Conjugate};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use reborrow::*;

#[track_caller]
fn precondition<M: Shape, N: Shape, K: Shape>(
	dst_nrows: M,
	dst_ncols: N,
	lhs_nrows: M,
	lhs_ncols: K,
	rhs_nrows: K,
	rhs_ncols: N,
) {
	equator::assert!(all(
		dst_nrows == lhs_nrows,
		dst_ncols == rhs_ncols,
		lhs_ncols == rhs_nrows,
	));
}

/// The scratch [`matmul_with_scratch`] needs on `backend` for an `m x n` product of depth `k`
/// on `par`, in three classes ([`ScratchReq`], #79).
///
/// It depends on the shape and the parallelism only, not on the strides or the conjugation.
/// It holds the backend's own ([`Backend::gemm_scratch`] of its plan), and, as `shared`, the
/// partial sums of a column-major matrix-vector product whose depth a team splits
/// (`nrows x width` elements, #28): see [`matmul_with_scratch`], "Rounding on a team". On x86-64
/// the packed products of `colmat-kernels` ask for about twice the L3 size per participant
/// whatever their shape: see [`matmul_with_scratch`], "Allocation".
///
/// The stack of [`matmul_with_scratch`] holds it caller-backed on the degree of `par`
/// ([`ScratchReq::caller_backed`]).
pub fn matmul_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> ScratchReq {
	matmul_needs(backend, m, n, k, par).0
}

/// [`matmul_scratch`], and the width the call takes it at: its plan's.
pub(crate) fn matmul_needs<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> (ScratchReq, usize) {
	if m == 0 || n == 0 || k == 0 {
		return (ScratchReq::EMPTY, 1);
	}
	// The general product: every shape reaches it when its layout has no shortcut (a strided
	// vector, a rank-one product whose `dst` is neither column- nor row-major), and the query
	// does not see the layout.
	let plan = backend.gemm_plan(GemmCall::new(m, n, k), par);
	plan_needs(backend, &plan, m, n, k, par)
}

/// [`matmul_needs`] from a plan already built for the non-empty `m x n x k` product on `par`.
fn plan_needs<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &B::GemmPlan,
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> (ScratchReq, usize) {
	let width = backend.gemm_estimate(plan).width;
	// the participants are one domain on the caller-backed route (spec §6.3)
	let general = backend.gemm_scratch(plan, width);
	(
		ScratchReq::shared(driver_scratch::<T>(m, n, k, par)).or(general),
		width,
	)
}

/// An upper bound on [`matmul_scratch`] of every product of at most `m x n x k` on `par` or on a
/// narrower `Par` (a sub-team of its team, or `Par::Seq`), class by class: what a recursion or a
/// driver that runs many products of at most that shape sizes its stack by, without building a
/// plan for each (#83).
///
/// It is the backend's [`Backend::gemm_scratch`] of the `m x n x k` plan on `par`, which the
/// backend contract makes monotone in the shape and no larger on a narrower `Par`, and, on a
/// team and a depth of at least `DEPTH_SPLIT_MIN_DEPTH`, the partial sums of a column-major
/// matrix-vector product whose depth the team splits (`max(m, n)` rows, one column per
/// participant), whether or not the shape takes that split.
/// Monotone in `m`, `n` and `k`. O(1): one plan, or two on a team with a workspace.
pub fn matmul_scratch_bound<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> ScratchReq {
	if m == 0 || n == 0 || k == 0 {
		return ScratchReq::EMPTY;
	}
	let plan = backend.gemm_plan(GemmCall::new(m, n, k), par);
	let degree = par.degree();
	let width = if degree < 2 {
		1
	} else {
		backend.gemm_estimate(&plan).width
	};
	let partials = if degree < 2 || k < generic::DEPTH_SPLIT_MIN_DEPTH {
		StackReq::EMPTY
	} else {
		crate::workspace::temp_mat_scratch::<T>(
			Ord::max(m, n),
			Ord::min(degree, k),
		)
	};
	let mut general = backend.gemm_scratch(&plan, width);
	if par.has_workspace() {
		// a kernel that finds its own memory on a team with a workspace asks for none there
		// (`t4a-private-gemm-x86`, #79 stage 2), but does for a product on `Par::Seq`
		let seq = backend.gemm_plan(GemmCall::new(m, n, k), ParShape::Seq);
		general = general.or(backend.gemm_scratch(&seq, 1));
	}
	ScratchReq::shared(partials).or(general)
}

/// The scratch of the driver itself, without the backend's: the partial sums of a column-major
/// matrix-vector product whose depth a team splits. What the allocating entries allocate, since
/// their backend finds its own memory ([`Backend::gemm_run_alloc`]).
fn driver_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	k: usize,
	par: ParShape,
) -> StackReq {
	if m == 0 || n == 0 || k <= 1 {
		return StackReq::EMPTY;
	}
	let col = if n == 1 {
		generic::matvec_colmajor_scratch::<T>(m, k, par)
	} else {
		StackReq::EMPTY
	};
	let row = if m == 1 {
		generic::matvec_colmajor_scratch::<T>(n, k, par)
	} else {
		StackReq::EMPTY
	};
	col.or(row)
}

/// `dst ← α·op(lhs)·op(rhs)` (for [`Accum::Replace`]; `dst` is then not read) or
/// `dst ← dst + α·op(lhs)·op(rhs)` (for [`Accum::Add`]), where `op` conjugates an operand when
/// its `Conj` says so, on `backend`, with all working memory taken from `stack`.
///
/// `stack` must hold [`matmul_scratch(backend, m, n, k, par.shape())`](matmul_scratch) on the
/// caller-backed route at the degree of `par`
/// ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)); the call takes it at the
/// width of the backend's plan, which is at most that. The call allocates nothing else, from
/// the first call on, except as below.
///
/// # Allocation
///
/// Nothing is allocated, from the first call on, on any path, if the backend keeps its contract:
/// the packed products of `colmat-kernels` take their packing memory from `stack` too (#34). The
/// entry builds its plan once, computes [`matmul_scratch`] from it to check `stack` and runs the
/// same plan; a packed product on a team then sizes one part of `stack` per tile for the width it
/// runs at.
///
/// **On a team with a workspace** (a token of a reserved `threadteam::Team`, #79) the tiles of a
/// `t4a-gemm` product take their packing memory from the workspace, where each participant finds
/// its own, and not from `stack`:
///
/// - The first calls make the slots, and the very first one allocates the tables of the workspace.
///   A call whose slots are ready allocates nothing. The slots stay with the team
///   ([`reserve_workspace`](colmat_base::workspace::reserve_workspace), "What stays after the
///   call").
/// - A product whose slots do not fit the cap
///   ([`TeamWorkspace::fits`](colmat_base::TeamWorkspace::fits)) takes them from `stack`, with the
///   same bits, and loses the placement of that memory. This is temporary, until the kernels share
///   one pack per L3 domain. The feature `probe-counters` counts such products
///   (`Counts::over_cap_splits`).
/// - `t4a-private-gemm-x86` uses its own thread-local buffers on such a team for now, and asks
///   nothing of `stack` or of the workspace. They grow, and so allocate, with the first product
///   and with a larger one later; a repeated call allocates nothing.
///
/// **On x86-64 the request does not shrink with the shape.** `t4a-private-gemm-x86` asks for
/// its L3-sized packing buffers whatever the shape, so on `NativeBackend` [`matmul_scratch`]
/// is about twice the L3 size per participant for every product above `16^3` multiply-adds: on
/// a host with a 32 MiB L3, about 64 MiB for a `17^3` product, and four times that on a team of
/// four without a workspace. [`matmul`] and [`matmul_with_conj`] do not take their memory from a stack, so this
/// reaches only a caller of this entry.
///
/// # Rounding on a team
///
/// **Guaranteed: the same call gives the same bits every time.** On one host class, the same
/// binary called with the same backend, shape, layout, conjugation, accumulation and team width
/// (or `Par::Seq`) returns a bitwise identical result on every call: the split of the output, the
/// kernel of each tile and the order of every addition depend on these inputs only, never on
/// timing (#53).
///
/// **Not guaranteed: equality across widths.** `Par::Seq` and a team, or two team widths, may
/// round differently, within the error bound of the product. Two causes are known:
///
/// - The packed products of `NativeBackend` call their kernel once per tile, and the kernel may
///   choose its instruction set from the tile's shape. On an Apple M4 or later, with the
///   `apple-sme` feature (a default), `t4a-gemm` takes SME for an `f64` `16 x 128 x 128`
///   product but NEON for each of its `16 x 64` tiles on a team of two
///   (`gemm_common::sme_thresholds`). The maintainer kept this because it is faster (#53;
///   `docs/design/kernel-selection.md` §5.3, proposed in #52).
/// - A column-major matrix-vector product (`n == 1` with a column-major `lhs`, or `m == 1` with
///   a row-major `rhs`) of depth at least 1024 whose matrix is larger than 8 MiB or whose
///   columns are at most 512 bytes splits its depth, as colmat-rs did, and adds the partial sums
///   in order (#28).
///
/// Otherwise every element is computed as on one thread. A caller that needs the same bits
/// from run to run must therefore also fix the team width. Since tensor4all/t4a-gemm#25 (#45),
/// `t4a-gemm` groups the depth of every element the same way whatever the tile's shape. Before
/// that, `f64` `257 x 3 x 513` differed between `Par::Seq` and a team on hosts without SME.
///
/// # Panics
///
/// When the shapes do not agree (`dst` is `m x n`, `lhs` is `m x k`, `rhs` is `k x n`), or when
/// `stack` cannot hold the scratch, or the workspace of the team refuses its slots
/// ([`reserve_workspace`](colmat_base::workspace::reserve_workspace)); all before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul_with_scratch<
	T: ComplexField,
	B: Backend<T>,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
	stack: &mut MemStack,
) {
	let mut dst = dst;
	let dst = dst.as_mat_mut();
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	let (m, n, k) = (
		dst.nrows().unbound(),
		dst.ncols().unbound(),
		lhs.ncols().unbound(),
	);
	// the call takes the scratch at its plan's width, at most the degree of `par`
	// One plan for the check and the run (#83): the general product's, which every non-empty
	// shape may reach (see `matmul_needs`).
	let plan = (m != 0 && n != 0 && k != 0)
		.then(|| backend.gemm_plan(GemmCall::new(m, n, k), par.shape()));
	let (req, width) = match &plan {
		Some(plan) => plan_needs(backend, plan, m, n, k, par.shape()),
		None => (ScratchReq::EMPTY, 1),
	};
	let bytes = req.caller_backed_bytes(width);
	crate::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(width)));
	let (region, _) = take_region(stack, bytes);
	let stack = MemStack::new(region);
	matmul_imp(
		backend,
		dst.as_dyn_mut().as_dyn_stride_mut(),
		accum,
		lhs.as_dyn().as_dyn_stride(),
		conj_lhs,
		rhs.as_dyn().as_dyn_stride(),
		conj_rhs,
		&alpha,
		par,
		stack,
		Packing::Stack,
		plan.as_ref(),
	);
}

/// [`matmul_with_scratch`] without its stack check, for a caller that has already checked a
/// bound on this call's scratch: a driver whose public entry checked its plan's bound, or a
/// recursion whose entry checked its own (#83, proposed in this trial). The views are those of
/// [`matmul_with_scratch`], already of one dynamic shape.
///
/// The caller promises that `stack` holds [`matmul_scratch`] of this call. With
/// `debug_assertions` that is checked, before `dst` is written; without, a short stack still
/// panics, inside the product, but parts of `dst` may already be written.
///
/// # Panics
///
/// When the shapes do not agree, before `dst` is written; when `stack` is short, as above.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul_prechecked<T: ComplexField, B: Backend<T>>(
	backend: &B,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par,
	stack: &mut MemStack,
) {
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	let (m, n, k) = (dst.nrows(), dst.ncols(), lhs.ncols());
	let plan = (m != 0 && n != 0 && k != 0)
		.then(|| backend.gemm_plan(GemmCall::new(m, n, k), par.shape()));
	#[cfg(debug_assertions)]
	if let Some(plan) = &plan {
		let (req, width) = plan_needs(backend, plan, m, n, k, par.shape());
		debug_assert!(stack.can_hold(req.caller_backed(width)));
	}
	matmul_imp(
		backend,
		dst,
		accum,
		lhs,
		conj_lhs,
		rhs,
		conj_rhs,
		alpha,
		par,
		stack,
		Packing::Prechecked,
		plan.as_ref(),
	);
}

/// [`matmul_with_scratch`] with the scratch allocated by the call.
///
/// # Allocation
///
/// This entry allocates, once per call, the driver's own scratch: the partial sums of a
/// column-major matrix-vector product whose depth a team splits, and nothing for any other
/// product. The backend finds its memory itself ([`Backend::gemm_run_alloc`]): the packed
/// products of `colmat-kernels` keep theirs in thread-locals, so
///
/// - `t4a-gemm` allocates on a thread's first call (an L2-sized buffer and the pack buffer),
///   and on every call whose pack exceeds the L2 size;
/// - `t4a-private-gemm-x86` (x86-64) allocates on a thread's first call, and when a product
///   needs more than the memory it holds.
///
/// Code that must not allocate calls [`matmul_with_scratch`] instead.
///
/// # Panics
///
/// When the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul_with_conj<
	T: ComplexField,
	B: Backend<T>,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = M, Cols = K>,
	conj_lhs: Conj,
	rhs: impl AsMatRef<T = T, Rows = K, Cols = N>,
	conj_rhs: Conj,
	alpha: T,
	par: Par,
) {
	let mut dst = dst;
	let dst = dst.as_mat_mut();
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	precondition(
		dst.nrows(),
		dst.ncols(),
		lhs.nrows(),
		lhs.ncols(),
		rhs.nrows(),
		rhs.ncols(),
	);
	let (m, n, k) = (
		dst.nrows().unbound(),
		dst.ncols().unbound(),
		lhs.ncols().unbound(),
	);
	// the driver's own scratch only: the backend finds its memory itself
	let req = driver_scratch::<T>(m, n, k, par.shape());
	// no buffer at all for an empty request: the common case, and a small product should not
	// pay for the allocator's call
	let mut empty = [];
	let mut buf = (req.size_bytes() != 0).then(|| MemBuffer::new(req));
	let stack = match &mut buf {
		Some(buf) => MemStack::new(buf),
		None => MemStack::new(&mut empty),
	};
	matmul_imp(
		backend,
		dst.as_dyn_mut().as_dyn_stride_mut(),
		accum,
		lhs.as_dyn().as_dyn_stride(),
		conj_lhs,
		rhs.as_dyn().as_dyn_stride(),
		conj_rhs,
		&alpha,
		par,
		stack,
		Packing::Provider,
		None,
	);
}

/// [`matmul_with_conj`] for operands whose conjugation is in their type: `lhs` and `rhs` may be
/// views of `T` or of its conjugate (`.conjugate()`).
///
/// # Allocation
///
/// As [`matmul_with_conj`]. Code that must not allocate calls [`matmul_with_scratch`] instead.
///
/// # Panics
///
/// When the shapes do not agree, before `dst` is written.
///
/// # Example
///
/// ```
/// use colmat_base::{Accum, Mat, Par, mat};
/// use colmat_primitives::GenericBackend;
/// use colmat_primitives::matmul::matmul;
/// let lhs = mat![[0.0, 2.0], [1.0, 3.0]];
/// let rhs = mat![[4.0, 6.0], [5.0, 7.0]];
/// let mut dst = Mat::<f64>::zeros(2, 2);
/// matmul(&GenericBackend, &mut dst, Accum::Replace, &lhs, &rhs, 2.5, Par::Seq);
/// assert_eq!(dst, mat![[25.0, 35.0], [47.5, 67.5]]);
/// ```
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn matmul<
	T: ComplexField,
	B: Backend<T>,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
	M: Shape,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = M, Cols = N>,
	accum: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = M, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: T,
	par: Par,
) {
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	matmul_with_conj(
		backend,
		dst,
		accum,
		lhs.canonical(),
		const { Conj::get::<LhsT>() },
		rhs.canonical(),
		const { Conj::get::<RhsT>() },
		alpha,
		par,
	)
}

/// Where the backend's working memory comes from.
#[derive(Clone, Copy)]
enum Packing {
	/// From the stack ([`Backend::gemm_run`]), which holds [`matmul_scratch`] caller-backed at
	/// the plan's width.
	Stack,
	/// From the backend ([`Backend::gemm_run_alloc`]); the stack holds [`driver_scratch`].
	Provider,
	/// From the stack, as [`Packing::Stack`], which the caller has checked
	/// ([`Backend::gemm_run_prechecked`], #83).
	Prechecked,
}

/// The driver: shapes agree and `stack` holds what `packing` says. `planned` is the plan of the
/// `m x n x k` product on `par.shape()` when the caller built it already, so that it is not built
/// twice.
#[allow(clippy::too_many_arguments)]
fn matmul_imp<T: ComplexField, B: Backend<T>>(
	backend: &B,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par,
	stack: &mut MemStack,
	packing: Packing,
	planned: Option<&B::GemmPlan>,
) {
	let mut dst = dst;
	let (m, n) = dst.shape();
	let k = lhs.ncols();
	if m == 0 || n == 0 {
		return;
	}
	if k == 0 {
		if accum == Accum::Replace {
			dst.fill(zero());
		}
		return;
	}
	let (mut lhs, mut rhs) = (lhs, rhs);
	// Positive strides, so that a contiguous direction is found whichever way the views run.
	if dst.row_stride() < 0 {
		dst = dst.reverse_rows_mut();
		lhs = lhs.reverse_rows();
	}
	if dst.col_stride() < 0 {
		dst = dst.reverse_cols_mut();
		rhs = rhs.reverse_cols();
	}
	if lhs.col_stride() < 0 {
		lhs = lhs.reverse_cols();
		rhs = rhs.reverse_rows();
	}
	let mut par = par;
	if n == 1 {
		match matvec(
			dst.rb_mut(),
			accum,
			lhs,
			conj_lhs,
			rhs,
			conj_rhs,
			alpha,
			par,
			stack,
		) {
			None => return,
			Some(p) => par = p,
		}
	}
	if m == 1 {
		let d = dst.rb_mut().transpose_mut();
		match matvec(
			d,
			accum,
			rhs.transpose(),
			conj_rhs,
			lhs.transpose(),
			conj_lhs,
			alpha,
			par,
			stack,
		) {
			None => return,
			Some(p) => par = p,
		}
	}
	if k == 1 {
		crate::with_dim!(M, m);
		crate::with_dim!(N, n);
		crate::with_dim!(K, 1usize);
		let z = K.idx(0);
		let l = lhs.as_shape(M, K);
		let r = rhs.as_shape(K, N);
		if let (Some(d), Some(l)) = (
			dst.rb_mut().as_shape_mut(M, N).try_as_col_major_mut(),
			l.try_as_col_major(),
		) {
			generic::rank_update(
				d,
				accum,
				l.col(z),
				conj_lhs,
				r.row(z),
				conj_rhs,
				alpha,
				par,
			);
			return;
		}
		if let (Some(d), Some(r)) = (
			dst.rb_mut().as_shape_mut(M, N).try_as_row_major_mut(),
			r.try_as_row_major(),
		) {
			generic::rank_update(
				d.transpose_mut(),
				accum,
				r.row(z).transpose(),
				conj_rhs,
				l.col(z).transpose(),
				conj_lhs,
				alpha,
				par,
			);
			return;
		}
	}
	// planned for the shape of the `Par` the call was given, as `matmul_scratch` was
	let plan = match planned {
		Some(plan) => *plan,
		None => backend.gemm_plan(GemmCall::new(m, n, k), par.shape()),
	};
	match packing {
		Packing::Stack => backend.gemm_run(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		),
		Packing::Provider => backend.gemm_run_alloc(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
		),
		Packing::Prechecked => backend.gemm_run_prechecked(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		),
	}
}

/// The product with a single column `dst` on a contiguous layout, if it has one. Hands `par`
/// back when it has none and did not run.
#[allow(clippy::too_many_arguments)]
fn matvec<'p, T: ComplexField>(
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par<'p>,
	stack: &mut MemStack,
) -> Option<Par<'p>> {
	crate::with_dim!(M, dst.nrows());
	crate::with_dim!(K, lhs.ncols());
	crate::with_dim!(N, 1usize);
	let first = N.idx(0);
	let mut dst = dst.as_shape_mut(M, N);
	let lhs = lhs.as_shape(M, K);
	let rhs = rhs.as_shape(K, N);
	if let (Some(d), Some(l)) =
		(dst.rb_mut().try_as_col_major_mut(), lhs.try_as_col_major())
	{
		generic::matvec_colmajor(
			d.col_mut(first),
			accum,
			l,
			conj_lhs,
			rhs.col(first),
			conj_rhs,
			alpha,
			par,
			stack,
		);
		return None;
	}
	if let (Some(r), Some(l)) = (rhs.try_as_col_major(), lhs.try_as_row_major())
	{
		generic::matvec_rowmajor(
			dst.col_mut(first),
			accum,
			l,
			conj_lhs,
			r.col(first),
			conj_rhs,
			alpha,
			par,
		);
		return None;
	}
	Some(par)
}
