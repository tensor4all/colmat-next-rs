//! The triangular-output product (`gemmt`; #66, #54 stage 1): `dst ← [dst +] α·op(lhs)·op(rhs)`
//! on a triangle of a square `dst` only. With `rhs = lhsᴴ` it is the Hermitian rank-`k` update
//! `herk` (`syrk` with `lhsᵀ`), which the trailing update of Cholesky runs.
//!
//! - [`gemmt_with_scratch`], [`gemmt_with_conj`] and [`gemmt`] are the driver over any
//!   [`Backend`], as [`crate::matmul`] is for the product. A backend computes the lower
//!   triangle only ([`Backend::gemmt_run`]); the driver reaches the upper one by transposing the
//!   call, and handles the empty and depth-zero cases itself.
//! - [`RecursivePlan`] and [`run_recursive`] compute the lower triangle on any backend's matrix
//!   product, by halving the triangle: [`GenericBackend`](crate::GenericBackend) runs them, and
//!   so does `colmat-kernels`'s `NativeBackend` where it has no triangular kernel of its own.
//!   Another backend may.
//!
//! # The recursion
//!
//! A triangle of order `n` above 16 is cut at `n / 2`: the bottom-left block is a matrix product,
//! and the two diagonal blocks are triangles of the same kind, cut again. The block and the pair
//! of triangles run side by side on a team (`join_raw`), and so do the two triangles, when a
//! join of two pays for the triangle's work (`n·n·k / 2` multiply-adds at the product's rate,
//! two sections). A triangle of order at most 16 is computed whole into a buffer on the stack by
//! the matrix product, and its triangle added to `dst`.
//!
//! The shape of the recursion, where it runs side by side and the width of each part depend on
//! the call and the `ParShape` only, so the plan's scratch is known before the run: it is a bound
//! on the scratch of every matrix product the recursion runs, with the products that run side by
//! side each taking its own part of the stack, computed without walking the recursion
//! ([`recursive_scratch`], #83). On a team of width `w` the first half of a join runs
//! on `w - w/2` participants and the second on `w/2`, as `join_raw` splits.
//!
//! # Provenance
//!
//! Ported from colmat-rs `faer/src/linalg/matmul/triangular.rs` at `45a5be2` (the commit
//! `docs/design/kernel-selection.md` §12 was compiled at; unchanged since `71337cdc`):
//! `mat_x_mat_into_lower_impl_unchecked` (lines 630-937 without its x86-64 branch, which
//! `colmat-kernels` ports), `accum_lower`, and the transposition of `matmul_imp` for an upper
//! `dst`; MIT, faer's notice in `LICENSE-faer`. Changed in this trial (#66):
//!
//! - the products of the recursion run on a backend passed in, through the driver of
//!   [`crate::matmul`], instead of colmat-rs's `matmul_with_conj`;
//! - their working memory comes from the caller's stack, split between the products that run
//!   side by side, instead of each product allocating its own;
//! - the buffer of a triangle of order at most 16 is column-major and starts zeroed, where
//!   colmat-rs took it uninitialised and laid out like `dst` at the same alignment
//!   (`stack_mat_16x16`); the values computed into it are the same;
//! - only a dense `lhs` and `rhs` are taken: a triangular operand (colmat-rs's other
//!   `BlockStructure`s, which `trmm` needs) joins with QR (#54 stage 4).

use crate::backend::{Backend, Estimate, GemmtCall};
use crate::mat::{AsMatMut, AsMatRef, MatMut, MatRef};
use crate::matmul::{
	matmul_needs, matmul_prechecked, matmul_scratch_bound, matmul_with_conj,
};
use crate::zip::Diag;
use crate::{Accum, Conj, Par, ParShape, Shape};
use colmat_base::workspace::{ScratchReq, region_bytes, take_region};
use colmat_base::{unzip, zip};
use colmat_traits::math_utils::zero;
use colmat_traits::{ComplexField, Conjugate};
use dyn_stack::{MemStack, StackReq};
use reborrow::*;

/// A triangle of a square matrix, with or without its diagonal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
	/// The entries `i >= j`.
	Lower,
	/// The entries `i > j`.
	StrictLower,
	/// The entries `i <= j`.
	Upper,
	/// The entries `i < j`.
	StrictUpper,
}

impl Triangle {
	/// Whether the diagonal is left out.
	#[inline]
	pub fn is_strict(self) -> bool {
		matches!(self, Self::StrictLower | Self::StrictUpper)
	}

	/// Whether it is a lower triangle.
	#[inline]
	pub fn is_lower(self) -> bool {
		matches!(self, Self::Lower | Self::StrictLower)
	}
}

/// The order up to which a triangle is computed whole into a buffer (colmat-rs's 16).
const BASE: usize = 16;

/// The plan of the recursion ([`run_recursive`]): the call and the parallelism it was made for,
/// the serial nanoseconds per multiply-add (the serial time of the triangle is computed when
/// asked for), and the width it runs at (the `ParShape`'s degree when the
/// first join pays, 1 otherwise).
///
/// [`GenericBackend`](crate::GenericBackend)'s plan of the triangular-output product, and what
/// another backend embeds in its own when it runs the recursion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecursivePlan {
	call: GemmtCall,
	par: ParShape,
	/// serial nanoseconds per multiply-add, as bits (the plan stays `Eq`): the serial time is
	/// computed when asked for (#83)
	ns_per_mac: u64,
	width: usize,
}

impl RecursivePlan {
	/// The plan of `call` on `par`, for a scalar `T` at `ns_per_mac` serial nanoseconds per
	/// multiply-add.
	pub fn new<T: ComplexField>(
		call: GemmtCall,
		par: ParShape,
		ns_per_mac: f64,
	) -> Self {
		let width = if join_pays::<T>(par, call.n, call.k) {
			par.degree()
		} else {
			1
		};
		Self {
			call,
			par,
			ns_per_mac: ns_per_mac.to_bits(),
			width,
		}
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> GemmtCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// The serial time and the width.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		let serial = colmat_base::utils::cost::serial_time(
			triangle_macs(self.call.n, self.call.k),
			f64::from_bits(self.ns_per_mac),
		);
		Estimate::new(serial, self.width)
	}

	/// Panics, before anything is written, when the views are not of the plan's call or `par`
	/// is not of the plan's parallelism: a stack sized for this plan may be too small for any
	/// other.
	#[track_caller]
	pub fn check<T>(
		&self,
		dst: &MatMut<'_, T, usize, usize>,
		lhs: &MatRef<'_, T, usize, usize>,
		rhs: &MatRef<'_, T, usize, usize>,
		par: &Par<'_>,
	) {
		check_call(self.call, self.par, dst, lhs, rhs, par)
	}
}

/// Panics when the views are not of `call` or `par` is not of shape `shape`: the check every
/// backend's [`Backend::gemmt_run`] makes before it writes.
#[track_caller]
pub fn check_call<T>(
	call: GemmtCall,
	shape: ParShape,
	dst: &MatMut<'_, T, usize, usize>,
	lhs: &MatRef<'_, T, usize, usize>,
	rhs: &MatRef<'_, T, usize, usize>,
	par: &Par<'_>,
) {
	crate::probe_hooks::note_plan_check();
	let GemmtCall { n, k, .. } = call;
	equator::assert!(all(
		dst.nrows() == n,
		dst.ncols() == n,
		lhs.nrows() == n,
		lhs.ncols() == k,
		rhs.nrows() == k,
		rhs.ncols() == n,
		par.shape() == shape,
	));
}

/// The multiply-adds of a triangle of order `n` and depth `k`, as colmat-rs counts them.
#[inline]
pub fn triangle_macs(n: usize, k: usize) -> usize {
	n.saturating_mul(n).saturating_mul(k) / 2
}

/// Whether a join of the recursion pays for a triangle of order `n` and depth `k` on `par`:
/// colmat-rs's `join_pays` (two sections at width 2) of the triangle's multiply-adds at the
/// product's rate, from the shape alone.
fn join_pays<T: ComplexField>(par: ParShape, n: usize, k: usize) -> bool {
	if par.degree() < 2 {
		return false;
	}
	let estimate = colmat_base::utils::cost::serial_time(
		triangle_macs(n, k),
		colmat_base::utils::cost::rate::gemm_mac().of::<T>(),
	);
	par.pays(estimate, 2, core::num::NonZeroUsize::new(2).unwrap())
}

/// The shapes of the two halves of a join on `par` (degree at least 2), as `join_raw` splits a
/// team: `w - w/2` participants and `w/2`.
fn halves(par: ParShape) -> (ParShape, ParShape) {
	match par {
		#[cfg(feature = "threadteam")]
		ParShape::Team(n, costs, workspace) => {
			let w = n.get();
			let nz = |x: usize| core::num::NonZeroUsize::new(x).unwrap();
			(
				ParShape::Team(nz(w - w / 2), costs, workspace),
				ParShape::Team(nz(w / 2), costs, workspace),
			)
		},
		_ => unreachable!("a join of one participant is not split"),
	}
}

/// The scratch of a join of `a` and `b` on `par`, each given as its request and the width it
/// takes it at: one after the other on one participant (the first on `par`, the second on
/// `Par::Seq`, as `join_raw` runs them); side by side otherwise, the first's whole region in
/// front (`shared` of the join), then the second's classes (#79).
fn join_scratch(
	par: ParShape,
	a: impl FnOnce(ParShape) -> (ScratchReq, usize),
	b: impl FnOnce(ParShape) -> (ScratchReq, usize),
) -> ScratchReq {
	if par.degree() < 2 {
		return a(par).0.or(b(ParShape::Seq).0);
	}
	let (pa, pb) = halves(par);
	let (ra, wa) = a(pa);
	ScratchReq::shared(StackReq::new::<u8>(ra.caller_backed_bytes(wa)))
		.with_workspace(ra.workspace)
		.and(b(pb).0)
}

/// Runs `a` and `b` as `join_raw` does, each with its part of `stack` ([`join_scratch`]):
/// `a_req` is the scratch of `a` on the shape it runs at, and the width it takes it at. Without
/// a stack, both find their memory themselves.
fn join_with_stack(
	par: Par<'_>,
	stack: Option<&mut MemStack>,
	a_req: impl FnOnce(ParShape) -> (ScratchReq, usize),
	a: impl Send + FnOnce(Par<'_>, Option<&mut MemStack>),
	b: impl Send + FnOnce(Par<'_>, Option<&mut MemStack>),
) {
	if par.degree() < 2 {
		let mut stack = stack;
		a(par, stack.as_deref_mut());
		b(Par::Seq, stack);
		return;
	}
	let (pa, _) = halves(par.shape());
	match stack {
		None => colmat_base::utils::thread::join_raw(
			|par| a(par, None),
			|par| b(par, None),
			par,
		),
		Some(stack) => {
			let (req, width) = a_req(pa);
			let bytes = req.caller_backed_bytes(width);
			let (front, rest) = take_region(stack, bytes);
			colmat_base::utils::thread::join_raw(
				move |par| a(par, Some(MemStack::new(front))),
				move |par| b(par, Some(rest)),
				par,
			)
		},
	}
}

/// The scratch of [`run_recursive`] under `plan`, on `backend`, in three classes: the parts of
/// the joins as `shared`, the products' own classes as they are (#79). The run takes it at the
/// plan's width.
///
/// An upper bound, monotone in the call's `n` and `k`, computed without walking the recursion
/// (#83): every product of the recursion is at most `n x n x k`, so one bound on all of them
/// ([`matmul_scratch_bound`]) stands for each. On one thread that is the whole scratch. On a
/// team, the joins are laid out as the run lays them out, by the team's width alone and as if
/// every join paid (O(log width) steps): so the bound does not depend on the cost model, and
/// does not grow as the team narrows.
pub fn recursive_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &RecursivePlan,
) -> ScratchReq {
	let GemmtCall { n, k, .. } = plan.call;
	if n == 0 || k == 0 {
		return ScratchReq::EMPTY;
	}
	// the products on the team and, below a join or where none pays, on one thread
	let mut product = matmul_scratch_bound(backend, n, n, k, plan.par);
	if plan.par.degree() >= 2 {
		product =
			product.or(matmul_scratch_bound(backend, n, n, k, ParShape::Seq));
	}
	if n <= BASE {
		return product;
	}
	triangle_bound(product, plan.par.degree())
}

/// [`triangle_scratch`] of a triangle on a team of `degree` participants, every product taken
/// at `product` and every join assumed to pay: the first half's product side by side with the
/// second half's join of two triangles ([`join_scratch`]), caller-backed on `degree`
/// ([`side_by_side`]).
fn triangle_bound(product: ScratchReq, degree: usize) -> ScratchReq {
	if degree < 2 {
		return product;
	}
	// the second half, on `degree / 2` participants, joins two triangles
	let b = degree / 2;
	let inner = if b < 2 {
		product
	} else {
		let (qa, qb) = (b - b / 2, b / 2);
		let ta = triangle_bound(product, qa);
		let tb = if qb == qa {
			ta
		} else {
			triangle_bound(product, qb)
		};
		side_by_side(ta, tb)
	};
	product.or(side_by_side(product, inner))
}

/// Two requests side by side on the two halves of a join, as one request caller-backed on all
/// of its participants: `first`'s `shared` and `per_domain` bytes in front of `second`'s, and a
/// slot per participant as large as either's. At the join's width this is the bytes the join
/// lays out (`first` on its half, `second` on the other), with the products' slots kept in
/// `per_member`, so a backend's large per-tile scratch is not counted once more for the front
/// (#72).
fn side_by_side(first: ScratchReq, second: ScratchReq) -> ScratchReq {
	let front = region_bytes(first.shared)
		.saturating_add(region_bytes(first.per_domain));
	let bytes = |b: usize| {
		if b == 0 {
			ScratchReq::EMPTY
		} else {
			ScratchReq::shared(StackReq::new::<u8>(b))
		}
	};
	bytes(front)
		.and(ScratchReq::new(
			second.shared,
			second.per_domain,
			StackReq::EMPTY,
		))
		.and(
			ScratchReq::per_member(first.per_member)
				.or(ScratchReq::per_member(second.per_member)),
		)
		.with_workspace(first.workspace)
		.with_workspace(second.workspace)
}

/// The exact scratch of [`run_recursive`] under `plan`, by a walk of the whole recursion: what
/// [`recursive_scratch`] was before #83, kept as the reference its bound is tested against.
/// Not part of the interface: the tests of this and the dependent crates compare with it.
#[doc(hidden)]
pub fn recursive_scratch_walk<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &RecursivePlan,
) -> ScratchReq {
	let GemmtCall { n, k, .. } = plan.call;
	if n == 0 || k == 0 {
		return ScratchReq::EMPTY;
	}
	triangle_scratch(backend, n, k, plan.par).0
}

/// The scratch of one triangle of the recursion, what [`triangle`] takes, and the width it
/// takes it at: the degree of `par` when its first join pays (the joins split the whole team),
/// 1 otherwise (it runs on one participant).
fn triangle_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	par: ParShape,
) -> (ScratchReq, usize) {
	let par = if join_pays::<T>(par, n, k) {
		par
	} else {
		ParShape::Seq
	};
	let width = par.degree().max(1);
	if n <= BASE {
		return (matmul_needs(backend, n, n, k, par).0, width);
	}
	let bs = n / 2;
	let req = join_scratch(
		par,
		|p| matmul_needs(backend, n - bs, bs, k, p),
		|p| {
			let req = join_scratch(
				p,
				|q| triangle_scratch(backend, bs, k, q),
				|q| triangle_scratch(backend, n - bs, k, q),
			);
			(req, p.degree().max(1))
		},
	);
	(req, width)
}

/// The lower triangle of the product as `plan` says, without its checks, on `backend`'s matrix
/// product: with `Some(stack)`, every product takes its memory from `stack`, which holds
/// [`recursive_scratch`]; with `None`, they find it themselves (the allocating entry of the
/// driver, [`matmul_with_conj`]).
///
/// # Panics
///
/// When `stack` cannot hold [`recursive_scratch`] caller-backed at the plan's width, before
/// `dst` is written.
#[allow(clippy::too_many_arguments)]
pub fn run_recursive<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &RecursivePlan,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	mut par: Par<'_>,
	stack: Option<&mut MemStack>,
) {
	let stack = stack.map(|stack| {
		// before anything is written: the first product of the recursion would find a short
		// stack only after the blocks before it ran
		let req = recursive_scratch(backend, plan);
		crate::probe_hooks::note_stack_check();
		equator::assert!(stack.can_hold(req.caller_backed(plan.width)));
		colmat_base::workspace::reserve_workspace(&mut par, &req);
		let (region, _) =
			take_region(stack, req.caller_backed_bytes(plan.width));
		MemStack::new(region)
	});
	run_recursive_prechecked(
		backend, plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
		stack,
	)
}

/// [`run_recursive`] without its stack check, for [`Backend::gemmt_run_prechecked`]: the
/// caller has checked that `stack` (when given) holds [`recursive_scratch`] caller-backed at
/// the plan's width, or a bound on it (#83, proposed in this trial). With `debug_assertions`
/// that is checked, before `dst` is written.
///
/// # Panics
///
/// When `stack` cannot hold that: with `debug_assertions` before `dst` is written, otherwise
/// inside the recursion, possibly after parts of `dst` are written.
#[allow(clippy::too_many_arguments)]
pub fn run_recursive_prechecked<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &RecursivePlan,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par<'_>,
	stack: Option<&mut MemStack>,
) {
	let GemmtCall { n, k, strict } = plan.call;
	debug_assert!(stack.as_ref().is_none_or(|stack| {
		stack.can_hold(
			recursive_scratch(backend, plan).caller_backed(plan.width),
		)
	}));
	if n == 0 || k == 0 {
		// the driver handles both; a backend called directly does the same
		if accum == Accum::Replace && k == 0 {
			fill_lower(dst, strict);
		}
		return;
	}
	let op = Op {
		backend,
		accum,
		strict,
		conj_lhs,
		conj_rhs,
		alpha,
	};
	triangle(&op, dst, lhs, rhs, par, stack)
}

/// What every triangle and block of one recursion shares.
struct Op<'a, T, B> {
	backend: &'a B,
	accum: Accum,
	strict: bool,
	conj_lhs: Conj,
	conj_rhs: Conj,
	alpha: &'a T,
}

/// `dst ← [dst +] α·op(lhs)·op(rhs)` on the whole of `dst`, through the driver.
fn block<T: ComplexField, B: Backend<T>>(
	op: &Op<'_, T, B>,
	dst: MatMut<'_, T, usize, usize>,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	rhs: MatRef<'_, T, usize, usize>,
	par: Par<'_>,
	stack: Option<&mut MemStack>,
) {
	let alpha = T::copy_impl(op.alpha);
	match stack {
		// the recursion's entry checked the stack for every product (#83)
		Some(stack) => matmul_prechecked(
			op.backend,
			dst,
			accum,
			lhs,
			op.conj_lhs,
			rhs,
			op.conj_rhs,
			&alpha,
			par,
			stack,
		),
		None => matmul_with_conj(
			op.backend,
			dst,
			accum,
			lhs,
			op.conj_lhs,
			rhs,
			op.conj_rhs,
			alpha,
			par,
		),
	}
}

/// One triangle of the recursion: `dst` is `n x n`, `lhs` is `n x k`, `rhs` is `k x n`.
fn triangle<T: ComplexField, B: Backend<T>>(
	op: &Op<'_, T, B>,
	dst: MatMut<'_, T, usize, usize>,
	lhs: MatRef<'_, T, usize, usize>,
	rhs: MatRef<'_, T, usize, usize>,
	par: Par<'_>,
	stack: Option<&mut MemStack>,
) {
	let (n, k) = (dst.nrows(), lhs.ncols());
	let par = if join_pays::<T>(par.shape(), n, k) {
		par
	} else {
		Par::Seq
	};
	if n <= BASE {
		let mut buf: [T; BASE * BASE] = core::array::from_fn(|_| zero());
		let mut tmp =
			MatMut::from_column_major_slice_mut(&mut buf[..n * n], n, n);
		block(op, tmp.rb_mut(), Accum::Replace, lhs, rhs, par, stack);
		accum_lower(dst, tmp.rb(), op.strict, op.accum);
		return;
	}
	let bs = n / 2;
	let (dst_tl, _, dst_bl, dst_br) = dst.split_at_mut(bs, bs);
	let (lhs_top, lhs_bot) = lhs.split_at_row(bs);
	let (rhs_left, rhs_right) = rhs.split_at_col(bs);
	join_with_stack(
		par,
		stack,
		|p| matmul_needs(op.backend, n - bs, bs, k, p),
		|par, stack| block(op, dst_bl, op.accum, lhs_bot, rhs_left, par, stack),
		|par, stack| {
			join_with_stack(
				par,
				stack,
				|p| triangle_scratch(op.backend, bs, k, p),
				|par, stack| {
					triangle(op, dst_tl, lhs_top, rhs_left, par, stack)
				},
				|par, stack| {
					triangle(op, dst_br, lhs_bot, rhs_right, par, stack)
				},
			)
		},
	);
}

/// The lower triangle of `src` (without its diagonal when `strict`) written to `dst`
/// ([`Accum::Replace`]) or added to it ([`Accum::Add`]): colmat-rs's `accum_lower`.
fn accum_lower<T: ComplexField>(
	dst: MatMut<'_, T, usize, usize>,
	src: MatRef<'_, T, usize, usize>,
	strict: bool,
	accum: Accum,
) {
	let diag = if strict { Diag::Skip } else { Diag::Include };
	match accum {
		Accum::Add => zip!(dst, src)
			.for_each_triangular_lower(diag, |unzip!(dst, src)| {
				*dst = &*dst + src
			}),
		Accum::Replace => zip!(dst, src)
			.for_each_triangular_lower(diag, |unzip!(dst, src)| {
				*dst = T::copy_impl(src)
			}),
	}
}

/// Zeroes the lower triangle of `dst` (without the diagonal when `strict`): a product of depth
/// zero with [`Accum::Replace`].
fn fill_lower<T: ComplexField>(dst: MatMut<'_, T, usize, usize>, strict: bool) {
	let diag = if strict { Diag::Skip } else { Diag::Include };
	zip!(dst).for_each_triangular_lower(diag, |unzip!(dst)| *dst = zero());
}

// ---------------------------------------------------------------------------------------------
// The driver

#[track_caller]
fn precondition<N: Shape, K: Shape>(
	dst_nrows: N,
	dst_ncols: N,
	lhs_nrows: N,
	lhs_ncols: K,
	rhs_nrows: K,
	rhs_ncols: N,
) {
	equator::assert!(all(
		dst_nrows == dst_ncols,
		dst_nrows == lhs_nrows,
		dst_ncols == rhs_ncols,
		lhs_ncols == rhs_nrows,
	));
}

/// The scratch [`gemmt_with_scratch`] needs on `backend` for a triangle of order `n` and depth
/// `k` on `par`, with the diagonal or without it (`strict`): the backend's for its plan, in three
/// classes ([`ScratchReq`], #79), and nothing for an empty triangle or a depth of zero. The same
/// for an upper and a lower triangle. The stack of [`gemmt_with_scratch`] holds it caller-backed
/// on the degree of `par` ([`ScratchReq::caller_backed`]).
pub fn gemmt_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	strict: bool,
	par: ParShape,
) -> ScratchReq {
	gemmt_needs(backend, n, k, strict, par).0
}

/// [`gemmt_scratch`], and the width the call takes it at: its plan's.
fn gemmt_needs<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	strict: bool,
	par: ParShape,
) -> (ScratchReq, usize) {
	if n == 0 || k == 0 {
		return (ScratchReq::EMPTY, 1);
	}
	let plan = backend.gemmt_plan(GemmtCall::new(n, k, strict), par);
	(
		backend.gemmt_scratch(&plan),
		backend.gemmt_estimate(&plan).width,
	)
}

/// `dst ← α·op(lhs)·op(rhs)` (for [`Accum::Replace`]) or `dst ← dst + α·op(lhs)·op(rhs)` (for
/// [`Accum::Add`]) on the `triangle` of `dst` only, on `backend`, with all working memory taken
/// from `stack`. The entries of `dst` outside the triangle are neither read nor written, and
/// with `Replace` none is read.
///
/// `stack` must hold [`gemmt_scratch(backend, n, k, triangle.is_strict(), par.shape())`](gemmt_scratch)
/// on the caller-backed route at the degree of `par`
/// ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)); the call takes it at the width
/// of the backend's plan, which is at most that. The call allocates nothing else if the backend
/// keeps its contract. The rounding is that of
/// the matrix product ([`matmul_with_scratch`](crate::matmul::matmul_with_scratch), "Rounding on a team"): the same call at the same
/// width gives the same bits.
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree (`dst` is `n x n`, `lhs` is `n x k`,
/// `rhs` is `k x n`), or when `stack` cannot hold the scratch; both before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt_with_scratch<
	T: ComplexField,
	B: Backend<T>,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = N, Cols = K>,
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
	let (n, k) = (dst.nrows().unbound(), lhs.ncols().unbound());
	let (req, width) =
		gemmt_needs(backend, n, k, triangle.is_strict(), par.shape());
	crate::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(width)));
	gemmt_imp(
		backend,
		dst.as_dyn_mut().as_dyn_stride_mut(),
		triangle,
		accum,
		lhs.as_dyn().as_dyn_stride(),
		conj_lhs,
		rhs.as_dyn().as_dyn_stride(),
		conj_rhs,
		&alpha,
		par,
		Some(stack),
	);
}

/// [`gemmt_with_scratch`] with working memory the backend finds itself
/// ([`Backend::gemmt_run_alloc`]): it may allocate. Code that must not allocate calls
/// [`gemmt_with_scratch`] instead.
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt_with_conj<T: ComplexField, B: Backend<T>, N: Shape, K: Shape>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = T, Rows = N, Cols = K>,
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
	gemmt_imp(
		backend,
		dst.as_dyn_mut().as_dyn_stride_mut(),
		triangle,
		accum,
		lhs.as_dyn().as_dyn_stride(),
		conj_lhs,
		rhs.as_dyn().as_dyn_stride(),
		conj_rhs,
		&alpha,
		par,
		None,
	);
}

/// [`gemmt_with_conj`] for operands whose conjugation is in their type: `lhs` and `rhs` may be
/// views of `T` or of its conjugate (`.conjugate()`).
///
/// # Example
///
/// The lower triangle of `A·Aᴴ` (`herk`):
///
/// ```
/// use colmat_base::{Accum, Mat, Par, mat};
/// use colmat_primitives::GenericBackend;
/// use colmat_primitives::gemmt::{Triangle, gemmt};
/// let a = mat![[1.0, 2.0], [3.0, 4.0]];
/// let mut dst = mat![[0.0, -1.0], [0.0, 0.0]];
/// gemmt(&GenericBackend, &mut dst, Triangle::Lower, Accum::Replace, &a, a.adjoint(), 1.0, Par::Seq);
/// assert_eq!(dst, mat![[5.0, -1.0], [11.0, 25.0]]);
/// ```
///
/// # Panics
///
/// When `dst` is not square or the shapes do not agree, before `dst` is written.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn gemmt<
	T: ComplexField,
	B: Backend<T>,
	LhsT: Conjugate<Canonical = T>,
	RhsT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	dst: impl AsMatMut<T = T, Rows = N, Cols = N>,
	triangle: Triangle,
	accum: Accum,
	lhs: impl AsMatRef<T = LhsT, Rows = N, Cols = K>,
	rhs: impl AsMatRef<T = RhsT, Rows = K, Cols = N>,
	alpha: T,
	par: Par,
) {
	let lhs = lhs.as_mat_ref();
	let rhs = rhs.as_mat_ref();
	gemmt_with_conj(
		backend,
		dst,
		triangle,
		accum,
		lhs.canonical(),
		const { Conj::get::<LhsT>() },
		rhs.canonical(),
		const { Conj::get::<RhsT>() },
		alpha,
		par,
	)
}

/// The driver: shapes agree; `Some(stack)` holds [`gemmt_scratch`].
#[allow(clippy::too_many_arguments)]
fn gemmt_imp<T: ComplexField, B: Backend<T>>(
	backend: &B,
	dst: MatMut<'_, T, usize, usize>,
	triangle: Triangle,
	accum: Accum,
	lhs: MatRef<'_, T, usize, usize>,
	conj_lhs: Conj,
	rhs: MatRef<'_, T, usize, usize>,
	conj_rhs: Conj,
	alpha: &T,
	par: Par,
	stack: Option<&mut MemStack>,
) {
	// the upper triangle of `dst` is the lower triangle of `dstᵀ = op(rhs)ᵀ·op(lhs)ᵀ`
	let (dst, lhs, conj_lhs, rhs, conj_rhs) = if triangle.is_lower() {
		(dst, lhs, conj_lhs, rhs, conj_rhs)
	} else {
		(
			dst.transpose_mut(),
			rhs.transpose(),
			conj_rhs,
			lhs.transpose(),
			conj_lhs,
		)
	};
	let strict = triangle.is_strict();
	let (n, k) = (dst.nrows(), lhs.ncols());
	if n == 0 {
		return;
	}
	if k == 0 {
		if accum == Accum::Replace {
			fill_lower(dst, strict);
		}
		return;
	}
	let plan = backend.gemmt_plan(GemmtCall::new(n, k, strict), par.shape());
	match stack {
		Some(stack) => backend.gemmt_run(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par, stack,
		),
		None => backend.gemmt_run_alloc(
			&plan, dst, accum, lhs, conj_lhs, rhs, conj_rhs, alpha, par,
		),
	}
}
