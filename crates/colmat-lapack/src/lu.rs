//! The LU factorization with partial pivoting `P·A = L·U` (#88; #54 stage 3), and the solve with
//! its factor, on any backend.
//!
//! # The factorization
//!
//! [`lu_in_place`] factors an `m x n` column-major `a` (row stride 1) in place, with the contract
//! of the backend's leaf ([`colmat_primitives::lu`]) at every column:
//!
//! - **The pivot** of a column is the first row with the largest `abs1 = |re| + |im|` among the
//!   candidates, never a NaN; when every candidate is zero or NaN, it is the diagonal row.
//! - **An exactly zero pivot** leaves its column unscaled: the factor is singular, which is not
//!   an error. Like colmat-rs's, the factorization returns no error.
//! - **On return:** `a` holds the unit lower triangular (trapezoidal) `L` below its diagonal and
//!   `U` on and above it, and `perm` the row permutation `P`: row `i` of `P·A` is row `perm[i]`
//!   of `A`. [`LuInfo::transposition_count`] is the number of row transpositions that were not
//!   the identity, so `det(P)` is `(-1)^transposition_count`.
//!
//! Only a column-major `a` is taken (the maintainer on #88, as for the Cholesky driver on #75):
//! a row-major or strided `a` would need the copy that belongs with the owned factor of the
//! facade. Rank truncation (colmat-rs's `max_rank`, `abs_tol`, `rel_tol`) is left for a later
//! issue (the maintainer on #88), so [`LuInfo`] holds the transposition count only.
//!
//! A caller that factors many matrices of one shape, column stride and parallelism can build
//! the [`LuPlan`] once and pass it to [`lu_in_place_with_plan`], which skips the plan and its scratch bound
//! at every call and gives the bits of [`lu_in_place`] (#83, step 3 (c), proposed in this trial).
//!
//! It is colmat-rs's recursion (`lu_in_place_recursion_imp`), over the first `min(m, n)` columns:
//!
//! - **A leaf**, a node of at most [`leaf_width`] columns (8 for `f64` and `c64`, 16 otherwise),
//!   is factored by the backend's leaf ([`Backend::lu_leaf_run`]) on the calling thread. It swaps
//!   its pivots' rows across every column of the view it is given.
//! - **A larger node** splits at `left_width(n)` (half, rounded up to a multiple of 16, or of
//!   the next power of two below it):
//!   1. the left half is factored by the same recursion; it sees only its own columns;
//!   2. **the trailing update** of the right half, one region at the width
//!      `trailing_update_width` chooses: the right half is cut into
//!      `min(width, max(1, cols / 2))` column chunks, and each member applies the left half's
//!      row swaps to its chunk ([`Backend::swap_rows_run`]) and solves its top rows with the unit
//!      lower `A00` ([`trsm_prechecked`]), both on `Par::Seq`; then `A11 ← A11 - A10·A01`
//!      ([`matmul_prechecked`]) on the region's team;
//!   3. **the look-ahead**: on a region of at least 4 members, when the right child's first
//!      panel (at most 64 columns) passes `lookahead_pays`, the product is split. The panel's
//!      columns are updated first; then the leader factors the panel alone while the other
//!      members update the far columns, and the right child skips the panel's columns;
//!   4. the right half is factored by the same recursion, on the rows below the left half;
//!   5. **the swap stage**: the node's row swaps reach the columns left and right of it
//!      ([`Backend::swap_rows_run`]), at the width `swap_stage_width` chooses.
//! - **After the recursion,** `perm` is built from the transpositions and `perm_inv` from
//!   `perm`. For a wide `a` (`m < n`), `U[:, m..]` is one unit lower solve on the team.
//!
//! The leaf widths, `left_width`, the chunk floor and the look-ahead constants are constants of
//! this driver (`kernel-selection.md` §11.11). The two region widths are colmat-rs's formulas on
//! `colmat-base`'s rates (`Rates::gemm_mac`, `Rates::lu_swap`), with the same sections (the
//! maintainer on #88 and on #78).
//!
//! **Rounding.** The same call on the same team width gives the same bits. Across team widths
//! the factor may round differently: the look-ahead splits one product into two, which need not
//! round as the single one (colmat-rs states that it changes the bits on aarch64), and a
//! product on a team may round differently from one on `Par::Seq`
//! ([`matmul_with_scratch`](colmat_primitives::matmul::matmul_with_scratch), "Rounding on a team").
//!
//! # The solve
//!
//! [`lu_solve_in_place`] solves `A·X = B` in place with the factor: the rows of `B` are permuted
//! by `P`, then `L·Y = P·B` and `U·X = Y`, two calls of the backend's `trsm` (colmat-rs
//! `solve_in_place_with_conj`, without its conjugation).
//!
//! # Scratch
//!
//! The scratch of a call is, in three classes ([`ScratchReq`], #79), the transpositions
//! (`min(m, n)` `usize`, `shared`), and the largest scratch of the steps of the recursion, which
//! run one after the other. Steps that run at the same time get a region each, as children do in
//! #87:
//!
//! - the chunks of a trailing update: one region per part of the region's team, each holding a
//!   chunk's `swap_rows` and `trsm` on `Par::Seq`;
//! - the look-ahead: the panel's recursion on `Par::Seq` beside the far product on the other
//!   members.
//!
//! The widths are decided from the shape of the `Par` alone ([`ParShape::pays`]), so the query
//! sizes the regions the run takes.
//!
//! # Provenance
//!
//! Ported from colmat-rs `faer/src/linalg/lu/partial_pivoting/factor.rs` (lines 318-328 and
//! 336-412, 516-623, 622-857, 941-998, 1055-1174) and `solve.rs` (`solve_in_place_with_conj`)
//! at `45a5be2` (MIT, faer's notice in `LICENSE-faer`). Changed in this trial:
//!
//! - the leaf, the row swaps, the solves and the products are the backend's primitives (#60);
//!   the swap stage is one `swap_rows` call per side, which splits the columns itself;
//! - only a column-major `a` is taken (the maintainer on #88); colmat-rs's in-place row-major
//!   path and its whole-matrix copy (`takes_the_copy`) are not ported;
//! - rank truncation is not ported (the maintainer on #88);
//! - the transpositions are `usize` inside the driver (the maintainer on #78), and converted to
//!   `I` for `perm`;
//! - the region widths are decided from `Par`'s shape rather than its team token, with the same
//!   test (`ParShape::pays`, the widest width that pays), so that the query sees them;
//! - the leaf widths are chosen by the size of the real type (8 bytes: `f64`, `c64`) where
//!   colmat-rs tests for its native `f64` and `c64`; the two agree on this repository's scalars;
//! - the look-ahead's test-only probe (`LookaheadProbe`) is a field of [`LuParams`], hidden
//!   from the documentation.

use colmat_base::Index;
use colmat_base::mat::{MatMut, MatRef};
use colmat_base::perm::{
	PermRef, permute_rows_in_place, permute_rows_in_place_scratch,
};
use colmat_base::utils::cost::{max_region_width, rate, serial_time};
use colmat_base::utils::thread::{
	Producer, for_each_scratch_bytes, for_each_with_scratch, join_sized,
	with_width,
};
use colmat_base::workspace::{ScratchReq, carve, region_bytes, take_region};
use colmat_base::{Accum, Conj, Par, ParShape};
use colmat_primitives::backend::{Backend, LuLeafCall, SwapRowsCall, TrsmCall};
use colmat_primitives::matmul::{
	matmul_prechecked, matmul_scratch, matmul_scratch_bound,
};
use colmat_primitives::trsm::{
	Triangular, trsm_prechecked, trsm_scratch, trsm_with_scratch,
};
use colmat_traits::math_utils::*;
use colmat_traits::{ComplexField, SignedIndex};
use core::num::NonZeroUsize;
use core::time::Duration;
use dyn_stack::{MemStack, StackReq};
use reborrow::*;

/// What a factorization reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LuInfo {
	/// The number of row transpositions that were not the identity: `det(P)` is
	/// `(-1)^transposition_count` (colmat-rs's `PartialPivLuInfo::transposition_count`).
	pub transposition_count: usize,
}

/// The widest node the backend's leaf factors: 8 when the real type is 8 bytes (`f64`, `c64`;
/// colmat-rs's `F64_RECURSION_THRESHOLD` and `C64_RECURSION_THRESHOLD`, with their
/// measurements in `factor.rs`), 16 otherwise.
///
/// With the `tuning` feature (#101), `COLMAT_LU_LEAF` overrides this width; when unset, the
/// default above applies unchanged.
pub fn leaf_width<T: ComplexField>() -> usize {
	let default = if core::mem::size_of::<T::Real>() == 8 {
		8
	} else {
		16
	};
	#[cfg(feature = "tuning")]
	{
		colmat_primitives::tuning::current()
			.lu_leaf_width
			.map_or(default, NonZeroUsize::get)
	}
	#[cfg(not(feature = "tuning"))]
	default
}

/// Effective widest look-ahead panel (`LOOKAHEAD_PANEL`, or `COLMAT_LU_LOOKAHEAD_PANEL` under
/// `tuning`; `0` disables look-ahead).
#[inline]
fn lookahead_panel_limit() -> usize {
	#[cfg(feature = "tuning")]
	{
		colmat_primitives::tuning::current()
			.lu_lookahead_panel
			.unwrap_or(LOOKAHEAD_PANEL)
	}
	#[cfg(not(feature = "tuning"))]
	LOOKAHEAD_PANEL
}

/// Effective minimum team width for look-ahead (`LOOKAHEAD_MIN_WIDTH`, or
/// `COLMAT_LU_LOOKAHEAD_MIN_WIDTH` under `tuning`).
#[inline]
fn lookahead_min_width() -> usize {
	#[cfg(feature = "tuning")]
	{
		colmat_primitives::tuning::current()
			.lu_lookahead_min_width
			.map_or(LOOKAHEAD_MIN_WIDTH, NonZeroUsize::get)
	}
	#[cfg(not(feature = "tuning"))]
	LOOKAHEAD_MIN_WIDTH
}

/// Sections of the trailing update of one level: the swaps with the solve, then the product.
const TRAILING_UPDATE_SECTIONS: u32 = 2;
/// Fewest columns of the right half one member swaps and solves in a trailing update: a
/// one-column solve and product take the matrix-vector route, which rounds differently
/// (colmat-rs#191).
const MIN_CHUNK_COLS: usize = 2;
/// Sections of the swap stage when both sides hold columns (no node of this recursion has both).
const SWAP_STAGE_SECTIONS: u32 = 4;
/// Sections of the swap stage when one side holds every column.
const SWAP_ONE_SIDE_SECTIONS: u32 = 1;
/// Widest panel the look-ahead factors on the leader (colmat-rs's measurements in `factor.rs`).
const LOOKAHEAD_PANEL: usize = 64;
/// Narrowest region on which a level looks ahead.
const LOOKAHEAD_MIN_WIDTH: usize = 4;
/// Cost of a multiply-add of the panel factorization, in multiply-adds of the product.
const LOOKAHEAD_PANEL_COST: usize = 2;

/// The look-ahead switch of one call, for the tests: not part of the interface.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LuParams {
	/// Takes the no-look-ahead branch at every level.
	pub lookahead_off: bool,
	/// Counts the levels of this call that looked ahead.
	#[cfg(feature = "std")]
	pub lookahead_ran: Option<&'static core::sync::atomic::AtomicUsize>,
}

/// Width of a node's left half: half of it, rounded up to a multiple of 16 (of the next power of
/// two below 32).
#[inline]
fn left_width(n: usize) -> usize {
	let half = n / 2;
	let pow = Ord::min(16, half.next_power_of_two());
	half.next_multiple_of(pow)
}

/// The widest width up to `max` and the degree of `par` at which a region of serial time
/// `estimate` with `sections` sections pays (`ParShape::pays`); 1 when none does.
fn widest(
	par: ParShape,
	estimate: Duration,
	sections: u32,
	max: usize,
) -> usize {
	let top = par.degree().min(max);
	if top < 2 {
		return 1;
	}
	(2..=top)
		.rev()
		.find(|&w| par.pays(estimate, sections, NonZeroUsize::new(w).unwrap()))
		.unwrap_or(1)
}

/// The width of the trailing update of a level: `b` row swaps over `cols` columns, a `b x cols`
/// unit lower solve and a `rows x cols x b` product (colmat-rs `trailing_update_width`, its
/// `Derived` threshold).
fn trailing_update_width<T: ComplexField>(
	par: ParShape,
	rows: usize,
	cols: usize,
	b: usize,
) -> usize {
	let macs =
		cols.saturating_mul(b.saturating_mul(b) / 2 + rows.saturating_mul(b));
	widest(
		par,
		serial_time(macs, rate::gemm_mac().of::<T>())
			+ serial_time(b.saturating_mul(cols), rate::lu_swap().of::<T>()),
		TRAILING_UPDATE_SECTIONS,
		max_region_width(par.degree()),
	)
}

/// The width of the swap stage: `n` row swaps over `cols` columns (colmat-rs
/// `swap_stage_width`, its `Derived` threshold).
fn swap_stage_width<T: ComplexField>(
	par: ParShape,
	n: usize,
	cols: usize,
	one_side: bool,
) -> usize {
	widest(
		par,
		serial_time(n.saturating_mul(cols), rate::lu_swap().of::<T>()),
		if one_side {
			SWAP_ONE_SIDE_SECTIONS
		} else {
			SWAP_STAGE_SECTIONS
		},
		max_region_width(par.degree()),
	)
}

/// Whether a level of `p` participants gains by looking ahead (colmat-rs `lookahead_pays`).
fn lookahead_pays(
	rows: usize,
	panel: usize,
	far_cols: usize,
	b: usize,
	p: usize,
) -> bool {
	let panel_macs = rows.saturating_mul(panel).saturating_mul(panel) / 2;
	let far_macs = rows.saturating_mul(far_cols).saturating_mul(b);
	LOOKAHEAD_PANEL_COST
		.saturating_mul(panel_macs)
		.saturating_mul(p.saturating_mul(p.saturating_sub(1)))
		> far_macs
}

/// The first panel of a right child of `right` columns: the first node of its leftmost chain
/// that is at most `max_panel` columns or a leaf; 0 when there is none short of the
/// whole child (colmat-rs `lookahead_panel`).
fn lookahead_panel(right: usize, leaf: usize, max_panel: usize) -> usize {
	if max_panel == 0 || right <= max_panel || right <= leaf {
		return 0;
	}
	let mut w = right;
	while w > max_panel && w > leaf {
		let b = left_width(w);
		if b == 0 || b >= w {
			return 0;
		}
		w = b;
	}
	w
}

/// The panel a level looks ahead to on a region of shape `here`, or 0 when it does not.
#[allow(clippy::too_many_arguments)]
fn lookahead(
	here: ParShape,
	rows: usize,
	cols: usize,
	b: usize,
	leaf: usize,
	max_panel: usize,
	min_width: usize,
	params: &LuParams,
) -> usize {
	let panel = lookahead_panel(cols, leaf, max_panel);
	let p = here.degree();
	if panel == 0
		|| params.lookahead_off
		|| p < min_width
		|| !lookahead_pays(rows, panel, cols - panel, b, p)
	{
		0
	} else {
		panel
	}
}

/// What every node of one factorization shares.
struct Lu<'a, B> {
	backend: &'a B,
	leaf: usize,
	lookahead_panel: usize,
	lookahead_min_width: usize,
	params: LuParams,
}

// ---------------------------------------------------------------------------------------------
// The scratch

/// The plan of [`lu_in_place`]: the shape and column stride of `a`, the parallelism, the
/// driver constants (`leaf`, look-ahead limits), and the scratch the factorization takes.
/// `Copy`, and cheap to make: the scratch is a bound computed from a few plans at the largest
/// shapes the recursion runs, not a walk of the recursion (#83).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuPlan {
	nrows: usize,
	ncols: usize,
	col_stride: isize,
	par: ParShape,
	leaf: usize,
	lookahead_panel: usize,
	lookahead_min_width: usize,
	/// Whether the recursion may look ahead: off only for the test switch of [`LuParams`].
	lookahead: bool,
	#[cfg(feature = "tuning")]
	tuning: colmat_primitives::tuning::TuningConfig,
	scratch: ScratchReq,
}

impl LuPlan {
	/// The plan of [`lu_in_place`] for an `nrows x ncols` column-major `a` of column stride
	/// `col_stride` on a `Par` of shape `par`, on `backend`.
	pub fn new<T: ComplexField, B: Backend<T>>(
		backend: &B,
		nrows: usize,
		ncols: usize,
		col_stride: isize,
		par: ParShape,
	) -> Self {
		Self::new_with::<T, B>(
			backend,
			nrows,
			ncols,
			col_stride,
			par,
			&LuParams::default(),
		)
	}

	/// [`LuPlan::new`] for [`lu_in_place_with`] with `params`. Not part of the interface.
	#[doc(hidden)]
	pub fn new_with<T: ComplexField, B: Backend<T>>(
		backend: &B,
		nrows: usize,
		ncols: usize,
		col_stride: isize,
		par: ParShape,
		params: &LuParams,
	) -> Self {
		colmat_primitives::probe_hooks::note_driver_plan();
		let size = Ord::min(nrows, ncols);
		let leaf = leaf_width::<T>();
		let lookahead_panel = lookahead_panel_limit();
		let lookahead_min_width = lookahead_min_width();
		let scratch = ScratchReq::shared(StackReq::new::<usize>(size)).and(
			recursion_bound::<T, B>(
				backend,
				nrows,
				ncols,
				col_stride,
				par,
				!params.lookahead_off,
				leaf,
				lookahead_panel,
				lookahead_min_width,
			),
		);
		Self {
			nrows,
			ncols,
			col_stride,
			par,
			leaf,
			lookahead_panel,
			lookahead_min_width,
			lookahead: !params.lookahead_off,
			#[cfg(feature = "tuning")]
			tuning: colmat_primitives::tuning::current(),
			scratch,
		}
	}

	/// The scratch of the factorization, in three classes: [`lu_in_place`] takes it
	/// caller-backed on the degree of the plan's `par`.
	#[inline]
	pub fn scratch(&self) -> ScratchReq {
		self.scratch
	}

	/// The number of rows the plan is for.
	#[inline]
	pub fn nrows(&self) -> usize {
		self.nrows
	}

	/// The number of columns the plan is for.
	#[inline]
	pub fn ncols(&self) -> usize {
		self.ncols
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

	/// The leaf width of the recursion.
	#[inline]
	pub fn leaf_width(&self) -> usize {
		self.leaf
	}

	/// The maximum look-ahead panel width (`0` when look-ahead is disabled).
	#[inline]
	pub fn lookahead_panel(&self) -> usize {
		self.lookahead_panel
	}

	/// The minimum team width at which look-ahead may run.
	#[inline]
	pub fn lookahead_min_width(&self) -> usize {
		self.lookahead_min_width
	}
}

/// A bound on the scratch of the recursion of an `m x ncols` factorization on `par`, and of the
/// solve of a wide matrix's right part, without the transpositions in front. Every step of the
/// recursion is at most this shape, on `par` or a narrowing of it, and the backend's scratch is
/// monotone in both ([`Backend::trsm_scratch`]), so plans at the largest shapes stand for all:
///
/// - the leaves: at most `m` rows and `min(size, leaf)` columns, column-major;
/// - the row swaps: at most `m` rows, `ncols` columns and `size` swaps;
/// - the unit lower solves (each chunk of a trailing update, and the wide part): at most `size`
///   of order and `ncols` right-hand sides, contiguous rows;
/// - the products of the trailing updates: at most `m x ncols x size`;
/// - on a team, the chunks of a trailing update side by side, each a region of one participant
///   (at most `min(degree, ncols / MIN_CHUNK_COLS)` of them);
/// - on a team of at least `LOOKAHEAD_MIN_WIDTH` with look-ahead on, the look-ahead panel's own
///   factorization (at most `LOOKAHEAD_PANEL` columns, on one thread) in front of a product.
#[allow(clippy::too_many_arguments)]
fn recursion_bound<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	ncols: usize,
	cs: isize,
	par: ParShape,
	lookahead: bool,
	leaf: usize,
	lookahead_panel: usize,
	lookahead_min_width: usize,
) -> ScratchReq {
	let size = Ord::min(m, ncols);
	if size == 0 {
		return ScratchReq::EMPTY;
	}
	let w = Ord::min(size, leaf);
	let mut req = backend.lu_leaf_scratch(
		&backend
			.lu_leaf_plan(LuLeafCall::new(m, w, 0, w, 1, cs), ParShape::Seq),
	);
	if size == ncols && size <= leaf {
		return req;
	}
	let solve = backend.trsm_scratch(
		&backend.trsm_plan(TrsmCall::new(size, ncols, true, 1, cs), par),
	);
	req = req.or(solve);
	if size <= leaf {
		return req;
	}
	let swap = backend.swap_rows_scratch(
		&backend.swap_rows_plan(SwapRowsCall::new(m, ncols, size, 1, cs), par),
	);
	let product = matmul_scratch_bound(backend, m, ncols, size, par);
	req = req.or(swap).or(product);
	let degree = par.degree();
	if degree >= 2 {
		// one chunk on one participant: its swaps and its solve on `Par::Seq`, which the
		// backend's scratch on `par` holds
		let chunk = swap.or(solve).caller_backed_bytes(1);
		let parts = Ord::min(degree, Ord::max(1, ncols / MIN_CHUNK_COLS));
		req = req.or(ScratchReq::shared(StackReq::new::<u8>(
			chunk.saturating_mul(parts),
		)));
	}
	if lookahead && lookahead_panel > 0 && degree >= lookahead_min_width {
		let max_panel = Ord::max(lookahead_panel, leaf);
		let panel = recursion_bound::<T, B>(
			backend,
			m,
			Ord::min(ncols, max_panel),
			cs,
			ParShape::Seq,
			false,
			leaf,
			lookahead_panel,
			lookahead_min_width,
		)
		.caller_backed_bytes(1);
		req =
			req.or(ScratchReq::shared(StackReq::new::<u8>(panel)).and(product));
	}
	req
}

/// The scratch of [`lu_in_place`] for an `nrows x ncols` column-major `a` of column stride
/// `col_stride` on a `Par` of shape `par`, on `backend`, in three classes ([`ScratchReq`], #79):
/// [`LuPlan::scratch`]. The stack of [`lu_in_place`] holds it caller-backed on the degree of
/// `par` ([`ScratchReq::caller_backed`]).
pub fn lu_in_place_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	nrows: usize,
	ncols: usize,
	col_stride: isize,
	par: ParShape,
) -> ScratchReq {
	LuPlan::new::<T, B>(backend, nrows, ncols, col_stride, par).scratch()
}

/// [`lu_in_place_scratch`] for [`lu_in_place_with`] with `params`. Not part of the interface.
#[doc(hidden)]
pub fn lu_in_place_scratch_with<T: ComplexField, B: Backend<T>>(
	backend: &B,
	nrows: usize,
	ncols: usize,
	col_stride: isize,
	par: ParShape,
	params: &LuParams,
) -> ScratchReq {
	LuPlan::new_with::<T, B>(backend, nrows, ncols, col_stride, par, params)
		.scratch()
}

/// The scratch of [`lu_in_place_with`] by a walk of the whole recursion, every step's plan
/// built: what [`lu_in_place_scratch_with`] was before #83, the reference its bound is tested
/// against. Not part of the interface.
#[doc(hidden)]
pub fn lu_in_place_scratch_walk<T: ComplexField, B: Backend<T>>(
	backend: &B,
	nrows: usize,
	ncols: usize,
	col_stride: isize,
	par: ParShape,
	params: &LuParams,
) -> ScratchReq {
	let size = Ord::min(nrows, ncols);
	let lu = Lu {
		backend,
		leaf: leaf_width::<T>(),
		lookahead_panel: lookahead_panel_limit(),
		lookahead_min_width: lookahead_min_width(),
		params: *params,
	};
	let recursion =
		node_scratch::<T, B>(&lu, nrows, ncols, 0, size, col_stride, par, 0);
	let wide = if size < ncols {
		trsm_scratch(
			backend,
			Triangular::UnitLower,
			size,
			ncols - size,
			(1, col_stride),
			par,
		)
	} else {
		ScratchReq::EMPTY
	};
	ScratchReq::shared(StackReq::new::<usize>(size)).and(recursion.or(wide))
}

/// The scratch of one node: columns `start..end` of an `m x ncols` view of column stride `cs`.
#[allow(clippy::too_many_arguments)]
fn node_scratch<T: ComplexField, B: Backend<T>>(
	lu: &Lu<'_, B>,
	m: usize,
	ncols: usize,
	start: usize,
	end: usize,
	cs: isize,
	par: ParShape,
	done: usize,
) -> ScratchReq {
	let n = end - start;
	if done == n {
		return ScratchReq::EMPTY;
	}
	if n <= lu.leaf {
		let plan = lu.backend.lu_leaf_plan(
			LuLeafCall::new(m, ncols, start, end, 1, cs),
			ParShape::Seq,
		);
		return lu.backend.lu_leaf_scratch(&plan);
	}
	let bs = left_width(n);
	let (rows1, cols1) = (m - bs, n - bs);
	let mut req = node_scratch::<T, B>(lu, m, bs, 0, bs, cs, par, done);
	let here = par.narrowed(trailing_update_width::<T>(par, rows1, cols1, bs));
	let panel = lookahead(
		here,
		rows1,
		cols1,
		bs,
		lu.leaf,
		lu.lookahead_panel,
		lu.lookahead_min_width,
		&lu.params,
	);
	req = req.or(trailing_scratch::<T, B>(
		lu, m, rows1, cols1, bs, cs, here, panel,
	));
	req = req.or(node_scratch::<T, B>(lu, rows1, n, bs, n, cs, par, panel));
	let swap = par.narrowed(swap_stage_width::<T>(
		par,
		n,
		ncols - n,
		start == 0 || end == ncols,
	));
	req.or(swap_scratch(lu.backend, m, start, n, cs, swap))
		.or(swap_scratch(lu.backend, m, ncols - end, n, cs, swap))
}

/// The scratch of `len` row swaps over an `m x cols` view of column stride `cs`.
fn swap_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	cols: usize,
	len: usize,
	cs: isize,
	par: ParShape,
) -> ScratchReq {
	if cols == 0 {
		return ScratchReq::EMPTY;
	}
	let plan =
		backend.swap_rows_plan(SwapRowsCall::new(m, cols, len, 1, cs), par);
	backend.swap_rows_scratch(&plan)
}

/// The scratch of one chunk of a trailing update, on `Par::Seq`: the `b` swaps over its `m x
/// cols` columns, then the `b x cols` unit lower solve.
fn chunk_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	cols: usize,
	b: usize,
	cs: isize,
) -> ScratchReq {
	swap_scratch(backend, m, cols, b, cs, ParShape::Seq).or(trsm_scratch(
		backend,
		Triangular::UnitLower,
		b,
		cols,
		(1, cs),
		ParShape::Seq,
	))
}

/// The bytes of the region of one chunk: the largest of the two chunk widths of a split of
/// `cols` columns in `k`, caller-backed on one participant.
fn chunk_bytes<T: ComplexField, B: Backend<T>>(
	backend: &B,
	m: usize,
	cols: usize,
	k: usize,
	b: usize,
	cs: isize,
) -> usize {
	[cols / k, cols.div_ceil(k)]
		.into_iter()
		.map(|c| chunk_scratch(backend, m, c, b, cs).caller_backed_bytes(1))
		.max()
		.unwrap_or(0)
}

/// The number of chunks of a trailing update of `cols` columns on `p` participants.
fn chunks(p: usize, cols: usize) -> usize {
	Ord::min(p, Ord::max(1, cols / MIN_CHUNK_COLS))
}

/// The scratch of the trailing update of a level on the region `here`.
#[allow(clippy::too_many_arguments)]
fn trailing_scratch<T: ComplexField, B: Backend<T>>(
	lu: &Lu<'_, B>,
	m: usize,
	rows1: usize,
	cols1: usize,
	b: usize,
	cs: isize,
	here: ParShape,
	panel: usize,
) -> ScratchReq {
	let p = here.degree();
	let solve = if p < 2 {
		chunk_scratch(lu.backend, m, cols1, b, cs)
	} else {
		let k = chunks(p, cols1);
		let part = chunk_bytes(lu.backend, m, cols1, k, b, cs);
		ScratchReq::shared(StackReq::new::<u8>(for_each_scratch_bytes::<
			ColParts<'_, T>,
		>(p, k, k, |_| part)))
	};
	if panel == 0 {
		return solve.or(matmul_scratch(lu.backend, rows1, cols1, b, here));
	}
	let panel_bytes =
		node_scratch::<T, B>(lu, rows1, panel, 0, panel, cs, ParShape::Seq, 0)
			.caller_backed_bytes(1);
	let far = matmul_scratch(
		lu.backend,
		rows1,
		cols1 - panel,
		b,
		here.narrowed(p - 1),
	);
	solve
		.or(matmul_scratch(lu.backend, rows1, panel, b, here))
		.or(ScratchReq::shared(StackReq::new::<u8>(panel_bytes)).and(far))
}

// ---------------------------------------------------------------------------------------------
// The factorization

/// Factors the `m x n` column-major `a` in place, `P·A = L·U` (see the [module
/// documentation](self)), on `backend` and the team of `par`, with all working memory taken from
/// `stack`, which holds [`lu_in_place_scratch`] of `a`'s shape and column stride caller-backed on
/// the degree of `par` ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)). `perm` and
/// `perm_inv` (`m` entries each) receive `P` and its inverse.
///
/// On a team with a workspace the products take their packing memory there when it fits, each
/// product decided by itself, and from `stack` otherwise (#79). The slots stay with the team: an
/// LU whose bound ([`lu_in_place_scratch`]) does not fit leaves the workspace **filled up to its
/// cap**, also when each of its products fits.
/// `Team::clear_workspace` gives the memory back, and `Team::set_workspace_limit` lowers the cap
/// ([`reserve_workspace`](colmat_base::workspace::reserve_workspace), "What stays after the call").
///
/// # Panics
///
/// When `a`'s row stride is not 1, `perm` or `perm_inv` does not hold `m` entries, `m` does not
/// fit `I`, `stack` cannot hold the scratch, or the workspace refuses its slots; before `a` is
/// written.
pub fn lu_in_place<'out, I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	perm: &'out mut [I],
	perm_inv: &'out mut [I],
	par: Par<'_>,
	stack: &mut MemStack,
) -> (LuInfo, PermRef<'out, I>) {
	lu_in_place_with(
		backend,
		a,
		perm,
		perm_inv,
		par,
		stack,
		&LuParams::default(),
	)
}

/// [`lu_in_place`] with the test switch of `params`. Not part of the interface.
#[doc(hidden)]
pub fn lu_in_place_with<'out, I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	perm: &'out mut [I],
	perm_inv: &'out mut [I],
	par: Par<'_>,
	stack: &mut MemStack,
	params: &LuParams,
) -> (LuInfo, PermRef<'out, I>) {
	let (m, n) = (a.nrows(), a.ncols());
	equator::assert!(all(
		a.row_stride() == 1,
		perm.len() == m,
		perm_inv.len() == m,
		m <= I::Signed::MAX.zx(),
	));
	let plan = LuPlan::new_with::<T, B>(
		backend,
		m,
		n,
		a.col_stride(),
		par.shape(),
		params,
	);
	run(backend, &plan, a, perm, perm_inv, par, stack, params)
}

/// [`lu_in_place`] on a plan the caller has built with [`LuPlan::new`]: for a caller that
/// factors many matrices of one shape, column stride and parallelism, the plan and its scratch
/// bound are made once instead of at every call (#83, step 3 (c), proposed in this trial). The
/// stack holds [`LuPlan::scratch`] caller-backed on the degree of `par`. The result is that of
/// [`lu_in_place`], bit for bit.
///
/// # Panics
///
/// When `a` is not of the plan's shape and column stride, its row stride is not 1, `par` is not
/// of the plan's shape, `perm` or `perm_inv` does not hold `m` entries, `m` does not fit `I`,
/// `stack` cannot hold the scratch, or (with `tuning`) the active tuning configuration differs
/// from the one the plan was built with; before `a` is written.
pub fn lu_in_place_with_plan<'out, I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &LuPlan,
	a: MatMut<'_, T, usize, usize>,
	perm: &'out mut [I],
	perm_inv: &'out mut [I],
	par: Par<'_>,
	stack: &mut MemStack,
) -> (LuInfo, PermRef<'out, I>) {
	let m = a.nrows();
	equator::assert!(all(
		m == plan.nrows,
		a.ncols() == plan.ncols,
		a.row_stride() == 1,
		a.col_stride() == plan.col_stride,
		par.shape() == plan.par,
		perm.len() == m,
		perm_inv.len() == m,
		m <= I::Signed::MAX.zx(),
	));
	let params = LuParams {
		lookahead_off: !plan.lookahead,
		..LuParams::default()
	};
	run(backend, plan, a, perm, perm_inv, par, stack, &params)
}

/// The factorization on a plan of `a`'s shape and column stride, of `par`'s shape and of
/// `params`, with `perm` and `perm_inv` checked by the caller; the stack is checked here.
#[allow(clippy::too_many_arguments)]
fn run<'out, I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &LuPlan,
	a: MatMut<'_, T, usize, usize>,
	perm: &'out mut [I],
	perm_inv: &'out mut [I],
	par: Par<'_>,
	stack: &mut MemStack,
	params: &LuParams,
) -> (LuInfo, PermRef<'out, I>) {
	#[cfg(feature = "tuning")]
	assert!(
		colmat_primitives::tuning::current() == plan.tuning,
		"the active tuning configuration differs from the one the LU plan was built with"
	);
	debug_assert!(plan.lookahead != params.lookahead_off);
	let (m, n) = (a.nrows(), a.ncols());
	let req = plan.scratch();
	// the bound holds what the recursion lays out (#83); the walk is the old query
	debug_assert!(req.holds(&lu_in_place_scratch_walk::<T, B>(
		backend,
		m,
		n,
		a.col_stride(),
		par.shape(),
		params,
	)));
	let width = par.degree().max(1);
	colmat_primitives::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(width)));
	#[cfg(feature = "trace-plans")]
	colmat_primitives::trace::note(
		colmat_primitives::trace::Primitive::Lu,
		plan,
	);
	let mut par = par;
	colmat_base::workspace::reserve_workspace(&mut par, &req);
	let (region, _) = take_region(stack, req.caller_backed_bytes(width));
	let stack = MemStack::new(region);
	let size = Ord::min(m, n);
	if size == 0 {
		for (i, (p, q)) in perm.iter_mut().zip(perm_inv.iter_mut()).enumerate()
		{
			*p = I::truncate(i);
			*q = I::truncate(i);
		}
		return (
			LuInfo {
				transposition_count: 0,
			},
			// SAFETY: the identity of `0..m`, its own inverse, `m <= I::Signed::MAX` (checked)
			unsafe { PermRef::new_unchecked(perm, perm_inv, m) },
		);
	}
	let (front, stack) =
		carve(stack, region_bytes(StackReq::new::<usize>(size)));
	let (mut trans, _) = front.make_with::<usize>(size, |_| 0);
	let trans: &mut [usize] = &mut trans;
	let lu = Lu {
		backend,
		leaf: plan.leaf,
		lookahead_panel: plan.lookahead_panel,
		lookahead_min_width: plan.lookahead_min_width,
		params: *params,
	};
	let mut a = a;
	let count = node(&lu, a.rb_mut(), 0, size, trans, par.reborrow(), 0, stack);
	for (i, p) in perm.iter_mut().enumerate() {
		*p = I::truncate(i);
	}
	for (j, &t) in trans.iter().enumerate() {
		perm.swap(j, j + t);
	}
	if size < n {
		// `U[:, m..]` of a wide matrix: one unit lower solve with `L[:m, :m]`
		let (left, right) = a.split_at_col_mut(size);
		trsm_prechecked(
			backend,
			left.rb().get(..size, ..),
			Triangular::UnitLower,
			Conj::No,
			right.get_mut(..size, ..),
			par,
			stack,
		);
	}
	for (i, &p) in perm.iter().enumerate() {
		perm_inv[p.zx()] = I::truncate(i);
	}
	(
		LuInfo {
			transposition_count: count,
		},
		// SAFETY: `perm` is the identity permuted by transpositions, so a permutation of `0..m`,
		// and `perm_inv` its inverse, both of length `m <= I::Signed::MAX` (checked above)
		unsafe { PermRef::new_unchecked(perm, perm_inv, m) },
	)
}

/// One node of the recursion: the columns `start..end` of `a` (`m x ncols`), with their
/// transpositions in `trans`; the first `done` columns were already factored by the look-ahead
/// of the level above. Returns the number of transpositions that are not the identity.
#[allow(clippy::too_many_arguments)]
fn node<T: ComplexField, B: Backend<T>>(
	lu: &Lu<'_, B>,
	a: MatMut<'_, T, usize, usize>,
	start: usize,
	end: usize,
	trans: &mut [usize],
	mut par: Par<'_>,
	done: usize,
	stack: &mut MemStack,
) -> usize {
	let (m, ncols) = (a.nrows(), a.ncols());
	let n = end - start;
	if done == n {
		return trans[..n].iter().filter(|&&t| t != 0).count();
	}
	let mut a = a;
	if n <= lu.leaf {
		let call = LuLeafCall::new(
			m,
			ncols,
			start,
			end,
			a.row_stride(),
			a.col_stride(),
		);
		let plan = lu.backend.lu_leaf_plan(call, ParShape::Seq);
		return lu.backend.lu_leaf_run(
			&plan,
			a,
			start,
			end,
			trans,
			Par::Seq,
			stack,
		);
	}
	let bs = left_width(n);
	debug_assert!(done <= bs);
	debug_assert!(n <= m);
	// the left half sees only its own columns: its swaps reach the right half in the trailing
	// update, and the columns left of this node in the swap stage
	let mut count = node(
		lu,
		a.rb_mut().get_mut(.., start..start + bs),
		0,
		bs,
		&mut trans[..bs],
		par.reborrow(),
		done,
		stack,
	);
	{
		let mut a = a.rb_mut().get_mut(.., start..end);
		let (a_l, a_r) = a.rb_mut().split_at_col_mut(bs);
		let (a00, a10) = a_l.rb().split_at_row(bs);
		let (left_trans, right_trans) = trans.split_at_mut(bs);
		let (rows1, cols1) = (a10.nrows(), a_r.ncols());
		let width = trailing_update_width::<T>(par.shape(), rows1, cols1, bs);
		let done_right = with_width(par.reborrow(), width, |here| {
			trailing_update(
				lu,
				a00,
				a10,
				a_r,
				left_trans,
				right_trans,
				here,
				stack,
			)
		});
		count += node(
			lu,
			a.rb_mut().get_mut(bs..m, ..),
			bs,
			n,
			right_trans,
			par.reborrow(),
			done_right,
			stack,
		);
	}
	// the swap stage: this node's swaps reach the columns outside it
	let trans = &trans[..n];
	let (a_left, a_right) = a.rb_mut().split_at_col_mut(start);
	let a_right = a_right.get_mut(.., n..ncols - start);
	let width = swap_stage_width::<T>(
		par.shape(),
		n,
		ncols - n,
		start == 0 || end == ncols,
	);
	with_width(par, width, |mut par| {
		for side in [a_left, a_right] {
			if side.ncols() > 0 {
				swap(lu.backend, side, trans, par.reborrow(), stack);
			}
		}
	});
	count
}

/// `trans` applied to the rows of `mat`, on `par`.
fn swap<T: ComplexField, B: Backend<T>>(
	backend: &B,
	mat: MatMut<'_, T, usize, usize>,
	trans: &[usize],
	par: Par<'_>,
	stack: &mut MemStack,
) {
	let call = SwapRowsCall::new(
		mat.nrows(),
		mat.ncols(),
		trans.len(),
		mat.row_stride(),
		mat.col_stride(),
	);
	let plan = backend.swap_rows_plan(call, par.shape());
	backend.swap_rows_run(&plan, mat, trans, par, stack);
}

/// The swaps of the left half on a chunk of the right half, then its top rows solved with the
/// unit lower `a00`, on `Par::Seq`.
fn swap_and_solve<T: ComplexField, B: Backend<T>>(
	backend: &B,
	a00: MatRef<'_, T, usize, usize>,
	chunk: MatMut<'_, T, usize, usize>,
	left_trans: &[usize],
	stack: &mut MemStack,
) {
	let mut chunk = chunk;
	let b = a00.nrows();
	swap(backend, chunk.rb_mut(), left_trans, Par::Seq, stack);
	trsm_prechecked(
		backend,
		a00,
		Triangular::UnitLower,
		Conj::No,
		chunk.get_mut(..b, ..),
		Par::Seq,
		stack,
	);
}

/// The trailing update of a level on the region `here`: the swaps and the solve of the right
/// half `a_r`, then `A11 ← A11 - A10·A01`, split by the look-ahead when it pays. Returns the
/// columns of the right child that the look-ahead factored.
#[allow(clippy::too_many_arguments)]
fn trailing_update<T: ComplexField, B: Backend<T>>(
	lu: &Lu<'_, B>,
	a00: MatRef<'_, T, usize, usize>,
	a10: MatRef<'_, T, usize, usize>,
	a_r: MatMut<'_, T, usize, usize>,
	left_trans: &[usize],
	right_trans: &mut [usize],
	mut here: Par<'_>,
	stack: &mut MemStack,
) -> usize {
	let backend = lu.backend;
	let mut a_r = a_r;
	let (m, cols1) = (a_r.nrows(), a_r.ncols());
	let b = a00.nrows();
	let rows1 = a10.nrows();
	let p = here.degree();
	if p < 2 {
		swap_and_solve(backend, a00, a_r.rb_mut(), left_trans, stack);
	} else {
		// one chunk per member at most, each at least `MIN_CHUNK_COLS` wide, in a region of its own
		let k = chunks(p, cols1);
		let cs = a_r.col_stride();
		let part = chunk_bytes(backend, m, cols1, k, b, cs);
		let total =
			for_each_scratch_bytes::<ColParts<'_, T>>(p, k, k, |_| part);
		let (mem, _) = take_region(stack, total);
		for_each_with_scratch(
			here.reborrow(),
			k,
			ColParts::new(a_r.rb_mut(), k),
			mem,
			|_| part,
			|chunk, _, stack| {
				swap_and_solve(backend, a00, chunk, left_trans, stack)
			},
		);
	}
	let (a01, a11) = a_r.split_at_row_mut(b);
	let a01 = a01.rb();
	let mut a11 = a11;
	let panel = lookahead(
		here.shape(),
		rows1,
		cols1,
		b,
		lu.leaf,
		lu.lookahead_panel,
		lu.lookahead_min_width,
		&lu.params,
	);
	if panel == 0 {
		matmul_prechecked(
			backend,
			a11.rb_mut(),
			Accum::Add,
			a10,
			Conj::No,
			a01,
			Conj::No,
			&-one::<T>(),
			here,
			stack,
		);
		return 0;
	}
	// The look-ahead: the panel's columns of the product first, then the leader factors the panel
	// alone while the other members update the far columns, which the right child reads only
	// after its panel. Each column gets the same operations as without the split, but the two
	// products need not round as the one.
	#[cfg(feature = "std")]
	if let Some(ran) = lu.params.lookahead_ran {
		ran.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
	}
	let (mut near, far) = a11.split_at_col_mut(panel);
	let (a01_near, a01_far) = a01.split_at_col(panel);
	matmul_prechecked(
		backend,
		near.rb_mut(),
		Accum::Add,
		a10,
		Conj::No,
		a01_near,
		Conj::No,
		&-one::<T>(),
		here.reborrow(),
		stack,
	);
	let panel_trans = &mut right_trans[..panel];
	let bytes = node_scratch::<T, B>(
		lu,
		rows1,
		panel,
		0,
		panel,
		near.col_stride(),
		ParShape::Seq,
		0,
	)
	.caller_backed_bytes(1);
	let (front, rest) = take_region(stack, bytes);
	join_sized(
		here,
		1,
		move |_| {
			node(
				lu,
				near,
				0,
				panel,
				panel_trans,
				Par::Seq,
				0,
				MemStack::new(front),
			);
		},
		move |par| {
			matmul_prechecked(
				backend,
				far,
				Accum::Add,
				a10,
				Conj::No,
				a01_far,
				Conj::No,
				&-one::<T>(),
				par,
				rest,
			)
		},
	);
	panel
}

/// The column chunks of a trailing update: chunk `i` of `k` starts at column
/// `i·(cols / k) + min(i, cols % k)`, as colmat-rs's `par_col_partition_mut` cuts.
struct ColParts<'a, T> {
	mat: MatMut<'a, T, usize, usize>,
	/// The index of the first chunk held among all `k`.
	first: usize,
	/// The chunks held.
	len: usize,
	/// The columns of the whole matrix.
	cols: usize,
	k: usize,
}

impl<'a, T> ColParts<'a, T> {
	fn new(mat: MatMut<'a, T, usize, usize>, k: usize) -> Self {
		let cols = mat.ncols();
		Self {
			mat,
			first: 0,
			len: k,
			cols,
			k,
		}
	}

	fn start(&self, i: usize) -> usize {
		i * (self.cols / self.k) + Ord::min(i, self.cols % self.k)
	}
}

impl<'a, T: Send> Producer for ColParts<'a, T> {
	type IntoIter = ColPartsIter<'a, T>;
	type Item = MatMut<'a, T, usize, usize>;

	#[inline]
	fn len(&self) -> usize {
		self.len
	}

	#[track_caller]
	fn split_at(self, index: usize) -> (Self, Self) {
		equator::assert!(index <= self.len);
		let cols = self.start(self.first + index) - self.start(self.first);
		let Self {
			mat,
			first,
			len,
			cols: all,
			k,
		} = self;
		let (l, r) = mat.split_at_col_mut(cols);
		(
			Self {
				mat: l,
				first,
				len: index,
				cols: all,
				k,
			},
			Self {
				mat: r,
				first: first + index,
				len: len - index,
				cols: all,
				k,
			},
		)
	}

	fn into_items(self) -> ColPartsIter<'a, T> {
		ColPartsIter(Some(self))
	}
}

/// The chunks of a [`ColParts`], in order.
struct ColPartsIter<'a, T>(Option<ColParts<'a, T>>);

impl<'a, T: Send> Iterator for ColPartsIter<'a, T> {
	type Item = MatMut<'a, T, usize, usize>;

	fn next(&mut self) -> Option<Self::Item> {
		let parts = self.0.take()?;
		if parts.len == 0 {
			return None;
		}
		let (one, rest) = parts.split_at(1);
		self.0 = Some(rest);
		Some(one.mat)
	}
}

// ---------------------------------------------------------------------------------------------
// The solve

/// The scratch of [`lu_solve_in_place`] for an `n x n` factor and `n x k` right-hand sides of
/// strides `(row_stride, col_stride)` on a `Par` of shape `par`, on `backend`.
pub fn lu_solve_in_place_scratch<I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	strides: (isize, isize),
	par: ParShape,
) -> ScratchReq {
	ScratchReq::shared(permute_rows_in_place_scratch::<I, T>(n, k))
		.or(trsm_scratch(
			backend,
			Triangular::UnitLower,
			n,
			k,
			strides,
			par,
		))
		.or(trsm_scratch(backend, Triangular::Upper, n, k, strides, par))
}

/// Solves `A·X = B` in place for `P·A = L·U`, with `lu` and `perm` the factor of
/// [`lu_in_place`] of a square `A`: `rhs ← A⁻¹·rhs`, on `backend` and the team of `par`, with
/// all working memory taken from `stack`, which holds [`lu_solve_in_place_scratch`]
/// caller-backed on the degree of `par`.
///
/// # Panics
///
/// When `lu` is not square, `perm` or `rhs` is not of its order, or `stack` cannot hold the
/// scratch; before `rhs` is written.
pub fn lu_solve_in_place<I: Index, T: ComplexField, B: Backend<T>>(
	backend: &B,
	lu: MatRef<'_, T, usize, usize>,
	perm: PermRef<'_, I>,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par<'_>,
	stack: &mut MemStack,
) {
	let n = lu.nrows();
	equator::assert!(all(lu.ncols() == n, perm.len() == n, rhs.nrows() == n));
	let req = lu_solve_in_place_scratch::<I, T, B>(
		backend,
		n,
		rhs.ncols(),
		(rhs.row_stride(), rhs.col_stride()),
		par.shape(),
	);
	colmat_primitives::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(par.degree().max(1))));
	let mut rhs = rhs;
	let mut par = par;
	permute_rows_in_place(rhs.rb_mut(), perm, stack);
	trsm_with_scratch(
		backend,
		lu,
		Triangular::UnitLower,
		Conj::No,
		rhs.rb_mut(),
		par.reborrow(),
		stack,
	);
	trsm_with_scratch(
		backend,
		lu,
		Triangular::Upper,
		Conj::No,
		rhs,
		par,
		stack,
	);
}

/// A small factorization and solve on `GenericBackend`, here so that Miri runs the driver's
/// unsafe paths (the integration tests, `tests/lu.rs`, are too long for it): two levels of the
/// recursion and a wide matrix's trailing solve.
#[cfg(all(test, feature = "std"))]
mod tests {
	use super::*;
	use colmat_base::Mat;
	use colmat_primitives::GenericBackend;
	use dyn_stack::MemBuffer;

	fn value(i: usize, j: usize) -> f64 {
		(((i * 7 + j * 13 + i * j) % 23) as f64 - 11.0) / 11.0
	}

	#[test]
	fn factors_and_solves() {
		for (m, n) in [(20usize, 20usize), (9, 5), (5, 9)] {
			let values = Mat::<f64>::from_fn(m, n, value);
			let mut a = values.clone();
			let mut perm = std::vec![0u32; m];
			let mut perm_inv = std::vec![0u32; m];
			let mut buf = MemBuffer::new(
				lu_in_place_scratch::<f64, _>(
					&GenericBackend,
					m,
					n,
					a.col_stride(),
					ParShape::Seq,
				)
				.caller_backed(1),
			);
			let (_, p) = lu_in_place(
				&GenericBackend,
				a.as_mut().as_dyn_stride_mut(),
				&mut perm,
				&mut perm_inv,
				Par::Seq,
				MemStack::new(&mut buf),
			);
			let (fwd, _) = p.arrays();
			let size = m.min(n);
			for j in 0..n {
				for i in 0..m {
					let mut acc = 0.0;
					for k in 0..=i.min(j).min(size - 1) {
						let l = if i == k { 1.0 } else { a[(i, k)] };
						acc += l * a[(k, j)];
					}
					let want = values[(fwd[i] as usize, j)];
					assert!((acc - want).abs() <= 1e-13, "{m}x{n} ({i}, {j})");
				}
			}
			if m != n {
				continue;
			}
			let b = Mat::<f64>::from_fn(n, 2, |i, j| value(j, i));
			let mut x = b.clone();
			let mut buf = MemBuffer::new(
				lu_solve_in_place_scratch::<u32, f64, _>(
					&GenericBackend,
					n,
					2,
					(x.row_stride(), x.col_stride()),
					ParShape::Seq,
				)
				.caller_backed(1),
			);
			lu_solve_in_place(
				&GenericBackend,
				a.as_ref().as_dyn_stride(),
				p,
				x.as_mut().as_dyn_stride_mut(),
				Par::Seq,
				MemStack::new(&mut buf),
			);
			for j in 0..2 {
				for i in 0..n {
					let ax: f64 =
						(0..n).map(|k| values[(i, k)] * x[(k, j)]).sum();
					assert!(
						(ax - b[(i, j)]).abs() <= 1e-11,
						"solve ({i}, {j})"
					);
				}
			}
		}
	}
}
