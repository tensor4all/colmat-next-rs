//! The triangular solve (`trsm`; #66, #54 stage 1): `B ← op(A)⁻¹·B` in place, from the left,
//! with `A` lower or upper triangular and its diagonal read or taken as ones. Cholesky solves
//! its panels with it.
//!
//! - [`trsm_with_scratch`], [`trsm_with_conj`] and [`trsm`] are the driver over any
//!   [`Backend`], as [`crate::gemmt`] is for the triangular-output product. A backend solves
//!   with a lower triangle only ([`Backend::trsm_run`]); the driver reaches an upper one by
//!   reversing the rows and columns of `A` and the rows of `B`, and returns at once on an empty
//!   `B`.
//! - [`SolvePlan`] and [`run_solve`] solve on any backend's matrix product, recursively:
//!   [`GenericBackend`](crate::GenericBackend) runs them, and so does `colmat-kernels`'s
//!   `NativeBackend`, with the staging below. Another backend may.
//!
//! # The recursion
//!
//! - **Rows.** A triangle of order `n` above 4 is cut at `block_size(n)`: the top rows of `B` are
//!   solved with the top-left triangle, the bottom rows take `-A₂₁·X₁` through the matrix
//!   product, and are solved with the bottom-right triangle. A triangle of order at most 4 is
//!   solved by substitution, the diagonal's reciprocals taken once (unless a pivot is so small
//!   that its reciprocal overflows, where the residual is divided instead).
//! - **Columns.** A solve of order at most 128 with more than 64 right-hand sides splits them.
//!   On a team, when the solve pays for one section at width 2 or more over at most
//!   `ceil(k / 64)` jobs, the columns are dealt out in one flat split (`for_each_with_par`) on a
//!   region of the widest width that pays (`with_width`); otherwise they are halved, the halves
//!   side by side (`join_raw`) when a join of two pays.
//! - **Staging** (`kernel-selection.md` §12 row 16). In a plan that allows it, a solve of order
//!   16 to 128 with at most 64 right-hand sides whose column stride puts at least 24 of its
//!   columns' lines into one L1 set is copied into a buffer of a stride that does not, solved
//!   there by the same recursion, and copied back: the same operations in the same order, so the
//!   same bits, for `O(n·k)` copies against `O(n²·k)` work.
//!
//! The recursion, where it runs side by side, the width of each part and where it stages depend
//! on the call (its order, its right-hand sides and their strides) and the `ParShape` only, so
//! the plan's scratch is known before the run: a bound on the scratch of every product of the
//! recursion and every staging buffer, with the parts that run side by side each taking their own
//! part of the stack, computed without walking the recursion ([`solve_scratch`], #83).
//!
//! # Provenance
//!
//! Ported from colmat-rs `faer/src/linalg/triangular_solve.rs` at `45a5be2` (the commit
//! `docs/design/kernel-selection.md` §12 was compiled at): the base cases
//! (`solve_*lower_triangular_in_place_base_case_generic_imp`, lines 16-232), `block_size` and
//! `recursion_threshold`, the recursion of `solve_*lower_triangular_in_place_imp` (lines
//! 586-865), the staging of `mod stage` (lines 455-585, from the worklog
//! `2026-11-05-trsm-aliased-rhs.md`) and the reversal of the upper solves (lines 866-893); MIT,
//! faer's notice in `LICENSE-faer`. Changed in this trial (#66):
//!
//! - the unit and non-unit solves share one recursion, which differs only in its base case, as
//!   colmat-rs's two copies do;
//! - the products run on a backend passed in, through the driver of [`crate::matmul`], with
//!   their working memory from the caller's stack, split between the parts that run side by
//!   side;
//! - the staging buffer comes from the plan's scratch instead of a per-thread buffer, so a
//!   nested call stages too, where colmat-rs's re-entrant call solved in place; staging is the
//!   plan's choice (`NativeBackend`'s plans stage, `GenericBackend`'s do not), where colmat-rs
//!   staged for its native scalars under `std`;
//! - the base case runs as written, without colmat-rs's `T::Arch::default().dispatch` (a
//!   target-feature region, which changes the code generated, not the operations);
//! - the parallel decisions read the `ParShape` (`ParShape::pays`), as the plan must, where
//!   colmat-rs read the `Par`; the tables and the rules are the same.

use crate::backend::{Backend, Estimate, TrsmCall};
use crate::mat::{AsMatMut, AsMatRef, MatMut, MatRef};
use crate::matmul::{matmul_prechecked, matmul_scratch, matmul_scratch_bound};
use crate::{Accum, Conj, Par, ParShape, Shape};
use colmat_base::workspace::{ScratchReq, carve, region_bytes, take_region};
use colmat_base::{unzip, zip};
use colmat_traits::math_utils::{ComplexFieldExt, RealFieldExt, one, zero};
use colmat_traits::{ComplexField, Conjugate, Precision};
use dyn_stack::{MemStack, StackReq};
use reborrow::*;

/// A triangular matrix to solve with: lower or upper, its diagonal read or taken as ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangular {
	/// The entries `i >= j` are read.
	Lower,
	/// The entries `i > j` are read; the diagonal is taken as ones.
	UnitLower,
	/// The entries `i <= j` are read.
	Upper,
	/// The entries `i < j` are read; the diagonal is taken as ones.
	UnitUpper,
}

impl Triangular {
	/// Whether the diagonal is taken as ones (and not read).
	#[inline]
	pub fn is_unit(self) -> bool {
		matches!(self, Self::UnitLower | Self::UnitUpper)
	}

	/// Whether it is a lower triangle.
	#[inline]
	pub fn is_lower(self) -> bool {
		matches!(self, Self::Lower | Self::UnitLower)
	}
}

/// The order up to which a triangle is solved by substitution (colmat-rs's
/// `recursion_threshold`).
const BASE: usize = 4;
/// Above this many right-hand sides, a solve of order at most [`SMALL`] splits them.
const CHUNK: usize = 64;
/// The order up to which a solve splits its right-hand sides, and the largest it stages.
const SMALL: usize = 128;

/// Where the triangle of order `n` is cut: colmat-rs's `block_size`, the first block rounded
/// so that the second is a multiple of 16, 8 or 4 rows.
#[inline]
fn block_size(n: usize) -> usize {
	let base_rem = n / 2;
	n - if n >= 32 {
		base_rem.div_ceil(16) * 16
	} else if n >= 16 {
		base_rem.div_ceil(8) * 8
	} else if n >= 8 {
		base_rem.div_ceil(4) * 4
	} else {
		base_rem
	}
}

/// The staging of a right-hand side whose column stride aliases L1 sets (§12 row 16, colmat-rs
/// worklog `2026-11-05-trsm-aliased-rhs.md`).
///
/// Below 128 rows the solve runs on column chunks of at most 64 right-hand sides, and its base
/// case and its short products walk the chunk's rows. A column stride that is a multiple of
/// 1 KiB puts the same row of every column into one L1 set: a 512-row `f64` matrix has a 4 KiB
/// stride, so the 64 columns of a chunk compete for the 12 ways of one set and every pass over
/// the rows misses. colmat-rs measured, on evo2 (Zen 5, `f64`, unit lower `b x b` against `b`
/// columns, one thread):
///
/// | b   | stride 2b, aliased | stride 2b + 8 |
/// |-----|--------------------|---------------|
/// | 64  | 30.3 us            | 6.8 us        |
/// | 128 | 138 us             | 40 us         |
/// | 256 | 652 us             | 268 us        |
///
/// The triangle's stride does not matter (it is read through the products' packing and a few
/// scalars).
mod stage {
	/// Fewer rows than this are a few vectors per column: nothing to gain from a copy.
	pub(super) const MIN_ROWS: usize = 16;
	/// L1 sets repeat every `64 sets * 64 bytes` (48 KiB, 12 ways on the Zen cores measured).
	const SET_PERIOD: usize = 4096;
	/// A chunk is staged when this many of its lines (one per column) share an L1 set: twice
	/// the 12 ways. Measured by colmat-rs on evo2 (`f64`, unit lower `b x b` against `b`
	/// columns, one thread, staged against in place at the same stride; lines per set =
	/// `k * gcd(stride, 4096) / 4096`):
	///
	/// | stride | b = k = 32       | 64              | 128            |
	/// |--------|------------------|-----------------|----------------|
	/// | 1 KiB  | 1.8 / 1.4 us (8) | 8.0 / 6.7 (16)  |                |
	/// | 2 KiB  | 1.9 / 1.9 (16)   | 8.2 / 12.8 (32) | 47 / 78 (64)   |
	/// | 4 KiB  | 2.0 / 6.1 (32)   | 8.5 / 30.7 (64) | 50 / 138 (128) |
	///
	/// At 16 lines or fewer the copy costs more than the conflicts; at 32 and more staging wins.
	const MIN_LINES_PER_SET: usize = 24;

	/// `k` columns at this column stride put at least `MIN_LINES_PER_SET` lines into one L1 set.
	#[inline]
	pub(super) fn conflicts<T>(col_stride: isize, k: usize) -> bool {
		let bytes = col_stride.unsigned_abs() * core::mem::size_of::<T>();
		if bytes == 0 {
			return false;
		}
		// gcd(bytes, SET_PERIOD) for a power-of-two period
		let g = Ord::min(1usize << bytes.trailing_zeros(), SET_PERIOD);
		k * g / SET_PERIOD >= MIN_LINES_PER_SET
	}

	/// The column stride of the staged copy: `n`, or `n` plus 64 bytes when `n` itself would
	/// alias.
	#[inline]
	pub(super) fn staged_stride<T>(n: usize) -> usize {
		let size = core::mem::size_of::<T>().max(1);
		if (n * size).is_multiple_of(1024) {
			n + 64usize.div_ceil(size)
		} else {
			n
		}
	}
}

/// Whether a solve of order `n` with `k` right-hand sides of strides `(rs, cs)` is staged, in a
/// plan that allows staging. Only after the column split, so `k <= 64`.
#[inline]
fn staged<T>(allow: bool, n: usize, k: usize, rs: isize, cs: isize) -> bool {
	allow
		&& (stage::MIN_ROWS..=SMALL).contains(&n)
		&& rs == 1
		&& stage::conflicts::<T>(cs, k)
}

/// The multiply-adds of a solve of order `n` with `k` right-hand sides, as colmat-rs counts them.
#[inline]
pub fn solve_macs(n: usize, k: usize) -> usize {
	n.saturating_mul(n).saturating_mul(k) / 2
}

/// Whether `units` multiply-adds at the product's rate pay for one section at width `width` on
/// `par`.
fn pays<T: ComplexField>(par: ParShape, units: usize, width: usize) -> bool {
	let Some(width) = core::num::NonZeroUsize::new(width) else {
		return false;
	};
	let estimate = colmat_base::utils::cost::serial_time(
		units,
		colmat_base::utils::cost::rate::gemm_mac().of::<T>(),
	);
	par.pays(estimate, 1, width)
}

/// colmat-rs's `join_pays` for the column split: one section at width 2.
fn join_pays<T: ComplexField>(par: ParShape, n: usize, k: usize) -> bool {
	par.degree() >= 2 && pays::<T>(par, solve_macs(n, k), 2)
}

/// colmat-rs's `par_width_upto`: the widest width up to `max` (and the degree) at which the
/// solve pays for one section, 1 when none does.
fn widest<T: ComplexField>(
	par: ParShape,
	n: usize,
	k: usize,
	max: usize,
) -> usize {
	let top = par.degree().min(max);
	if top < 2 {
		return 1;
	}
	(2..=top)
		.rev()
		.find(|&w| pays::<T>(par, solve_macs(n, k), w))
		.unwrap_or(1)
}

/// The flat split of the right-hand sides of a solve of order `n <= 128` with `k > 64` of them:
/// `Some((jobs, width))` when at least two jobs (at most `ceil(k / 64)`) pay, with the width of
/// the region they run on.
#[cfg(feature = "threadteam")]
fn flat_split<T: ComplexField>(
	par: ParShape,
	n: usize,
	k: usize,
) -> Option<(usize, usize)> {
	let jobs = widest::<T>(par, n, k, k.div_ceil(CHUNK));
	(jobs >= 2).then(|| (jobs, widest::<T>(par, n, k, usize::MAX)))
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

/// The plan of the recursion ([`run_solve`]): the call and the parallelism it was made for,
/// whether it stages, the serial nanoseconds per multiply-add (the serial time of the solve is
/// computed when asked for), and its width (the widest width at which
/// the solve's work pays for one section, 1 on one thread).
///
/// [`GenericBackend`](crate::GenericBackend)'s plan of the triangular solve, and what another
/// backend embeds in its own when it runs the recursion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolvePlan {
	call: TrsmCall,
	par: ParShape,
	stage: bool,
	/// serial nanoseconds per multiply-add, as bits (the plan stays `Eq`): the serial time is
	/// computed when asked for (#83)
	ns_per_mac: u64,
	width: usize,
}

impl SolvePlan {
	/// The plan of `call` on `par`, for a scalar `T` at `ns_per_mac` serial nanoseconds per
	/// multiply-add, staging right-hand sides whose stride aliases L1 sets when `stage`.
	pub fn new<T: ComplexField>(
		call: TrsmCall,
		par: ParShape,
		ns_per_mac: f64,
		stage: bool,
	) -> Self {
		Self {
			call,
			par,
			stage,
			ns_per_mac: ns_per_mac.to_bits(),
			width: widest::<T>(par, call.n, call.k, usize::MAX),
		}
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> TrsmCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// Whether the plan stages right-hand sides whose column stride aliases L1 sets.
	#[inline]
	pub fn stages(&self) -> bool {
		self.stage
	}

	/// The serial time and the width.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		let serial = colmat_base::utils::cost::serial_time(
			solve_macs(self.call.n, self.call.k),
			f64::from_bits(self.ns_per_mac),
		);
		Estimate::new(serial, self.width)
	}

	/// Panics, before anything is written, when the views are not of the plan's call or `par`
	/// is not of the plan's parallelism.
	#[track_caller]
	pub fn check<T>(
		&self,
		tri: &MatRef<'_, T, usize, usize>,
		rhs: &MatMut<'_, T, usize, usize>,
		par: &Par<'_>,
	) {
		check_call(self.call, self.par, tri, rhs, par)
	}
}

/// Panics when the views are not of `call` (the order, the right-hand sides and the strides of
/// `rhs`) or `par` is not of shape `shape`: the check every backend's [`Backend::trsm_run`]
/// makes before it writes.
#[track_caller]
pub fn check_call<T>(
	call: TrsmCall,
	shape: ParShape,
	tri: &MatRef<'_, T, usize, usize>,
	rhs: &MatMut<'_, T, usize, usize>,
	par: &Par<'_>,
) {
	crate::probe_hooks::note_plan_check();
	let TrsmCall {
		n,
		k,
		rhs_row_stride,
		rhs_col_stride,
		..
	} = call;
	equator::assert!(all(
		tri.nrows() == n,
		tri.ncols() == n,
		rhs.nrows() == n,
		rhs.ncols() == k,
		rhs.row_stride() == rhs_row_stride,
		rhs.col_stride() == rhs_col_stride,
		par.shape() == shape,
	));
}

// ---------------------------------------------------------------------------------------------
// The scratch

/// The scratch of the solves already sized in one query: the column split visits the same few
/// orders, widths and right-hand-side counts many times, and a team of 64 asks for each width.
/// A full table is not an error: the query is then recomputed.
struct Memo {
	keys: [(usize, usize, usize, isize, isize); 48],
	vals: [ScratchReq; 48],
	len: usize,
}

impl Memo {
	fn new() -> Self {
		Self {
			keys: [(0, 0, 0, 0, 0); 48],
			vals: [ScratchReq::EMPTY; 48],
			len: 0,
		}
	}
}

/// The key of a shape: its degree, 0 for `Seq` (a team of one differs from `Seq`). Within one
/// query every shape has the dispatch costs of the plan's.
fn shape_key(par: ParShape) -> usize {
	match par {
		ParShape::Seq => 0,
		#[allow(unreachable_patterns)]
		_ => par.degree(),
	}
}

/// What the scratch of a solve depends on besides the shape and the strides.
struct Sizer<'a, B> {
	backend: &'a B,
	stage: bool,
}

/// The scratch of [`run_solve`] under `plan`, on `backend`, in three classes: every staging
/// buffer and the parts of the parts that run side by side as `shared`, the products' own
/// classes as they are (#79). The run takes it at the plan's width.
///
/// An upper bound, monotone in the call's `n` and `k` (for given strides), computed without
/// walking the recursion (#83):
///
/// - every product of the recursion is at most `n x k x n` (rows of the solve, its right-hand
///   sides, the depth of a triangle block), so one bound on all of them
///   ([`matmul_scratch_bound`]) stands for each;
/// - a path of the recursion stages at most one copy, of at most `min(n, SMALL)` rows (plus the
///   padding of `stage::staged_stride`) by `min(k, CHUNK)` columns, and only when the plan
///   stages and the rows are contiguous;
/// - on a team, the column splits (the joins, and the flat split's parts) come only once the
///   rows are at most `SMALL`, and are laid out by the team's width and halved column counts
///   (`split_bound`): O(log width) plans.
pub fn solve_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &SolvePlan,
) -> ScratchReq {
	let TrsmCall {
		n,
		k,
		rhs_row_stride,
		..
	} = plan.call;
	if n == 0 || k == 0 {
		return ScratchReq::EMPTY;
	}
	let stage = plan.stage && rhs_row_stride == 1;
	// columns are split only once the rows are at most `SMALL`: above, the row recursion's
	// products take every column
	let top = if n > SMALL || k <= CHUNK {
		path_bound::<T, B>(backend, n, k, plan.par, stage)
	} else {
		ScratchReq::EMPTY
	};
	if k <= CHUNK {
		return top;
	}
	let rows = Ord::min(n, SMALL);
	top.or(split_bound::<T, B>(backend, rows, k, plan.par, stage))
}

/// One path of the recursion down an `n x k` solve: a staged copy, when the plan stages, and
/// the products under it, each at most `n x k x n`, on `par` or narrower.
fn path_bound<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	par: ParShape,
	stage: bool,
) -> ScratchReq {
	let staging = if stage && n >= stage::MIN_ROWS {
		let pad = 64usize.div_ceil(core::mem::size_of::<T>().max(1));
		ScratchReq::shared(StackReq::new::<T>(
			(Ord::min(n, SMALL) + pad) * Ord::min(k, CHUNK),
		))
	} else {
		ScratchReq::EMPTY
	};
	let mut product = matmul_scratch_bound(backend, n, k, n, par);
	if par.degree() >= 2 {
		product =
			product.or(matmul_scratch_bound(backend, n, k, n, ParShape::Seq));
	}
	staging.and(product)
}

/// The scratch of the column splits of an `n x k` solve (`n` at most `SMALL`, `k` above
/// `CHUNK`) on `par`. Every path under the splits is at most `n x CHUNK`: a node of more columns
/// splits them (one half after the other on one thread, by a join or by the flat split on a
/// team). So one path's request `X` stands for each, and the splits change only how many
/// regions sit side by side: the `shared` and `per_domain` bytes of a region of `d`
/// participants ([`SplitBytes`]) by the degree recursion of [`split_bytes`], `per_member` that of
/// `X`. The bound is laid out caller-backed on the degree: what the walk puts in `shared` for a
/// join's first half (its participants' slots) is in `per_member` here, so a backend's large
/// per-tile scratch is not counted once more for the front of a join (#72).
fn split_bound<T: ComplexField, B: Backend<T>>(
	backend: &B,
	n: usize,
	k: usize,
	par: ParShape,
	stage: bool,
) -> ScratchReq {
	let path = path_bound::<T, B>(backend, n, CHUNK, par, stage);
	let degree = par.degree();
	if degree < 2 {
		return path;
	}
	let leaf = SplitBytes {
		shared: region_bytes(path.shared),
		domain: region_bytes(path.per_domain),
	};
	let max_parts = k.div_ceil(CHUNK);
	let mut memo = DegreeMemo {
		len: 0,
		keys: [0; 64],
		vals: [SplitBytes::default(); 64],
	};
	let bytes = split_bytes(leaf, max_parts, degree, &mut memo);
	let class = |b: usize| {
		if b == 0 {
			StackReq::EMPTY
		} else {
			StackReq::new::<u8>(b)
		}
	};
	ScratchReq::new(class(bytes.shared), class(bytes.domain), path.per_member)
		.with_workspace(path.workspace)
}

/// The `shared` and `per_domain` bytes of a region under the column splits.
#[derive(Copy, Clone, Default)]
struct SplitBytes {
	shared: usize,
	domain: usize,
}

impl SplitBytes {
	fn max(self, other: Self) -> Self {
		Self {
			shared: Ord::max(self.shared, other.shared),
			domain: Ord::max(self.domain, other.domain),
		}
	}
}

/// The degrees [`split_bytes`] has sized: a degree recurs along many split paths.
struct DegreeMemo {
	len: usize,
	keys: [usize; 64],
	vals: [SplitBytes; 64],
}

/// The bytes of a region of `degree` participants under the column splits, every path taking
/// `leaf` bytes and a slot per participant: one path; a join, the first half's region (on
/// `a = degree - degree / 2` participants) in front of the second's; or the flat split into `parts` parts
/// (up to `min(degree, max_parts)`) of at most `ceil(degree / parts)` participants, `parts`
/// times a part's bytes (`flat_scratch`). Non-decreasing in `degree` and `max_parts`, by
/// induction: each option is, and a larger value only adds options.
fn split_bytes(
	leaf: SplitBytes,
	max_parts: usize,
	degree: usize,
	memo: &mut DegreeMemo,
) -> SplitBytes {
	if degree < 2 || max_parts < 2 {
		return leaf;
	}
	if let Some(i) = memo.keys[..memo.len].iter().position(|&d| d == degree) {
		return memo.vals[i];
	}
	let (a, b) = (degree - degree / 2, degree / 2);
	let first = split_bytes(leaf, max_parts, a, memo);
	let second = split_bytes(leaf, max_parts, b, memo);
	// the halves side by side on `a + b = degree` participants: their `shared` and
	// `per_domain` bytes in front, each participant's product slot in `per_member`
	let mut out = leaf.max(SplitBytes {
		shared: first
			.shared
			.saturating_add(first.domain)
			.saturating_add(second.shared),
		domain: second.domain,
	});
	for parts in 2..=Ord::min(degree, max_parts) {
		let part = split_bytes(leaf, max_parts, degree.div_ceil(parts), memo);
		out = out.max(SplitBytes {
			shared: part.shared.saturating_mul(parts),
			domain: part.domain.saturating_mul(parts),
		});
	}
	if memo.len < memo.keys.len() {
		memo.keys[memo.len] = degree;
		memo.vals[memo.len] = out;
		memo.len += 1;
	}
	out
}

/// The exact scratch of [`run_solve`] under `plan`, by a walk of the recursion: what
/// [`solve_scratch`] was before #83, kept as the reference its bound is tested against.
/// Not part of the interface: the tests of this and the dependent crates compare with it.
#[doc(hidden)]
pub fn solve_scratch_walk<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &SolvePlan,
) -> ScratchReq {
	let TrsmCall {
		n,
		k,
		rhs_row_stride,
		rhs_col_stride,
		..
	} = plan.call;
	let sizer = Sizer {
		backend,
		stage: plan.stage,
	};
	node_scratch::<T, B>(
		&sizer,
		n,
		k,
		plan.par,
		rhs_row_stride,
		rhs_col_stride,
		&mut Memo::new(),
	)
}

/// The participants a solve of order `n` with `k` right-hand sides uses on `par`: the widest
/// width at which its work pays for one section, 1 on one thread. Every part of the recursion
/// uses at most that many: a part has less work, so it pays at no wider width, and the flat
/// split runs on exactly that width. A part of the recursion takes its scratch at this width.
fn node_width<T: ComplexField>(par: ParShape, n: usize, k: usize) -> usize {
	widest::<T>(par, n, k, usize::MAX)
}

/// The bytes of the caller-backed scratch of one solve of the recursion on `par`: its
/// [`node_scratch`] at its [`node_width`].
#[allow(clippy::too_many_arguments)]
fn node_bytes<T: ComplexField, B: Backend<T>>(
	sizer: &Sizer<'_, B>,
	n: usize,
	k: usize,
	par: ParShape,
	rs: isize,
	cs: isize,
	memo: &mut Memo,
) -> usize {
	node_scratch::<T, B>(sizer, n, k, par, rs, cs, memo)
		.caller_backed_bytes(node_width::<T>(par, n, k))
}

/// The scratch of one solve of the recursion: what [`node`] takes, at [`node_width`].
#[allow(clippy::too_many_arguments)]
fn node_scratch<T: ComplexField, B: Backend<T>>(
	sizer: &Sizer<'_, B>,
	n: usize,
	k: usize,
	par: ParShape,
	rs: isize,
	cs: isize,
	memo: &mut Memo,
) -> ScratchReq {
	if n == 0 || k == 0 {
		return ScratchReq::EMPTY;
	}
	let key = (n, k, shape_key(par), rs, cs);
	if let Some(i) = memo.keys[..memo.len].iter().position(|&x| x == key) {
		return memo.vals[i];
	}
	let req = node_scratch_imp::<T, B>(sizer, n, k, par, rs, cs, memo);
	if memo.len < memo.keys.len() {
		memo.keys[memo.len] = key;
		memo.vals[memo.len] = req;
		memo.len += 1;
	}
	req
}

fn node_scratch_imp<T: ComplexField, B: Backend<T>>(
	sizer: &Sizer<'_, B>,
	n: usize,
	k: usize,
	par: ParShape,
	rs: isize,
	cs: isize,
	memo: &mut Memo,
) -> ScratchReq {
	if k > CHUNK && n <= SMALL {
		#[cfg(feature = "threadteam")]
		if let Some((jobs, width)) = flat_split::<T>(par, n, k) {
			return flat_scratch::<T, B>(
				sizer, n, k, jobs, width, par, rs, cs, memo,
			);
		}
		let par = if join_pays::<T>(par, n, k) {
			par
		} else {
			ParShape::Seq
		};
		let (a, b) = (k / 2, k - k / 2);
		if par.degree() < 2 {
			let ra = node_scratch::<T, B>(sizer, n, a, par, rs, cs, memo);
			let rb =
				node_scratch::<T, B>(sizer, n, b, ParShape::Seq, rs, cs, memo);
			return ra.or(rb);
		}
		// the two halves side by side: the first's whole region in front (`shared` of the
		// join), then the second's classes
		let (pa, pb) = halves(par);
		let ra = node_scratch::<T, B>(sizer, n, a, pa, rs, cs, memo);
		let bytes = ra.caller_backed_bytes(node_width::<T>(pa, n, a));
		let rb = node_scratch::<T, B>(sizer, n, b, pb, rs, cs, memo);
		return ScratchReq::shared(StackReq::new::<u8>(bytes))
			.with_workspace(ra.workspace)
			.and(rb);
	}
	if staged::<T>(sizer.stage, n, k, rs, cs) {
		let ld = stage::staged_stride::<T>(n);
		return ScratchReq::shared(StackReq::new::<T>(ld * k))
			.and(node_scratch::<T, B>(sizer, n, k, par, 1, ld as isize, memo));
	}
	if n <= BASE {
		return ScratchReq::EMPTY;
	}
	let bs = block_size(n);
	let top = node_scratch::<T, B>(sizer, bs, k, par, rs, cs, memo);
	let product = matmul_scratch(sizer.backend, n - bs, k, bs, par);
	let bot = node_scratch::<T, B>(sizer, n - bs, k, par, rs, cs, memo);
	top.or(product).or(bot)
}

/// The shapes a part of `w` participants of `par`'s team may run a chunk at: the sub-team's
/// (`for_each_with_par` hands a part of one participant a team of one), and `Seq` for a part of
/// one, which a solve sizes alike.
#[cfg(feature = "threadteam")]
fn part_shapes(par: ParShape, w: usize) -> [ParShape; 2] {
	let ParShape::Team(_, costs, workspace) = par else {
		unreachable!("a flat split runs on a team")
	};
	let team = ParShape::Team(
		core::num::NonZeroUsize::new(w.max(1)).unwrap(),
		costs,
		workspace,
	);
	[team, if w < 2 { ParShape::Seq } else { team }]
}

/// The bytes of one part of the flat split on `w` participants: the caller-backed scratch of a
/// chunk of either size the split makes (`k / jobs`, rounded up or down) at that width. A part
/// solves its chunks one after the other in its region.
#[cfg(feature = "threadteam")]
#[allow(clippy::too_many_arguments)]
fn part_bytes<T: ComplexField, B: Backend<T>>(
	sizer: &Sizer<'_, B>,
	n: usize,
	k: usize,
	jobs: usize,
	w: usize,
	par: ParShape,
	rs: isize,
	cs: isize,
	memo: &mut Memo,
) -> usize {
	let mut bytes = 0usize;
	for shape in part_shapes(par, w) {
		for chunk in [k / jobs, k.div_ceil(jobs)] {
			bytes = bytes
				.max(node_bytes::<T, B>(sizer, n, chunk, shape, rs, cs, memo));
		}
	}
	bytes
}

/// The scratch of the flat split: `for_each_with_par` runs the chunks on `parts = min(jobs,
/// width)` parts of the region, forked evenly (`team::for_each_child`; threadteam's
/// `Plan::Even`), so each part is `width / parts` members wide, or one more. Each part solves
/// its chunks in a region of its own: as the children agreed on #79, `parts` times a chunk's
/// `shared` and the largest `per_member`, on `width` participants.
///
/// Sizing a part for every width up to `width` instead multiplied, at every level of a nested
/// split, the product scratch of a backend that asks a fixed amount per tile: tens of
/// gigabytes for `64 x 2000` on a team of 8 on x86-64 (#72).
#[cfg(feature = "threadteam")]
#[allow(clippy::too_many_arguments)]
fn flat_scratch<T: ComplexField, B: Backend<T>>(
	sizer: &Sizer<'_, B>,
	n: usize,
	k: usize,
	jobs: usize,
	width: usize,
	par: ParShape,
	rs: isize,
	cs: isize,
	memo: &mut Memo,
) -> ScratchReq {
	let parts = jobs.min(width);
	let (mut shared, mut domain) = (0usize, 0usize);
	let mut member = ScratchReq::EMPTY;
	for w in [width / parts, width.div_ceil(parts)] {
		for shape in part_shapes(par, w) {
			for chunk in [k / jobs, k.div_ceil(jobs)] {
				let child =
					node_scratch::<T, B>(sizer, n, chunk, shape, rs, cs, memo);
				shared = shared.max(region_bytes(child.shared));
				domain = domain.max(region_bytes(child.per_domain));
				member = member
					.or(ScratchReq::per_member(child.per_member))
					.with_workspace(child.workspace);
			}
		}
	}
	let times = |bytes: usize| {
		if bytes == 0 {
			StackReq::EMPTY
		} else {
			StackReq::new::<u8>(bytes.saturating_mul(parts))
		}
	};
	ScratchReq::new(times(shared), times(domain), member.per_member)
		.with_workspace(member.workspace)
}

// ---------------------------------------------------------------------------------------------
// The run

/// What every solve of one recursion shares.
struct Solve<'a, B> {
	backend: &'a B,
	unit: bool,
	stage: bool,
	conj: Conj,
}

/// The solve as `plan` says, without its checks, on `backend`'s matrix product: `rhs ←
/// op(tri)⁻¹·rhs` with `tri` lower triangular (unit when the call says so), every product and
/// staging buffer taking its memory from `stack`, which holds [`solve_scratch`] caller-backed
/// at the plan's width ([`SolvePlan::estimate`]). The solve runs on at most that many of the
/// participants of `par`.
///
/// # Panics
///
/// When `stack` cannot hold that, before `rhs` is written.
pub fn run_solve<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &SolvePlan,
	tri: MatRef<'_, T, usize, usize>,
	conj_tri: Conj,
	rhs: MatMut<'_, T, usize, usize>,
	mut par: Par<'_>,
	stack: &mut MemStack,
) {
	// before anything is written: a product of the recursion would find a short stack only
	// after the blocks before it were solved
	let req = solve_scratch(backend, plan);
	crate::probe_hooks::note_stack_check();
	equator::assert!(stack.can_hold(req.caller_backed(plan.width)));
	colmat_base::workspace::reserve_workspace(&mut par, &req);
	let (region, _) = take_region(stack, req.caller_backed_bytes(plan.width));
	run_solve_prechecked(
		backend,
		plan,
		tri,
		conj_tri,
		rhs,
		par,
		MemStack::new(region),
	)
}

/// [`run_solve`] without its stack check, for [`Backend::trsm_run_prechecked`]: the caller
/// has checked that `stack` holds [`solve_scratch`] caller-backed at the plan's width, or a
/// bound on it (#83, proposed in this trial). With `debug_assertions` that is checked, before
/// `rhs` is written.
///
/// # Panics
///
/// When `stack` cannot hold that: with `debug_assertions` before `rhs` is written, otherwise
/// inside the recursion, possibly after parts of `rhs` are solved.
pub fn run_solve_prechecked<T: ComplexField, B: Backend<T>>(
	backend: &B,
	plan: &SolvePlan,
	tri: MatRef<'_, T, usize, usize>,
	conj_tri: Conj,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par<'_>,
	stack: &mut MemStack,
) {
	debug_assert!(
		stack.can_hold(solve_scratch(backend, plan).caller_backed(plan.width))
	);
	let solve = Solve {
		backend,
		unit: plan.call.unit,
		stage: plan.stage,
		conj: conj_tri,
	};
	node(&solve, tri, rhs, par, stack)
}

/// One solve of the recursion: `tri` is `n x n`, `rhs` is `n x k`.
fn node<T: ComplexField, B: Backend<T>>(
	solve: &Solve<'_, B>,
	tri: MatRef<'_, T, usize, usize>,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par<'_>,
	stack: &mut MemStack,
) {
	let (n, k) = (rhs.nrows(), rhs.ncols());
	if n == 0 || k == 0 {
		return;
	}
	let (rs, cs) = (rhs.row_stride(), rhs.col_stride());
	let mut rhs = rhs;
	let mut par = par;
	if k > CHUNK && n <= SMALL {
		// One flat split of the right-hand sides over the budget when the whole solve pays for
		// one section; the halving below (a join per level, each nested in the one above) is the
		// shape rule for a sequential run.
		#[cfg(feature = "threadteam")]
		if let Some((jobs, width)) = flat_split::<T>(par.shape(), n, k) {
			let sizer = Sizer {
				backend: solve.backend,
				stage: solve.stage,
			};
			// one region per part, each sized for the width of its part; the chunks a part
			// solves one after the other reuse it
			let shape = par.shape();
			let (lo, hi) = {
				let parts = jobs.min(width);
				(width / parts, width.div_ceil(parts))
			};
			let mut memo = Memo::new();
			let (b_lo, b_hi) = (
				part_bytes::<T, B>(
					&sizer, n, k, jobs, lo, shape, rs, cs, &mut memo,
				),
				part_bytes::<T, B>(
					&sizer, n, k, jobs, hi, shape, rs, cs, &mut memo,
				),
			);
			let bytes_of = |w: usize| {
				if w == lo {
					b_lo
				} else if w == hi {
					b_hi
				} else {
					part_bytes::<T, B>(
						&sizer,
						n,
						k,
						jobs,
						w,
						shape,
						rs,
						cs,
						&mut Memo::new(),
					)
				}
			};
			let total = colmat_base::utils::thread::for_each_scratch_bytes::<
				Chunks<'_, T>,
			>(width, jobs, jobs, bytes_of);
			let (mem, _) = take_region(stack, total);
			let chunks = Chunks {
				rhs,
				first: 0,
				len: jobs,
				k,
				jobs,
			};
			colmat_base::utils::thread::with_width(par, width, |par| {
				colmat_base::utils::thread::for_each_with_scratch(
					par,
					jobs,
					chunks,
					mem,
					bytes_of,
					|chunk, par, stack| node(solve, tri, chunk, par, stack),
				)
			});
			return;
		}
		// A split of the right-hand sides, taken for every `par` (it is a shape rule, short
		// triangles against many columns); only the join is a cost: one section, the unit a
		// multiply-add of the solve, `n*n*k/2`, at the product's rate.
		let par = if join_pays::<T>(par.shape(), n, k) {
			par
		} else {
			Par::Seq
		};
		let (left, right) = rhs.split_at_col_mut(k / 2);
		if par.degree() < 2 {
			node(solve, tri, left, par, stack);
			node(solve, tri, right, Par::Seq, stack);
			return;
		}
		let (pa, _) = halves(par.shape());
		let sizer = Sizer {
			backend: solve.backend,
			stage: solve.stage,
		};
		let bytes =
			node_bytes::<T, B>(&sizer, n, k / 2, pa, rs, cs, &mut Memo::new());
		let (front, rest) = take_region(stack, bytes);
		colmat_base::utils::thread::join_raw(
			move |par| node(solve, tri, left, par, MemStack::new(front)),
			move |par| node(solve, tri, right, par, rest),
			par,
		);
		return;
	}
	if staged::<T>(solve.stage, n, k, rs, cs) {
		let ld = stage::staged_stride::<T>(n);
		let (front, stack) =
			carve(stack, region_bytes(StackReq::new::<T>(ld * k)));
		let (mut buf, _) = front.make_with::<T>(ld * k, |_| zero());
		let mut copy =
			MatMut::from_column_major_slice_with_stride_mut(&mut buf, n, k, ld);
		copy.copy_from(rhs.rb());
		node(solve, tri, copy.rb_mut(), par, stack);
		rhs.copy_from(copy.rb());
		return;
	}
	if n <= BASE {
		match (solve.unit, solve.conj) {
			(true, Conj::No) => unit_base_case(tri, rhs, |x| x),
			(true, Conj::Yes) => unit_base_case(tri, rhs, |x| x.conj()),
			(false, Conj::No) => base_case(tri, rhs, |x| x),
			(false, Conj::Yes) => base_case(tri, rhs, |x| x.conj()),
		}
		return;
	}
	let bs = block_size(n);
	let (tri_tl, _, tri_bl, tri_br) = tri.split_at(bs, bs);
	let (mut top, mut bot) = rhs.split_at_row_mut(bs);
	node(solve, tri_tl, top.rb_mut(), par.reborrow(), stack);
	// the solve's entry checked the stack for every product (#83)
	matmul_prechecked(
		solve.backend,
		bot.rb_mut(),
		Accum::Add,
		tri_bl,
		solve.conj,
		top.rb(),
		Conj::No,
		&-one::<T>(),
		par.reborrow(),
		stack,
	);
	node(solve, tri_br, bot, par, stack);
}

/// The column chunks of the flat split: chunk `i` of `jobs`
/// starts at column `i·(k / jobs) + min(i, k % jobs)`, as faer's `par_col_partition_mut` cuts.
#[cfg(feature = "threadteam")]
struct Chunks<'a, T> {
	rhs: MatMut<'a, T, usize, usize>,
	/// The index of the first chunk among all `jobs`.
	first: usize,
	/// The chunks held.
	len: usize,
	/// The columns of the whole right-hand side.
	k: usize,
	jobs: usize,
}

#[cfg(feature = "threadteam")]
impl<T> Chunks<'_, T> {
	fn start(&self, i: usize) -> usize {
		i * (self.k / self.jobs) + Ord::min(i, self.k % self.jobs)
	}
}

#[cfg(feature = "threadteam")]
impl<'a, T: Send> colmat_base::utils::thread::Producer for Chunks<'a, T> {
	type IntoIter = ChunkIter<'a, T>;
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
			rhs,
			first,
			len,
			k,
			jobs,
		} = self;
		let (l, r) = rhs.split_at_col_mut(cols);
		(
			Self {
				rhs: l,
				first,
				len: index,
				k,
				jobs,
			},
			Self {
				rhs: r,
				first: first + index,
				len: len - index,
				k,
				jobs,
			},
		)
	}

	fn into_items(self) -> ChunkIter<'a, T> {
		ChunkIter(Some(self))
	}
}

/// The chunks of a [`Chunks`], in order.
#[cfg(feature = "threadteam")]
struct ChunkIter<'a, T>(Option<Chunks<'a, T>>);

#[cfg(feature = "threadteam")]
impl<'a, T: Send> Iterator for ChunkIter<'a, T> {
	type Item = MatMut<'a, T, usize, usize>;

	fn next(&mut self) -> Option<Self::Item> {
		use colmat_base::utils::thread::Producer;
		let chunks = self.0.take()?;
		if chunks.len == 0 {
			return None;
		}
		let (one, rest) = chunks.split_at(1);
		self.0 = Some(rest);
		Some(one.rhs)
	}
}

// ---------------------------------------------------------------------------------------------
// The base cases

/// Solves with a unit lower triangle of order at most 4: colmat-rs's
/// `solve_unit_lower_triangular_in_place_base_case_generic_imp`.
fn unit_base_case<T: ComplexField>(
	tril: MatRef<'_, T, usize, usize>,
	rhs: MatMut<'_, T, usize, usize>,
	maybe_conj_lhs: impl Fn(T) -> T,
) {
	match tril.nrows() {
		0 | 1 => {},
		2 => {
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(1, 0)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1)
				.for_each(|unzip!(x0, x1)| *x1 = &*x1 + nl10_div_l11 * &*x0);
		},
		3 => {
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(1, 0)]);
			let nl20_div_l22 = &maybe_conj_lhs(-&tril[(2, 0)]);
			let nl21_div_l22 = &maybe_conj_lhs(-&tril[(2, 1)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2).for_each(|unzip!(x0, x1, x2)| {
				let y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				y1 += nl10_div_l11 * &y0;
				y2 = y2 + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
			});
		},
		4 => {
			let nl10_div_l11 = &maybe_conj_lhs(-&tril[(1, 0)]);
			let nl20_div_l22 = &maybe_conj_lhs(-&tril[(2, 0)]);
			let nl21_div_l22 = &maybe_conj_lhs(-&tril[(2, 1)]);
			let nl30_div_l33 = &maybe_conj_lhs(-&tril[(3, 0)]);
			let nl31_div_l33 = &maybe_conj_lhs(-&tril[(3, 1)]);
			let nl32_div_l33 = &maybe_conj_lhs(-&tril[(3, 2)]);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			let (x3, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2, x3).for_each(|unzip!(x0, x1, x2, x3)| {
				let y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				let mut y3 = x3.copy();
				y1 += nl10_div_l11 * &y0;
				y2 = y2 + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				y3 = y3
					+ nl30_div_l33 * &y0
					+ nl31_div_l33 * &y1
					+ nl32_div_l33 * &y2;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
				*x3 = y3;
			});
		},
		_ => unreachable!(),
	}
}

/// Solves with a lower triangle of order at most 4: colmat-rs's
/// `solve_lower_triangular_in_place_base_case_generic_imp`.
fn base_case<T: ComplexField>(
	tril: MatRef<'_, T, usize, usize>,
	rhs: MatMut<'_, T, usize, usize>,
	maybe_conj_lhs: impl Fn(T) -> T,
) {
	let n = tril.nrows();
	let min_positive = <T::Real as Precision>::safe_min();
	// Form residuals before division when a tiny pivot's reciprocal can overflow.
	if (0..n).any(|i| {
		let pivot = &tril[(i, i)];
		let max = pivot.real().abs().fmax(pivot.imag().abs());
		max != zero() && max < min_positive
	}) {
		let mut rhs = rhs;
		for i in 0..n {
			let pivot = &maybe_conj_lhs(tril[(i, i)].copy());
			let inv = &pivot.recip();
			let scale = &(if T::IS_REAL || inv.is_finite() {
				one::<T::Real>()
			} else {
				// Leave headroom for both complex products when scaling a tiny divisor.
				<T::Real as ComplexFieldExt>::from_f64(0.25)
					* min_positive.recip()
			});
			let scaled_pivot = &pivot.mul_real(scale);
			for k in 0..rhs.ncols() {
				let mut value = rhs[(i, k)].copy();
				for j in 0..i {
					value -= maybe_conj_lhs(tril[(i, j)].copy()) * &rhs[(j, k)];
				}
				rhs[(i, k)] = if T::IS_REAL {
					value / pivot
				} else if inv.is_finite() {
					value * inv
				} else {
					value.mul_real(scale) / scaled_pivot
				};
			}
		}
		return;
	}
	match n {
		0 => {},
		1 => {
			let inv = &maybe_conj_lhs(tril[(0, 0)].recip());
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0).for_each(|unzip!(x0)| *x0 = &*x0 * inv);
		},
		2 => {
			let l00_inv = &maybe_conj_lhs(tril[(0, 0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(1, 1)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(1, 0)]) * l11_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1).for_each(|unzip!(x0, x1)| {
				*x0 = &*x0 * l00_inv;
				*x1 = &*x1 * l11_inv + nl10_div_l11 * &*x0;
			});
		},
		3 => {
			let l00_inv = &maybe_conj_lhs(tril[(0, 0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(1, 1)].recip());
			let l22_inv = &maybe_conj_lhs(tril[(2, 2)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(1, 0)]) * l11_inv);
			let nl20_div_l22 = &(maybe_conj_lhs(-&tril[(2, 0)]) * l22_inv);
			let nl21_div_l22 = &(maybe_conj_lhs(-&tril[(2, 1)]) * l22_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2).for_each(|unzip!(x0, x1, x2)| {
				let mut y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				y0 *= l00_inv;
				y1 = y1 * l11_inv + nl10_div_l11 * &y0;
				y2 = y2 * l22_inv + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
			});
		},
		4 => {
			let l00_inv = &maybe_conj_lhs(tril[(0, 0)].recip());
			let l11_inv = &maybe_conj_lhs(tril[(1, 1)].recip());
			let l22_inv = &maybe_conj_lhs(tril[(2, 2)].recip());
			let l33_inv = &maybe_conj_lhs(tril[(3, 3)].recip());
			let nl10_div_l11 = &(maybe_conj_lhs(-&tril[(1, 0)]) * l11_inv);
			let nl20_div_l22 = &(maybe_conj_lhs(-&tril[(2, 0)]) * l22_inv);
			let nl21_div_l22 = &(maybe_conj_lhs(-&tril[(2, 1)]) * l22_inv);
			let nl30_div_l33 = &(maybe_conj_lhs(-&tril[(3, 0)]) * l33_inv);
			let nl31_div_l33 = &(maybe_conj_lhs(-&tril[(3, 1)]) * l33_inv);
			let nl32_div_l33 = &(maybe_conj_lhs(-&tril[(3, 2)]) * l33_inv);
			let (x0, rhs) = rhs.split_first_row_mut().unwrap();
			let (x1, rhs) = rhs.split_first_row_mut().unwrap();
			let (x2, rhs) = rhs.split_first_row_mut().unwrap();
			let (x3, rhs) = rhs.split_first_row_mut().unwrap();
			_ = rhs;
			zip!(x0, x1, x2, x3).for_each(|unzip!(x0, x1, x2, x3)| {
				let mut y0 = x0.copy();
				let mut y1 = x1.copy();
				let mut y2 = x2.copy();
				let mut y3 = x3.copy();
				y0 *= l00_inv;
				y1 = y1 * l11_inv + nl10_div_l11 * &y0;
				y2 = y2 * l22_inv + nl20_div_l22 * &y0 + nl21_div_l22 * &y1;
				y3 = y3 * l33_inv
					+ nl30_div_l33 * &y0
					+ nl31_div_l33 * &y1
					+ nl32_div_l33 * &y2;
				*x0 = y0;
				*x1 = y1;
				*x2 = y2;
				*x3 = y3;
			});
		},
		_ => unreachable!(),
	}
}

// ---------------------------------------------------------------------------------------------
// The driver

#[track_caller]
fn precondition<N: Shape, K: Shape>(
	tri_nrows: N,
	tri_ncols: N,
	rhs_nrows: N,
	_: K,
) {
	equator::assert!(all(tri_nrows == tri_ncols, tri_nrows == rhs_nrows));
}

/// The call the driver hands the backend for a solve with `triangular` of order `n` against `k`
/// right-hand sides of strides `(rs, cs)`: an upper triangle reverses the rows of `B`.
fn lower_call(
	triangular: Triangular,
	n: usize,
	k: usize,
	rs: isize,
	cs: isize,
) -> TrsmCall {
	let rs = if triangular.is_lower() { rs } else { -rs };
	TrsmCall::new(n, k, triangular.is_unit(), rs, cs)
}

/// The scratch [`trsm_with_scratch`] needs on `backend` for a solve with `triangular` of order
/// `n` against `k` right-hand sides of strides `(rhs_row_stride, rhs_col_stride)` on `par`: the
/// backend's for its plan, in three classes ([`ScratchReq`], #79), and nothing for an empty
/// right-hand side. The stack of [`trsm_with_scratch`] holds it caller-backed on the degree of
/// `par` ([`ScratchReq::caller_backed`]).
pub fn trsm_scratch<T: ComplexField, B: Backend<T>>(
	backend: &B,
	triangular: Triangular,
	n: usize,
	k: usize,
	strides: (isize, isize),
	par: ParShape,
) -> ScratchReq {
	trsm_needs(backend, triangular, n, k, strides, par).0
}

/// [`trsm_scratch`], and the width the call takes it at: its plan's.
fn trsm_needs<T: ComplexField, B: Backend<T>>(
	backend: &B,
	triangular: Triangular,
	n: usize,
	k: usize,
	(rhs_row_stride, rhs_col_stride): (isize, isize),
	par: ParShape,
) -> (ScratchReq, usize) {
	if n == 0 || k == 0 {
		return (ScratchReq::EMPTY, 1);
	}
	let call = lower_call(triangular, n, k, rhs_row_stride, rhs_col_stride);
	let plan = backend.trsm_plan(call, par);
	(
		backend.trsm_scratch(&plan),
		backend.trsm_estimate(&plan).width,
	)
}

/// Whether `stack` holds the scratch of a solve: its [`trsm_scratch`] caller-backed at the
/// width of its plan. What a driver that solves on its own stack checks before it writes.
pub fn trsm_fits<T: ComplexField, B: Backend<T>>(
	backend: &B,
	triangular: Triangular,
	n: usize,
	k: usize,
	strides: (isize, isize),
	par: ParShape,
	stack: &MemStack,
) -> bool {
	let (req, width) = trsm_needs(backend, triangular, n, k, strides, par);
	stack.can_hold(req.caller_backed(width))
}

/// `rhs ← op(tri)⁻¹·rhs`, with `tri` the `triangular` part of a square matrix and `op` the
/// conjugation `conj_tri`, on `backend`, with all working memory taken from `stack`. The entries
/// of `tri` outside the triangle are not read, nor is its diagonal for a unit `triangular`.
///
/// `stack` must hold [`trsm_scratch(backend, triangular, n, k, (rhs.row_stride(),
/// rhs.col_stride()), par.shape())`](trsm_scratch) on the caller-backed route at the degree of
/// `par` ([`.caller_backed(par.degree())`](ScratchReq::caller_backed)); the call takes it at the
/// width of the backend's plan, which is at most that. The call allocates nothing else if the
/// backend keeps its contract. The same call at the same width gives the same bits.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, or when `stack` cannot hold
/// the scratch; both before `rhs` is written.
#[track_caller]
pub fn trsm_with_scratch<T: ComplexField, B: Backend<T>, N: Shape, K: Shape>(
	backend: &B,
	tri: impl AsMatRef<T = T, Rows = N, Cols = N>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
	stack: &mut MemStack,
) {
	let tri = tri.as_mat_ref();
	let mut rhs = rhs;
	let rhs = rhs.as_mat_mut();
	precondition(tri.nrows(), tri.ncols(), rhs.nrows(), rhs.ncols());
	let rhs = rhs.as_dyn_mut().as_dyn_stride_mut();
	crate::probe_hooks::note_stack_check();
	equator::assert!(trsm_fits(
		backend,
		triangular,
		rhs.nrows(),
		rhs.ncols(),
		(rhs.row_stride(), rhs.col_stride()),
		par.shape(),
		stack,
	));
	trsm_imp(
		backend,
		tri.as_dyn().as_dyn_stride(),
		triangular,
		conj_tri,
		rhs,
		par,
		Some(stack),
		false,
	);
}

/// [`trsm_with_scratch`] without its stack check, for a caller that has already checked a
/// bound on this call's scratch: a driver whose public entry checked its plan's bound (#83,
/// proposed in this trial). The views are those of [`trsm_with_scratch`], already of one
/// dynamic shape. The solve runs through [`Backend::trsm_run_prechecked`].
///
/// The caller promises that `stack` holds [`trsm_scratch`] of this call. With
/// `debug_assertions` that is checked, before `rhs` is written; without, a short stack still
/// panics, inside the solve, but parts of `rhs` may already be written.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, before `rhs` is written; when
/// `stack` is short, as above.
#[track_caller]
pub fn trsm_prechecked<T: ComplexField, B: Backend<T>>(
	backend: &B,
	tri: MatRef<'_, T, usize, usize>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par,
	stack: &mut MemStack,
) {
	precondition(tri.nrows(), tri.ncols(), rhs.nrows(), rhs.ncols());
	debug_assert!(trsm_fits(
		backend,
		triangular,
		rhs.nrows(),
		rhs.ncols(),
		(rhs.row_stride(), rhs.col_stride()),
		par.shape(),
		stack,
	));
	trsm_imp(
		backend,
		tri,
		triangular,
		conj_tri,
		rhs,
		par,
		Some(stack),
		true,
	);
}

/// [`trsm_with_scratch`] with working memory the backend finds itself
/// ([`Backend::trsm_run_alloc`]): it may allocate. Code that must not allocate calls
/// [`trsm_with_scratch`] instead.
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, before `rhs` is written.
#[track_caller]
pub fn trsm_with_conj<T: ComplexField, B: Backend<T>, N: Shape, K: Shape>(
	backend: &B,
	tri: impl AsMatRef<T = T, Rows = N, Cols = N>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
) {
	let tri = tri.as_mat_ref();
	let mut rhs = rhs;
	let rhs = rhs.as_mat_mut();
	precondition(tri.nrows(), tri.ncols(), rhs.nrows(), rhs.ncols());
	trsm_imp(
		backend,
		tri.as_dyn().as_dyn_stride(),
		triangular,
		conj_tri,
		rhs.as_dyn_mut().as_dyn_stride_mut(),
		par,
		None,
		false,
	);
}

/// [`trsm_with_conj`] for a triangle whose conjugation is in its type: `tri` may be a view of
/// `T` or of its conjugate (`.conjugate()`, or `.adjoint()` to solve with `Aᴴ`).
///
/// # Example
///
/// Solving `L·x = b` with `L` lower triangular:
///
/// ```
/// use colmat_base::{Par, mat};
/// use colmat_primitives::GenericBackend;
/// use colmat_primitives::trsm::{Triangular, trsm};
/// let l = mat![[2.0, 0.0], [1.0, 4.0]];
/// let mut x = mat![[2.0], [9.0]];
/// trsm(&GenericBackend, &l, Triangular::Lower, &mut x, Par::Seq);
/// assert_eq!(x, mat![[1.0], [2.0]]);
/// ```
///
/// # Panics
///
/// When `tri` is not square or `rhs` has another number of rows, before `rhs` is written.
#[track_caller]
pub fn trsm<
	T: ComplexField,
	B: Backend<T>,
	TriT: Conjugate<Canonical = T>,
	N: Shape,
	K: Shape,
>(
	backend: &B,
	tri: impl AsMatRef<T = TriT, Rows = N, Cols = N>,
	triangular: Triangular,
	rhs: impl AsMatMut<T = T, Rows = N, Cols = K>,
	par: Par,
) {
	let tri = tri.as_mat_ref();
	trsm_with_conj(
		backend,
		tri.canonical(),
		triangular,
		const { Conj::get::<TriT>() },
		rhs,
		par,
	)
}

/// The driver: shapes agree; `Some(stack)` holds [`trsm_scratch`].
#[allow(clippy::too_many_arguments)]
fn trsm_imp<T: ComplexField, B: Backend<T>>(
	backend: &B,
	tri: MatRef<'_, T, usize, usize>,
	triangular: Triangular,
	conj_tri: Conj,
	rhs: MatMut<'_, T, usize, usize>,
	par: Par,
	stack: Option<&mut MemStack>,
	prechecked: bool,
) {
	let (n, k) = (rhs.nrows(), rhs.ncols());
	if n == 0 || k == 0 {
		return;
	}
	// an upper triangle, its rows and columns reversed, is a lower one; the rows of `B` follow
	let (tri, rhs) = if triangular.is_lower() {
		(tri, rhs)
	} else {
		(tri.reverse_rows_and_cols(), rhs.reverse_rows_mut())
	};
	let call = TrsmCall::new(
		n,
		k,
		triangular.is_unit(),
		rhs.row_stride(),
		rhs.col_stride(),
	);
	let plan = backend.trsm_plan(call, par.shape());
	match stack {
		Some(stack) if prechecked => {
			backend.trsm_run_prechecked(&plan, tri, conj_tri, rhs, par, stack)
		},
		Some(stack) => backend.trsm_run(&plan, tri, conj_tri, rhs, par, stack),
		None => backend.trsm_run_alloc(&plan, tri, conj_tri, rhs, par),
	}
}
