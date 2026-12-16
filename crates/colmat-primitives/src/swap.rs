//! Row transpositions ([`Backend::swap_rows_run`], #78; #54 stage 3, #60 step 4): a sequence of
//! row swaps applied to every column of a matrix, as the LU factorization with partial pivoting
//! applies its pivots.
//!
//! The LU driver runs it in two places: in the swap stage of a level of its recursion, on the
//! columns left and right of a node, and inside the trailing update, where each member swaps the
//! rows of its own column chunk before it solves that chunk. Its plans, scratch and runs are
//! those of every primitive of [`Backend`].
//!
//! # The contract
//!
//! [`Backend::swap_rows_run`] applies `trans` to an `m x n` `mat`:
//!
//! - **What it does:** for `j` in `0..trans.len()`, in order, row `j` is swapped with row
//!   `j + trans[j]`, on every column of `mat`. An offset of 0 leaves the row in place.
//! - **`trans`** holds `usize` offsets, colmat-rs's form; `j + trans[j] < m` for every `j`, so
//!   `trans.len() <= m`. colmat-rs's driver is generic over its index type; the LU driver here
//!   converts, and the primitive takes `usize` (approved on #78).
//! - **The same bits on every walk and width:** a swap moves bits and computes nothing, so every
//!   layout, every team width and every split of the columns gives the same result.
//! - **Scratch:** none.
//! - **On a team** the columns are split over the participants of `par`: the driver chooses the
//!   width it wants (colmat-rs's `swap_stage_width`, the `lu_swap` rate against 1 or 4 sections,
//!   `kernel-selection.md` §11.11) and hands it in as `par`. The plan's estimate reports the
//!   serial time of the swaps at the `lu_swap` rate (§12 row 15), and the width `par` allows.
//! - **The rest** is that of [`Backend::gemm_run`]: the view and `trans` are of the plan's call,
//!   nothing is allocated, the call runs on the participants of `par` only, and it panics before
//!   it writes when an input does not hold.
//!
//! # The kernel
//!
//! Ported from colmat-rs `faer/src/linalg/lu/partial_pivoting/factor.rs` at `45a5be2`
//! (`swap_elems`, lines 5-18, and `apply_transpositions`, lines 413-437; the team split of the
//! swap stage, lines 819-857; MIT, faer's notice in `LICENSE-faer`). The plan chooses the walk by
//! the layout, as colmat-rs does:
//!
//! - **row-major** `mat` (`|col_stride| = 1`, `|row_stride| != 1`): whole rows, each a contiguous
//!   run (tensor4all/faer#314);
//! - **otherwise:** a column at a time, `trans.len()` element swaps per column.
//!
//! A team of `width` splits the columns into contiguous chunks of `ceil(n / width)` columns, one
//! per job, each walked as above.
//!
//! Changed in this trial:
//!
//! - **The width** reaches the primitive as `par`; colmat-rs's swap stage chose it inside the
//!   recursion (`swap_stage_width`), which is driver knowledge here (§11.11).
//! - **`trans` is checked before the first swap**, so a run panics before it writes when an
//!   offset reaches past the last row; colmat-rs's column walk checked each index only in debug
//!   builds.
//! - **The column split** is `ceil(n / width)` columns per chunk, the split of the team
//!   operations of this trial (`par_col_chunks_mut`), where colmat-rs used
//!   `par_col_partition_mut`. A swap computes nothing, so the split does not change the bits.

use crate::backend::{Backend, Estimate, SwapRowsCall};
use crate::col::ColMut;
use crate::mat::MatMut;
use crate::{Par, ParShape};
use colmat_traits::ComplexField;
use reborrow::*;

/// The plan of the row transpositions ([`run_swap`]): the call and the parallelism it was made
/// for, the walk, the width and the serial time.
///
/// [`GenericBackend`](crate::GenericBackend)'s plan of `swap_rows`, and what another backend
/// embeds in its own when it runs this kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapPlan {
	call: SwapRowsCall,
	par: ParShape,
	row_major: bool,
	width: usize,
	serial: core::time::Duration,
}

impl SwapPlan {
	/// The plan of `call` on `par`, at `ns_per_swap` serial nanoseconds per element swap (the
	/// `lu_swap` rate of the scalar).
	pub fn new(call: SwapRowsCall, par: ParShape, ns_per_swap: f64) -> Self {
		let SwapRowsCall {
			n,
			len,
			row_stride,
			col_stride,
			..
		} = call;
		let serial = colmat_base::utils::cost::serial_time(
			len.saturating_mul(n),
			ns_per_swap,
		);
		Self {
			call,
			par,
			row_major: is_row_major(row_stride, col_stride),
			width: split(n, par.degree()).1,
			serial,
		}
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> SwapRowsCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// Whether the plan walks whole rows (a row-major `mat`) rather than a column at a time.
	#[inline]
	pub fn row_major(&self) -> bool {
		self.row_major
	}

	/// The serial time, and the width the columns are split over: the number of chunks of
	/// `ceil(n / degree)` columns, 1 on one thread or for fewer than two columns.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		Estimate::new(self.serial, self.width)
	}

	/// Panics, before anything is written, when `mat` is not of the plan's call (its shape and
	/// its strides), `trans` is not of its length or holds an offset past the last row, or `par`
	/// is not of the plan's parallelism.
	#[track_caller]
	pub fn check<T>(
		&self,
		mat: &MatMut<'_, T, usize, usize>,
		trans: &[usize],
		par: &Par<'_>,
	) {
		crate::probe_hooks::note_plan_check();
		let SwapRowsCall {
			m,
			n,
			len,
			row_stride,
			col_stride,
		} = self.call;
		equator::assert!(all(
			mat.nrows() == m,
			mat.ncols() == n,
			mat.row_stride() == row_stride,
			mat.col_stride() == col_stride,
			trans.len() == len,
			par.shape() == self.par,
		));
		// the swaps below index without bounds checks: row `j + trans[j]` must exist
		if let Some((j, &t)) = trans
			.iter()
			.enumerate()
			.find(|&(j, &t)| j >= m || t >= m - j)
		{
			panic!(
				"swap_rows: trans[{j}] = {t} reaches past the last row ({m} rows)"
			);
		}
	}
}

/// Whether strides `(row_stride, col_stride)` are row-major (`|col_stride| = 1`,
/// `|row_stride| != 1`): the layout that colmat-rs's `apply_transpositions` walks by whole rows
/// (tensor4all/faer#314). A contiguous view of one row or one column has a unit stride on both
/// sides and counts as column-major.
#[inline]
pub fn is_row_major(row_stride: isize, col_stride: isize) -> bool {
	col_stride.unsigned_abs() == 1 && row_stride.unsigned_abs() != 1
}

/// The transpositions as `plan` says, without its checks: `trans` applied to every column of
/// `mat`, the columns split over `par`.
///
/// The caller has checked `mat`, `trans` and `par` against `plan` ([`SwapPlan::check`]): the
/// swaps index without bounds checks.
pub fn run_swap<T: ComplexField>(
	plan: &SwapPlan,
	mat: MatMut<'_, T, usize, usize>,
	trans: &[usize],
	par: Par<'_>,
) {
	let n = mat.ncols();
	if trans.is_empty() || n == 0 || mat.nrows() == 0 {
		return;
	}
	let row_major = plan.row_major;
	let swap =
		|mat: MatMut<'_, T, usize, usize>| swap_seq(mat, trans, row_major);
	let (chunk, jobs) = split(n, par.degree());
	if jobs < 2 {
		return swap(mat);
	}
	crate::utils::thread::for_each(
		par,
		jobs,
		mat.par_col_chunks_mut(chunk),
		swap,
	);
}

/// The split of `n` columns over a team of `degree`: chunks of `ceil(n / degree)` columns, and
/// their number. One chunk of every column below two columns or participants.
#[inline]
fn split(n: usize, degree: usize) -> (usize, usize) {
	if n < 2 || degree < 2 {
		return (n.max(1), 1);
	}
	let chunk = n.div_ceil(degree);
	(chunk, n.div_ceil(chunk))
}

/// colmat-rs's `apply_transpositions` on one thread: whole rows for a row-major `mat`, a column
/// at a time otherwise.
pub(crate) fn swap_seq<T>(
	mut mat: MatMut<'_, T, usize, usize>,
	trans: &[usize],
	row_major: bool,
) {
	if row_major {
		for (j, &t) in trans.iter().enumerate() {
			crate::perm::swap_rows_idx(mat.rb_mut(), j, j + t);
		}
		return;
	}
	for c in 0..mat.ncols() {
		let mut col = mat.rb_mut().col_mut(c);
		for (j, &t) in trans.iter().enumerate() {
			// SAFETY: `SwapPlan::check` found `j + t < m` for every `j`, and `j < m` follows.
			unsafe { swap_elems(col.rb_mut(), j, j + t) };
		}
	}
}

/// Swaps the elements `i` and `j` of `col` (colmat-rs's `swap_elems`).
///
/// # Safety
///
/// `i` and `j` are below `col.nrows()`.
#[inline]
unsafe fn swap_elems<T>(col: ColMut<'_, T, usize>, i: usize, j: usize) {
	debug_assert!(i < col.nrows() && j < col.nrows());
	let rs = col.row_stride();
	let col = col.as_ptr_mut();
	// SAFETY: both offsets are of elements of `col` (the caller's bounds), which `col` borrows
	// mutably; `ptr::swap` allows `a == b`.
	unsafe {
		let a = col.offset(i as isize * rs);
		let b = col.offset(j as isize * rs);
		core::ptr::swap(a, b);
	}
}

/// The transpositions with the plan made here, on `par`: `plan` for `mat`'s shape and strides
/// and `par`'s shape, then [`Backend::swap_rows_run_alloc`]. What a caller without a plan of its
/// own calls.
///
/// # Panics
///
/// As [`Backend::swap_rows_run`], when an offset of `trans` reaches past the last row.
#[track_caller]
pub fn swap_rows<T: ComplexField, B: Backend<T>>(
	backend: &B,
	mat: MatMut<'_, T, usize, usize>,
	trans: &[usize],
	par: Par<'_>,
) {
	let call = SwapRowsCall::new(
		mat.nrows(),
		mat.ncols(),
		trans.len(),
		mat.row_stride(),
		mat.col_stride(),
	);
	let plan = backend.swap_rows_plan(call, par.shape());
	backend.swap_rows_run_alloc(&plan, mat, trans, par)
}
