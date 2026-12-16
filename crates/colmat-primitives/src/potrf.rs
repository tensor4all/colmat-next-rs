//! The leaf of the Cholesky factorization ([`Backend::potrf_leaf_run`], #60 step 5): `A = L·Lᴴ`
//! of a small Hermitian panel, on its lower triangle, with colmat-rs's dynamic regularization.
//!
//! The Cholesky driver (#54 stage 2) recurses down to diagonal blocks of a few dozen columns and
//! hands each to the backend's leaf. Its plans, scratch and runs are those of every primitive
//! of [`Backend`] (`kernel-selection.md` §7: "the panel (a leaf primitive)"; the maintainer on
//! #60: the leaf is a backend primitive, so that a third-party backend can replace it).
//!
//! # The contract
//!
//! [`Backend::potrf_leaf_run`] factors the lower triangle of an `n x n` `a` in place:
//!
//! - **Read and written:** the lower triangle only, diagonal included. The entries above the
//!   diagonal are neither read nor written.
//! - **On success:** `a`'s lower triangle holds `L`, lower triangular, with `L·Lᴴ = A + E`. `E`
//!   is real and diagonal, and nonzero only at the pivots the regularization replaced, whose
//!   number is [`LeafInfo::regularized`]. Without regularization, `E = 0`.
//! - **Regularization** ([`Regularization`], as colmat-rs's `LltRegularization`): it is on when
//!   `delta > 0` and `epsilon > 0`. A pivot (the real part of the updated diagonal entry) at or
//!   below `epsilon` is replaced by `delta`, and `L[j, j] = sqrt(delta)`.
//! - **On failure:** [`NonPositivePivot`] holds the index of the first pivot that is not
//!   positive (after the regularization, if on), not finite, or whose square root is zero. The
//!   columns before it hold `L`; the entries of the lower triangle from that column on are
//!   unspecified.
//! - **The rest** is that of [`Backend::gemm_run`]: the views are of the plan's call, `stack`
//!   holds the plan's scratch and nothing more is allocated, and the same plan and view give the
//!   same bits. The leaf runs on the calling thread: its estimate's width is 1.
//!
//! # The kernel
//!
//! Ported from colmat-rs `faer/src/linalg/cholesky/ldlt/factor.rs` at `45a5be2`
//! (`simd_cholesky_row_batch`, `simd_cholesky_matrix`, `simd_cholesky`, `leaf_stage` and
//! `cholesky_fallback`, lines 1-480; MIT, faer's notice in `LICENSE-faer`): rows in batches of
//! four registers, each column updated left-looking from the columns before it.
//!
//! - **Column-major `a`** (row stride 1): the SIMD kernel, on every scalar (a `NoSimd` register
//!   holds one element).
//! - **Otherwise:** a plan that stages ([`LeafPlan::stages`]; `NativeBackend`'s) copies the lower
//!   triangle of an `a` of order at most 64 into a column-major buffer of its scratch, runs the
//!   SIMD kernel there and copies it back (colmat-rs#192). Without staging, or above 64, the
//!   scalar kernel runs on `a` as it is.
//!
//! Changed in this trial:
//!
//! - **LLT only.** colmat-rs's kernel serves LDLT too (`is_llt`, the expected signs); here the
//!   LDLT branches are left out, as the maintainer decided on #60. LDLT gets its own leaf, or an
//!   extension of this one, with its driver.
//! - **The regularized diagonal.** colmat-rs scales the whole column, its diagonal included, by
//!   `1 / sqrt(delta)` and so leaves `d / sqrt(delta)` on the diagonal instead of `sqrt(delta)`
//!   (tensor4all/colmat-rs#332). Here a regularized pivot's diagonal entry is set to
//!   `sqrt(delta)` after the scaling. Every other entry, and every entry of an unregularized
//!   factor, is computed as colmat-rs computes it.
//! - **The staging buffer** comes from the plan's scratch, not from a per-thread buffer
//!   (`kernel-selection.md` §11.10), so a nested call stages too; colmat-rs fell back to the
//!   scalar kernel when its buffer was taken. It is taken uninitialised and never filled
//!   (#79, item 6): the copy writes the lower triangle, the only part the kernel reads or
//!   writes (below, #89).
//! - **The batch's diagonal block** (#89, option (i)): colmat-rs updates and scales rows
//!   `start..n` of every column of a row batch, so for the batch's own columns it reads and
//!   writes the strictly upper part of the batch's diagonal block, and its comment ("the kernels
//!   neither read nor write the strict upper one") does not hold for an in-place `a`. Here a
//!   column `j` of the batch runs on rows `j..n` only. Each entry's chain of fused multiply-adds
//!   is unchanged, so the factor keeps its bits.
//! - **The pivots' square roots** (colmat-rs's `D`) are kept in the plan's scratch, not in a
//!   temporary of the caller, and taken uninitialised (#90; #79, item 6): `Roots` holds the
//!   ones written so far, and a root is read only after it is written.

use crate::backend::{Backend, Estimate, PotrfLeafCall};
use crate::mat::MatMut;
use crate::utils::bound::{Dim, IdxInc};
use crate::utils::simd::{P, SimdCtx, SimdOps, dispatch};
use crate::{ContiguousFwd, Par, ParShape};
use colmat_base::workspace::{CallerBacked, ScratchReq};
use colmat_traits::math_utils::*;
use colmat_traits::pulp::{Simd, WithSimd};
use colmat_traits::{ComplexField, SimdField, SimdLayout};
use dyn_stack::{MemStack, StackReq};
use reborrow::*;

/// The dynamic regularization of the leaf, as colmat-rs's `LltRegularization`: a pivot at or
/// below `epsilon` is replaced by `delta`. It is on when both are positive; the default (both
/// zero) is off.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Regularization<R> {
	/// The threshold: a pivot at or below it is replaced.
	pub epsilon: R,
	/// The value a replaced pivot takes.
	pub delta: R,
}

impl<R> Regularization<R> {
	/// The regularization that replaces a pivot at or below `epsilon` by `delta`.
	#[inline]
	pub const fn new(epsilon: R, delta: R) -> Self {
		Self { epsilon, delta }
	}
}

impl<R: colmat_traits::RealField> Default for Regularization<R> {
	/// Off: `epsilon` and `delta` zero.
	#[inline]
	fn default() -> Self {
		Self::new(zero(), zero())
	}
}

/// What a successful leaf reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LeafInfo {
	/// The number of pivots the regularization replaced.
	pub regularized: usize,
}

/// The first pivot of the leaf that is not positive (see the [module documentation](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NonPositivePivot {
	/// Its index, from 0.
	pub index: usize,
}

impl core::fmt::Display for NonPositivePivot {
	fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
		write!(f, "the pivot {} is not positive", self.index)
	}
}

impl core::error::Error for NonPositivePivot {}

/// The widest leaf a plan stages: colmat-rs's `leaf_stage::MAX_DIM`, the default recursion
/// threshold of its LDLT (a driver that sets a wider leaf keeps the scalar kernel above it).
pub const MAX_STAGED: usize = 64;

/// The plan of the leaf ([`run_leaf`]): the call and the parallelism it was made for, whether
/// it stages, and the serial nanoseconds per multiply-add (its serial time is computed when asked
/// for, #83).
///
/// [`GenericBackend`](crate::GenericBackend)'s plan of the leaf, and what another backend
/// embeds in its own when it runs this kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafPlan {
	call: PotrfLeafCall,
	par: ParShape,
	stage: bool,
	/// serial nanoseconds per multiply-add, as bits (the plan stays `Eq`): the serial time is
	/// computed when asked for (#83)
	ns_per_mac: u64,
	#[cfg(feature = "tuning")]
	kernel: crate::tuning::PotrfLeafKernel,
}

impl LeafPlan {
	/// The plan of `call` on `par`, at `ns_per_mac` serial nanoseconds per multiply-add,
	/// staging a leaf that is not column-major when `stage` allows it.
	pub fn new(
		call: PotrfLeafCall,
		par: ParShape,
		ns_per_mac: f64,
		stage: bool,
	) -> Self {
		let n = call.n;
		let stage =
			stage && call.row_stride != 1 && (1..=MAX_STAGED).contains(&n);
		Self {
			call,
			par,
			stage,
			ns_per_mac: ns_per_mac.to_bits(),
			#[cfg(feature = "tuning")]
			kernel: if call.row_stride == 1 || stage {
				crate::tuning::PotrfLeafKernel::Simd
			} else {
				crate::tuning::PotrfLeafKernel::Scalar
			},
		}
	}

	/// [`LeafPlan::new`] with an optional forced kernel override (`tuning` feature, #101).
	///
	/// Forcing [`PotrfLeafKernel::Scalar`](crate::tuning::PotrfLeafKernel::Scalar) disables
	/// staging and runs the scalar leaf; forcing `Simd` uses the SIMD leaf (staging if
	/// non-column-major and `n <= MAX_STAGED`, falling back to scalar if `n > MAX_STAGED`).
	#[cfg(feature = "tuning")]
	pub fn with_forced_kernel(
		call: PotrfLeafCall,
		par: ParShape,
		ns_per_mac: f64,
		stage: bool,
		forced: Option<crate::tuning::PotrfLeafKernel>,
	) -> Self {
		use crate::tuning::PotrfLeafKernel;
		match forced {
			None => Self::new(call, par, ns_per_mac, stage),
			Some(PotrfLeafKernel::Scalar) => Self {
				call,
				par,
				stage: false,
				ns_per_mac: ns_per_mac.to_bits(),
				kernel: PotrfLeafKernel::Scalar,
			},
			Some(PotrfLeafKernel::Simd) => {
				Self::new(call, par, ns_per_mac, true)
			},
		}
	}

	/// The leaf kernel this plan runs (`tuning` feature, #101).
	#[cfg(feature = "tuning")]
	#[inline]
	pub fn kernel(&self) -> crate::tuning::PotrfLeafKernel {
		self.kernel
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> PotrfLeafCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// Whether the plan copies the leaf into a column-major buffer of its scratch.
	#[inline]
	pub fn stages(&self) -> bool {
		self.stage
	}

	/// The serial time, at width 1.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		let serial = colmat_base::utils::cost::serial_time(
			leaf_macs(self.call.n),
			f64::from_bits(self.ns_per_mac),
		);
		Estimate::new(serial, 1)
	}

	/// Panics, before anything is written, when `a` is not of the plan's call (its order and its
	/// strides) or `par` is not of the plan's parallelism.
	#[track_caller]
	pub fn check<T>(&self, a: &MatMut<'_, T, usize, usize>, par: &Par<'_>) {
		crate::probe_hooks::note_plan_check();
		let PotrfLeafCall {
			n,
			row_stride,
			col_stride,
		} = self.call;
		equator::assert!(all(
			a.nrows() == n,
			a.ncols() == n,
			a.row_stride() == row_stride,
			a.col_stride() == col_stride,
			par.shape() == self.par,
		));
	}
}

/// The multiply-adds of a leaf of order `n`: `n³ / 6`, for the cost model.
#[inline]
pub fn leaf_macs(n: usize) -> usize {
	n.saturating_mul(n).saturating_mul(n) / 6
}

/// The column stride of the staging buffer of a leaf of order `n`: `n`, or `n` plus 64 bytes
/// when `n` elements are a multiple of 1 KiB (the stride that crowds L1 sets, as in `trsm`'s
/// staging; colmat-rs `leaf_stage::with_staged`).
pub fn staged_stride<T>(n: usize) -> usize {
	let size = core::mem::size_of::<T>().max(1);
	if (n * size).is_multiple_of(1024) {
		n + 64usize.div_ceil(size)
	} else {
		n
	}
}

/// The scratch of [`run_leaf`] under `plan`: the square roots of the pivots, and the staging
/// buffer when the plan stages, as `per_member`: the leaf runs on one participant, which fills
/// both before it reads them (#79).
pub fn leaf_scratch<T: ComplexField>(plan: &LeafPlan) -> ScratchReq {
	let n = plan.call.n;
	if n == 0 {
		return ScratchReq::EMPTY;
	}
	let roots = StackReq::new::<T::Real>(n);
	ScratchReq::per_member(if plan.stage {
		roots.and(StackReq::new::<T>(staged_stride::<T>(n) * n))
	} else {
		roots
	})
}

/// The leaf as `plan` says, without its checks: `a`'s lower triangle factored in place, the
/// square roots of the pivots and the staging buffer taken from `stack`, which holds
/// [`leaf_scratch`].
///
/// # Panics
///
/// When `stack` cannot hold the caller-backed [`leaf_scratch`] (one participant), before `a`
/// is written.
pub fn run_leaf<T: ComplexField>(
	plan: &LeafPlan,
	a: MatMut<'_, T, usize, usize>,
	regularization: Regularization<T::Real>,
	stack: &mut MemStack,
) -> Result<LeafInfo, NonPositivePivot> {
	let stack = CallerBacked::split(stack, &leaf_scratch::<T>(plan), 1).members;
	let stack = MemStack::new(stack);
	let n = a.nrows();
	if n == 0 {
		return Ok(LeafInfo { regularized: 0 });
	}
	let reg = Reg::of(regularization);
	let (roots, stack) = stack.make_uninit::<T::Real>(n);
	let mut roots = Roots::new(roots);
	let mut a = a;
	#[cfg(feature = "tuning")]
	if plan.kernel == crate::tuning::PotrfLeafKernel::Scalar {
		return scalar_leaf(a, &reg)
			.map(|regularized| LeafInfo { regularized })
			.map_err(|index| NonPositivePivot { index });
	}
	let result = if let Some(a) = a.rb_mut().try_as_col_major_mut() {
		simd_leaf(a, &mut roots, &reg)
	} else if plan.stage {
		let ld = staged_stride::<T>(n);
		// taken uninitialised (#79, item 6): the copy below writes the lower triangle, the only
		// part the kernel reads or writes (#89). No other entry is read, and no reference to one
		// is formed.
		let (buf, _) = stack.make_uninit::<T>(ld * n);
		// SAFETY: `buf` holds `ld * n` elements, with `ld >= n`, so the `n x n` view of column
		// stride `ld` lies inside it; it is exclusively borrowed for the view's life; an element
		// is written before it is read (see above), as the view allows.
		let mut s = unsafe {
			MatMut::from_raw_parts_mut(
				buf.as_mut_ptr() as *mut T,
				n,
				n,
				1,
				ld as isize,
			)
		};
		for j in 0..n {
			for i in j..n {
				// SAFETY: `(i, j)` is inside the view, and no other borrow of it is live.
				unsafe { s.ptr_inbounds_at_mut(i, j).write(a[(i, j)].clone()) };
			}
		}
		let s_cm = s
			.rb_mut()
			.try_as_col_major_mut()
			.expect("the staging buffer is column-major");
		let r = simd_leaf(s_cm, &mut roots, &reg);
		for j in 0..n {
			for i in j..n {
				a[(i, j)] = s[(i, j)].clone();
			}
		}
		r
	} else {
		scalar_leaf(a, &reg)
	};
	result
		.map(|regularized| LeafInfo { regularized })
		.map_err(|index| NonPositivePivot { index })
}

/// The pivots' square roots, in uninitialised scratch (#90; #79, item 6): the first `len`
/// slots hold the roots of the columns `0..len`, written in column order, and only those are read
/// or dropped. A column's root is written when the column is factored, before any read of it:
/// the scaling of the column itself, and of its rows in every later batch.
struct Roots<'a, R> {
	slots: &'a mut [core::mem::MaybeUninit<R>],
	len: usize,
}

impl<'a, R> Roots<'a, R> {
	fn new(slots: &'a mut [core::mem::MaybeUninit<R>]) -> Self {
		Self { slots, len: 0 }
	}

	/// Writes the root of column `j`, the next one.
	///
	/// # Panics
	///
	/// When `j` is not the next column, or past the slots.
	#[inline(always)]
	fn push(&mut self, j: usize, root: R) {
		assert!(j == self.len);
		self.slots[j].write(root);
		self.len = j + 1;
	}

	/// The root of column `j`. Unchecked: the kernel reads a root once per column of every batch,
	/// and a check there costs a measurable share of a small leaf (#90).
	///
	/// # Safety
	///
	/// The root of column `j` has been written (`j < len`).
	#[inline(always)]
	unsafe fn get(&self, j: usize) -> &R {
		debug_assert!(j < self.len);
		// SAFETY: `j < len <= slots.len()` (the caller), and the first `len` slots are
		// initialised (`push`).
		unsafe { self.slots.get_unchecked(j).assume_init_ref() }
	}
}

impl<R> Drop for Roots<'_, R> {
	fn drop(&mut self) {
		for slot in &mut self.slots[..self.len] {
			// SAFETY: the first `len` slots are initialised (`push`), and each is dropped once,
			// here, as `Roots` is dropped once.
			unsafe { slot.assume_init_drop() };
		}
	}
}

/// The regularization as the kernels test it.
struct Reg<R> {
	on: bool,
	epsilon: R,
	delta: R,
}

impl<R: colmat_traits::RealField> Reg<R> {
	fn of(r: Regularization<R>) -> Self {
		Self {
			on: r.delta > zero() && r.epsilon > zero(),
			epsilon: r.epsilon,
			delta: r.delta,
		}
	}

	/// The pivot `diag` after the regularization, and whether it was replaced.
	#[inline(always)]
	fn apply(&self, diag: R) -> (R, bool) {
		if self.on && diag <= self.epsilon {
			(self.delta.clone(), true)
		} else {
			(diag, false)
		}
	}
}

/// `sqrt` of a pivot that passed the regularization, or the error colmat-rs returns: a pivot
/// that is not positive (NaN included), or whose square root is zero or not finite.
#[inline(always)]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN pivot fails, as in colmat-rs
fn root<R: colmat_traits::RealField>(diag: R) -> Option<R> {
	if !(diag > zero()) {
		return None;
	}
	let root = diag.sqrt();
	if root == zero() || !root.is_finite() {
		return None;
	}
	Some(root)
}

// ---------------------------------------------------------------------------------------------
// The SIMD kernel (colmat-rs `simd_cholesky_matrix` and `simd_cholesky_row_batch`)

/// The lower triangle of `a` factored in place, in row batches of four registers; the strictly
/// upper part is neither read nor written (#89).
fn simd_leaf<T: ComplexField>(
	a: MatMut<'_, T, usize, usize, ContiguousFwd, isize>,
	roots: &mut Roots<'_, T::Real>,
	reg: &Reg<T::Real>,
) -> Result<usize, usize> {
	struct Impl<'a, 'r, 's, T: ComplexField> {
		a: MatMut<'a, T, usize, usize, ContiguousFwd, isize>,
		roots: &'r mut Roots<'s, T::Real>,
		reg: &'r Reg<T::Real>,
	}
	impl<T: ComplexField> WithSimd for Impl<'_, '_, '_, T> {
		type Output = Result<usize, usize>;

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
			let Self { a, roots, reg } = self;
			let n = a.ncols();
			// rows in batches of four registers (colmat-rs `simd_cholesky_matrix`)
			let batch = 4 * P::<T>::lanes::<S>();
			let mut a = a;
			let mut count = 0;
			let mut j = 0;
			while j < n {
				let j_next = Ord::min(j + batch, n);
				crate::with_dim!(HEAD, j_next);
				let head = a.rb_mut().submatrix_mut(0, 0, HEAD, HEAD);
				count +=
					row_batch::<T, S>(simd, head, roots, HEAD.idx_inc(j), reg)?;
				j = j_next;
			}
			Ok(count)
		}
	}
	dispatch::<T, _>(Impl { a, roots, reg })
}

/// Rows `start..n` of the `n x n` `a`, on and below its diagonal: the columns before `start`
/// are updated and scaled by their pivots' roots on rows `start..n`, and each column `j` from
/// `start` on is factored on rows `j..n`, its pivot regularized. Returns the number of regularized pivots, or the index of the first
/// failing one (colmat-rs `simd_cholesky_row_batch`, with `is_llt`).
#[inline(always)]
fn row_batch<'N, T: ComplexField, S: Simd>(
	simd: S,
	a: MatMut<'_, T, Dim<'N>, Dim<'N>, ContiguousFwd, isize>,
	roots: &mut Roots<'_, T::Real>,
	start: IdxInc<'N>,
	reg: &Reg<T::Real>,
) -> Result<usize, usize> {
	let mut a = a;
	let n = a.ncols();
	let raw = simd;
	let mut count = 0usize;
	for j in n.indices() {
		// The rows of column `j` the batch updates: `start..n` for a column before the batch,
		// and `j..n` for one of the batch's own columns, so that the strictly upper part of the
		// batch's diagonal block is neither read nor written (#89, option (i)). colmat-rs runs
		// every column on rows `start..n`. Each entry's chain of fused multiply-adds is the same
		// either way, as the entries are independent of each other.
		let first: IdxInc<'N> = if *j >= *start { j.into() } else { start };
		crate::with_dim!(ROWS, *n - *first);
		let simd = SimdCtx::<T, S>::new_force_mask(raw, ROWS);
		let (indices, tail) = simd.indices();
		let Some(tail) = tail else {
			unreachable!("a forced mask has a tail")
		};
		crate::with_dim!(LEFT, *j);
		let (a_0, aj) = a.rb_mut().split_at_col_mut(j.into());
		let a_0 = a_0.rb().as_col_shape(LEFT);
		let a10 = a_0.subrows(first, ROWS);
		let mut aj = aj.col_mut(0).subrows_mut(first, ROWS);
		{
			let mut aj = aj.rb_mut();
			let mut iter = indices.clone();
			let i0 = iter.next();
			let i1 = iter.next();
			let i2 = iter.next();
			let neg = |k| P::<T>::splat(&simd.ctx, &(-a_0[(j, k)].conj()));
			match (i0, i1, i2) {
				(None, None, None) => {
					let mut aij = simd.read(aj.rb(), tail);
					for k in LEFT.indices() {
						let ak = a10.col(k);
						let ajk = neg(k);
						aij = simd.mul_add(ajk, simd.read(ak, tail), aij);
					}
					simd.write(aj.rb_mut(), tail, aij);
				},
				(Some(i0), None, None) => {
					let mut a0j = simd.read(aj.rb(), i0);
					let mut aij = simd.read(aj.rb(), tail);
					for k in LEFT.indices() {
						let ak = a10.col(k);
						let ajk = neg(k);
						a0j = simd.mul_add(ajk.clone(), simd.read(ak, i0), a0j);
						aij = simd.mul_add(ajk, simd.read(ak, tail), aij);
					}
					simd.write(aj.rb_mut(), i0, a0j);
					simd.write(aj.rb_mut(), tail, aij);
				},
				(Some(i0), Some(i1), None) => {
					let mut a0j = simd.read(aj.rb(), i0);
					let mut a1j = simd.read(aj.rb(), i1);
					let mut aij = simd.read(aj.rb(), tail);
					for k in LEFT.indices() {
						let ak = a10.col(k);
						let ajk = neg(k);
						a0j = simd.mul_add(ajk.clone(), simd.read(ak, i0), a0j);
						a1j = simd.mul_add(ajk.clone(), simd.read(ak, i1), a1j);
						aij = simd.mul_add(ajk, simd.read(ak, tail), aij);
					}
					simd.write(aj.rb_mut(), i0, a0j);
					simd.write(aj.rb_mut(), i1, a1j);
					simd.write(aj.rb_mut(), tail, aij);
				},
				(Some(i0), Some(i1), Some(i2)) => {
					let mut a0j = simd.read(aj.rb(), i0);
					let mut a1j = simd.read(aj.rb(), i1);
					let mut a2j = simd.read(aj.rb(), i2);
					let mut aij = simd.read(aj.rb(), tail);
					for k in LEFT.indices() {
						let ak = a10.col(k);
						let ajk = neg(k);
						a0j = simd.mul_add(ajk.clone(), simd.read(ak, i0), a0j);
						a1j = simd.mul_add(ajk.clone(), simd.read(ak, i1), a1j);
						a2j = simd.mul_add(ajk.clone(), simd.read(ak, i2), a2j);
						aij = simd.mul_add(ajk, simd.read(ak, tail), aij);
					}
					simd.write(aj.rb_mut(), i0, a0j);
					simd.write(aj.rb_mut(), i1, a1j);
					simd.write(aj.rb_mut(), i2, a2j);
					simd.write(aj.rb_mut(), tail, aij);
				},
				_ => unreachable!("a batch is four registers"),
			}
		}
		let mut regularized = None;
		if *j >= *start {
			// row `j` is the first of the column's rows
			let j_row = ROWS.idx(0);
			let (diag, replaced) = reg.apply(aj[j_row].real());
			count += replaced as usize;
			let Some(root) = root(diag) else {
				return Err(*j);
			};
			if replaced {
				regularized = Some(j_row);
			}
			roots.push(*j, root);
		}
		// SAFETY: column `j`'s root is written: above when `j >= start`, and otherwise when its
		// own batch ran, which returned before this one had it failed.
		let inv =
			P::<T>::splat_real(&simd.ctx, &unsafe { roots.get(*j) }.recip());
		let mul =
			|x| <P<T> as SimdField<T>>::mul_real(&simd.ctx, x, inv.clone());
		{
			let mut aj = aj.rb_mut();
			for i in indices.clone() {
				let aij = simd.read(aj.rb(), i);
				simd.write(aj.rb_mut(), i, mul(aij));
			}
			let aij = simd.read(aj.rb(), tail);
			simd.write(aj.rb_mut(), tail, mul(aij));
		}
		// colmat-rs#332: the scaling left `d / sqrt(delta)` on the diagonal
		if let Some(j_row) = regularized {
			// SAFETY: written above, as `j >= start` here.
			aj[j_row] = unsafe { roots.get(*j) }.to_cplx();
		}
	}
	Ok(count)
}

// ---------------------------------------------------------------------------------------------
// The scalar kernel (colmat-rs `cholesky_fallback`, with `is_llt`)

fn scalar_leaf<T: ComplexField>(
	a: MatMut<'_, T, usize, usize>,
	reg: &Reg<T::Real>,
) -> Result<usize, usize> {
	let n = a.nrows();
	let mut a = a;
	let mut count = 0;
	for j in 0..n {
		for i in j..n {
			let mut sum = zero::<T>();
			for k in 0..j {
				sum += a[(j, k)].conj() * a[(i, k)].clone();
			}
			a[(i, j)] = a[(i, j)].clone() - sum;
		}
		let (diag, replaced) = reg.apply(a[(j, j)].real());
		count += replaced as usize;
		let Some(root) = root(diag) else {
			return Err(j);
		};
		let inv = root.recip();
		for i in j..n {
			a[(i, j)] = a[(i, j)].mul_real(&inv);
		}
		// colmat-rs#332: the scaling left `d / sqrt(delta)` on the diagonal
		if replaced {
			a[(j, j)] = root.to_cplx();
		}
	}
	Ok(count)
}

/// The leaf on `backend` with a stack of its plan's scratch, allocated for the call: what a
/// caller without scratch of its own runs. `a`'s lower triangle is factored in place on the
/// calling thread (see the [module documentation](self)).
pub fn potrf_leaf<T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	regularization: Regularization<T::Real>,
) -> Result<LeafInfo, NonPositivePivot> {
	let call = PotrfLeafCall::new(a.nrows(), a.row_stride(), a.col_stride());
	equator::assert!(a.nrows() == a.ncols());
	let plan = backend.potrf_leaf_plan(call, ParShape::Seq);
	backend.potrf_leaf_run_alloc(&plan, a, regularization, Par::Seq)
}

#[cfg(test)]
mod tests {
	use super::Roots;
	use alloc::rc::Rc;
	use core::mem::MaybeUninit;

	/// [`Roots`] drops the roots it holds, and only those: a failing pivot leaves the later
	/// slots unwritten.
	#[test]
	fn roots_drop_what_was_written() {
		let token = Rc::new(());
		let mut slots = [const { MaybeUninit::<Rc<()>>::uninit() }; 5];
		{
			let mut roots = Roots::new(&mut slots);
			for j in 0..3 {
				roots.push(j, token.clone());
			}
			// SAFETY: column 2's root is written.
			assert!(Rc::ptr_eq(unsafe { roots.get(2) }, &token));
			assert!(Rc::strong_count(&token) == 4);
		}
		assert!(Rc::strong_count(&token) == 1);
	}

	/// The roots are written in column order.
	#[cfg(feature = "std")]
	#[test]
	fn roots_are_written_in_column_order() {
		let mut slots = [const { MaybeUninit::<f64>::uninit() }; 4];
		let mut roots = Roots::new(&mut slots);
		roots.push(0, 1.0);
		let skipped =
			std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
				roots.push(2, 2.0);
			}));
		assert!(skipped.is_err());
	}
}
