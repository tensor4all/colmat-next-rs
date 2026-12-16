//! The leaf of the LU factorization with partial pivoting ([`Backend::lu_leaf_run`], #78; #54
//! stage 3, #60 step 4): a narrow panel factored column by column, with its pivot search.
//!
//! The LU driver recurses down to panels of a few columns (8 for `f64` and `c64`, 16 otherwise,
//! a driver constant) and hands each to the backend's leaf. Its plans, scratch and runs are those
//! of every primitive of [`Backend`].
//!
//! # The contract
//!
//! [`Backend::lu_leaf_run`] factors the columns `start..end` of an `m x n` view `a` in place,
//! with `w = end - start` at most `m`. Column `start + r` has its diagonal at row `r`. For each
//! `r` in `0..w`, in order:
//!
//! - **The pivot** is the **first row** (the smallest index) with the largest
//!   `abs1 = |re| + |im|` among the rows `r..m` of the updated column `start + r`, whatever the
//!   kernel, lane count or layout (§5.5; colmat-rs#105). A NaN is never chosen; when every
//!   candidate is zero or NaN, the pivot is row `r` itself. `trans[r]` is the pivot's offset
//!   from `r`.
//! - **The swap:** the pivot's row is swapped with row `r` across **every column of `a`**, not
//!   only the leaf's (approved on #78: colmat-rs's leaf swaps the whole view it is given).
//! - **The scaling** of the entries below the diagonal of column `start + r`:
//!   - an exactly zero pivot leaves the column unscaled: a singular factor, not an error
//!     (OpenBLAS `getf2_k`);
//!   - a pivot whose modulus is below the smallest normal value divides elementwise, after both
//!     operands are multiplied by the largest one, an exact power of two (`dgetf2`'s `SFMIN`
//!     branch);
//!   - otherwise the entries are multiplied by the pivot's reciprocal.
//! - **The update** of the leaf's later columns, rows `r + 1..m`: `x ← x - l·u` in one fused
//!   multiply-add of the scalar's SIMD provider, on every kernel, so that the factor and the
//!   pivots of near ties do not depend on the layout (see [The scalar leaf](#the-scalar-leaf)).
//!
//! The run returns the number of transpositions that are not the identity, and writes
//! `trans[..w]`; `trans` holds exactly `w` offsets. The columns of `a` outside `start..end` are
//! only swapped. The rest of the contract is that of [`Backend::gemm_run`]: `a` and `trans` are of
//! the plan's call, `stack` holds the plan's scratch and nothing more is allocated, and the same
//! plan and view give the same bits. The leaf runs on the calling thread: its estimate's width is
//! 1.
//!
//! # The kernels
//!
//! Ported from colmat-rs `faer/src/linalg/lu/partial_pivoting/factor.rs` at `45a5be2`
//! (`lu_in_place_unblocked_scalar`, lines 250-318; `lu_in_place_unblocked_row_major` and
//! `copy_panel`, lines 448-487; MIT, faer's notice in `LICENSE-faer`). The SIMD leaf of colmat-rs
//! (`leaf_step_simd`, `lu_in_place_unblocked_simd`, lines 19-228), for real scalars on a
//! column-major panel, is `colmat-kernels`'s: its search reads the lanes of an index register,
//! which only a concrete scalar's register type allows.
//!
//! - **A column-major `a`** (row stride 1) runs the backend's column-major kernel:
//!   [`scalar_leaf`] for [`GenericBackend`](crate::GenericBackend) and for complex scalars,
//!   colmat-rs's SIMD leaf for `NativeBackend`'s `f32` and `f64`.
//! - **A row-major `a`** (`|col_stride| = 1`, `|row_stride| != 1`) under a plan that stages
//!   ([`LuLeafPlan::stages`]; `NativeBackend`'s): the `m x w` panel is copied into a column-major
//!   buffer of the plan's scratch, a row at a time, factored there by the column-major kernel,
//!   and copied back; its row swaps then reach the other columns of `a` as whole-row swaps, which
//!   are contiguous in this layout.
//! - **Otherwise** [`scalar_leaf`] runs on `a` as it is.
//!
//! Every route gives the same pivots and the same bits.
//!
//! # The scalar leaf
//!
//! colmat-rs's scalar leaf updates the panel through a rank-one `matmul`, so its fused rounding
//! came from the product's kernel. Here the update is spelled out (the maintainer on #78): each
//! element is `mul_add(l, -u, x)` of the scalar's SIMD provider, on the instruction set that the
//! scalar's dispatcher selects, applied to one lane. That is the operation colmat-rs's SIMD leaf
//! and its rank-one product apply per lane, so the scalar and SIMD leaves agree bit for bit; it
//! is fused wherever the instruction set has a fused multiply-add.
//!
//! Changed in this trial:
//!
//! - **The staging buffer** comes from the plan's scratch, not from a heap `Vec` sized by the
//!   driver (`row_major_leaf_buffer`), and it is taken uninitialised: every element is written by
//!   the copy before the leaf reads it (#79, "no initialisation that is not needed").
//! - **`trans` holds `usize` offsets** (approved on #78); colmat-rs's leaf is generic over its
//!   index type.
//! - **The inputs are checked before the first write**, so a run panics before it writes when
//!   they do not hold.

use crate::backend::{Backend, Estimate, LuLeafCall};
use crate::mat::MatMut;
use crate::swap::{is_row_major, swap_seq};
use crate::utils::simd::{P, dispatch};
use crate::{ContiguousFwd, Par, ParShape};
use colmat_base::workspace::{CallerBacked, ScratchReq};
use colmat_traits::math_utils::*;
use colmat_traits::pulp::{Simd, WithSimd};
use colmat_traits::{ComplexField, Precision, SimdField, SimdLayout};
use dyn_stack::{MemStack, StackReq};
use reborrow::*;

/// The plan of the leaf ([`run_lu_leaf`]): the call and the parallelism it was made for,
/// whether it stages, and the serial nanoseconds per multiply-add (its serial time is computed
/// when asked for, #83).
///
/// [`GenericBackend`](crate::GenericBackend)'s plan of the leaf, and what another backend embeds
/// in its own when it runs these kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuLeafPlan {
	call: LuLeafCall,
	par: ParShape,
	stage: bool,
	/// serial nanoseconds per multiply-add, as bits (the plan stays `Eq`): the serial time is
	/// computed when asked for (#83)
	ns_per_mac: u64,
	#[cfg(feature = "tuning")]
	kernel: crate::tuning::LuLeafKernel,
}

impl LuLeafPlan {
	/// The plan of `call` on `par`, at `ns_per_mac` serial nanoseconds per multiply-add, staging
	/// a row-major panel when `stage` allows it.
	pub fn new(
		call: LuLeafCall,
		par: ParShape,
		ns_per_mac: f64,
		stage: bool,
	) -> Self {
		let LuLeafCall {
			m,
			start,
			end,
			row_stride,
			col_stride,
			..
		} = call;
		let w = end.saturating_sub(start);
		Self {
			call,
			par,
			stage: stage
				&& w > 0 && m > 0
				&& is_row_major(row_stride, col_stride),
			ns_per_mac: ns_per_mac.to_bits(),
			#[cfg(feature = "tuning")]
			kernel: crate::tuning::LuLeafKernel::Scalar,
		}
	}

	/// [`LuLeafPlan::new`] with backend SIMD availability and an optional forced kernel
	/// override (`tuning` feature, #101).
	///
	/// Forcing [`LuLeafKernel::Scalar`](crate::tuning::LuLeafKernel::Scalar) disables staging
	/// and records `Scalar`. Otherwise, when `has_simd` is true and the panel is column-major
	/// or staged, the plan records `Simd`.
	#[cfg(feature = "tuning")]
	pub fn with_kernel(
		call: LuLeafCall,
		par: ParShape,
		ns_per_mac: f64,
		stage: bool,
		has_simd: bool,
		forced: Option<crate::tuning::LuLeafKernel>,
	) -> Self {
		use crate::tuning::LuLeafKernel;
		let LuLeafCall {
			m,
			start,
			end,
			row_stride,
			col_stride,
			..
		} = call;
		let w = end.saturating_sub(start);
		match forced {
			Some(LuLeafKernel::Scalar) => Self {
				call,
				par,
				stage: false,
				ns_per_mac: ns_per_mac.to_bits(),
				kernel: LuLeafKernel::Scalar,
			},
			None | Some(LuLeafKernel::Simd) => {
				let allow_stage = stage || forced == Some(LuLeafKernel::Simd);
				let staged = allow_stage
					&& w > 0 && m > 0
					&& is_row_major(row_stride, col_stride);
				let kernel = if has_simd && (row_stride == 1 || staged) {
					LuLeafKernel::Simd
				} else {
					LuLeafKernel::Scalar
				};
				Self {
					call,
					par,
					stage: staged,
					ns_per_mac: ns_per_mac.to_bits(),
					kernel,
				}
			},
		}
	}

	/// The leaf kernel this plan runs (`tuning` feature, #101).
	#[cfg(feature = "tuning")]
	#[inline]
	pub fn kernel(&self) -> crate::tuning::LuLeafKernel {
		self.kernel
	}

	/// The call the plan was made for.
	#[inline]
	pub fn call(&self) -> LuLeafCall {
		self.call
	}

	/// The parallelism the plan was made for: a run must have a `Par` of this shape.
	#[inline]
	pub fn par(&self) -> ParShape {
		self.par
	}

	/// Whether the plan copies the panel into a column-major buffer of its scratch.
	#[inline]
	pub fn stages(&self) -> bool {
		self.stage
	}

	/// The serial time, at width 1.
	#[inline]
	pub fn estimate(&self) -> Estimate {
		let serial = colmat_base::utils::cost::serial_time(
			leaf_macs(
				self.call.m,
				self.call.end.saturating_sub(self.call.start),
			),
			f64::from_bits(self.ns_per_mac),
		);
		Estimate::new(serial, 1)
	}

	/// Panics, before anything is written, when `a` is not of the plan's call (its shape and its
	/// strides), `start..end` is not the call's panel or is not a panel of `a` of at most `m`
	/// columns, `trans` does not hold `end - start` offsets, or `par` is not of the plan's
	/// parallelism.
	#[track_caller]
	pub fn check<T>(
		&self,
		a: &MatMut<'_, T, usize, usize>,
		start: usize,
		end: usize,
		trans: &[usize],
		par: &Par<'_>,
	) {
		crate::probe_hooks::note_plan_check();
		let LuLeafCall {
			m,
			n,
			start: s,
			end: e,
			row_stride,
			col_stride,
		} = self.call;
		equator::assert!(all(
			a.nrows() == m,
			a.ncols() == n,
			a.row_stride() == row_stride,
			a.col_stride() == col_stride,
			start == s,
			end == e,
			start <= end,
			end <= n,
			end.saturating_sub(start) <= m,
			trans.len() == end.saturating_sub(start),
			par.shape() == self.par,
		));
	}
}

/// The alignment of the staging buffer: a cache line.
const STAGING_ALIGN: usize = 64;

/// The multiply-adds of a leaf of `w` columns and `m` rows: the rank-one updates of its later
/// columns, `Σ_r (m - r - 1)·(w - r - 1)`, for the cost model.
#[inline]
pub fn leaf_macs(m: usize, w: usize) -> usize {
	(0..w.min(m))
		.map(|r| (m - r - 1).saturating_mul(w - r - 1))
		.fold(0usize, usize::saturating_add)
}

/// The scratch of [`run_lu_leaf`] under `plan`: the column-major staging buffer of `m x w`
/// elements when the plan stages, nothing otherwise, as `per_member`: the leaf runs on one
/// participant, which writes the buffer first (#79).
pub fn lu_leaf_scratch<T: ComplexField>(plan: &LuLeafPlan) -> ScratchReq {
	if plan.stage {
		let LuLeafCall { m, start, end, .. } = plan.call;
		ScratchReq::per_member(StackReq::new_aligned::<T>(
			m * (end - start),
			STAGING_ALIGN,
		))
	} else {
		ScratchReq::EMPTY
	}
}

/// The leaf as `plan` says, without its checks: the columns `start..end` of `a` factored in
/// place, by `col_major` on a column-major `a` or staged panel and by [`scalar_leaf`] otherwise,
/// the staging buffer taken from `stack`, which holds [`lu_leaf_scratch`]. Returns the number of
/// transpositions that are not the identity.
///
/// `col_major(a, start, end, trans)` is the backend's leaf on a column-major `a`, with the
/// contract of the [module documentation](self); [`scalar_leaf`] is one.
///
/// # Panics
///
/// When `stack` cannot hold the caller-backed [`lu_leaf_scratch`] (one participant), before `a`
/// is written.
pub fn run_lu_leaf<T: ComplexField>(
	plan: &LuLeafPlan,
	a: MatMut<'_, T, usize, usize>,
	start: usize,
	end: usize,
	trans: &mut [usize],
	stack: &mut MemStack,
	col_major: impl FnOnce(
		MatMut<'_, T, usize, usize, ContiguousFwd>,
		usize,
		usize,
		&mut [usize],
	) -> usize,
) -> usize {
	let stack =
		CallerBacked::split(stack, &lu_leaf_scratch::<T>(plan), 1).members;
	let stack = MemStack::new(stack);
	let w = end - start;
	if w == 0 {
		return 0;
	}
	let mut a = a;
	if plan.stage {
		let m = a.nrows();
		let (buf, _) = stack.make_aligned_uninit::<T>(m * w, STAGING_ALIGN);
		// `copy_panel`: a row at a time, a contiguous run of `w` elements of `a`; every element
		// of the buffer is written here before the leaf reads it
		for i in 0..m {
			for j in 0..w {
				buf[i + m * j].write(a[(i, start + j)].clone());
			}
		}
		// SAFETY: the loops above wrote every one of the `m * w` elements.
		let buf = unsafe {
			&mut *(buf as *mut [core::mem::MaybeUninit<T>] as *mut [T])
		};
		let mut panel = MatMut::from_column_major_slice_mut(buf, m, w);
		let n_trans = col_major(
			panel
				.rb_mut()
				.try_as_col_major_mut()
				.expect("the staging buffer is column-major"),
			0,
			w,
			trans,
		);
		for i in 0..m {
			for j in 0..w {
				a[(i, start + j)] = panel[(i, j)].clone();
			}
		}
		let n = a.ncols();
		let (left, right) = a.split_at_col_mut(start);
		swap_seq(left, trans, true);
		swap_seq(right.subcols_mut(w, n - end), trans, true);
		return n_trans;
	}
	match a.rb_mut().try_as_col_major_mut() {
		Some(a) => col_major(a, start, end, trans),
		None => scalar_leaf(a, start, end, trans),
	}
}

/// colmat-rs's scalar leaf (`lu_in_place_unblocked_scalar`) on any layout, with the update as an
/// explicit fused multiply-add (see the [module documentation](self#the-scalar-leaf)): the
/// columns `start..end` of `a` factored in place, `trans[..end - start]` written. Returns the
/// number of transpositions that are not the identity.
///
/// The caller has checked the inputs ([`LuLeafPlan::check`]).
pub fn scalar_leaf<T: ComplexField>(
	a: MatMut<'_, T, usize, usize>,
	start: usize,
	end: usize,
	trans: &mut [usize],
) -> usize {
	struct Impl<'a, 't, T> {
		a: MatMut<'a, T, usize, usize>,
		start: usize,
		end: usize,
		trans: &'t mut [usize],
	}
	impl<T: ComplexField> WithSimd for Impl<'_, '_, T> {
		type Output = usize;

		#[inline(always)]
		fn with_simd<S: Simd>(self, simd: S) -> usize {
			let Self {
				mut a,
				start,
				end,
				trans,
			} = self;
			let ctx = P::<T>::ctx(simd);
			// `l·u + x` in lane 0 of the provider's fused multiply-add: the operation of the
			// SIMD leaf and of the rank-one product, element by element
			let fma = |l: &T, u: &T, x: &T| -> T {
				let v = P::<T>::mul_add(
					&ctx,
					P::<T>::splat(&ctx, l),
					P::<T>::splat(&ctx, u),
					P::<T>::splat(&ctx, x),
				);
				let mut out = core::mem::MaybeUninit::<T>::uninit();
				// SAFETY: lane 0 is the only enabled element, and `out` is valid for one
				// write of `T`, aligned.
				unsafe {
					P::<T>::mask_store(
						&ctx,
						P::<T>::mem_mask_between(&ctx, 0, 1),
						out.as_mut_ptr(),
						v,
					);
					out.assume_init()
				}
			};
			let m = a.nrows();
			let mut n_trans = 0;
			for j in start..end {
				let row = j - start;
				let mut argmax = row;
				let mut max = zero::<T::Real>();
				for i in row..m {
					let abs = abs1(&a[(i, j)]);
					if abs > max {
						max = abs;
						argmax = i;
					}
				}
				trans[row] = argmax - row;
				if argmax != row {
					crate::perm::swap_rows_idx(a.rb_mut(), row, argmax);
					n_trans += 1;
				}
				let mut p = a.rb_mut().subcols_mut(start, end - start);
				let pivot = p[(row, row)].clone();
				// an exactly zero pivot column is a singular factor, not a division: OpenBLAS's
				// `getf2_k` leaves the (all zero) column alone instead of scaling it by infinity
				if pivot != zero() {
					if abs(&pivot) >= <T::Real as Precision>::safe_min() {
						let inv = recip(&pivot);
						for i in row + 1..m {
							let x = p[(i, row)].clone();
							p[(i, row)] = x * inv.clone();
						}
					} else {
						// the reciprocal of a subnormal pivot overflows, and the complex
						// quotient forms its squared denominator, so rescale both operands: a
						// power of two keeps the scaling exact (`dgetf2` divides elementwise
						// below `SFMIN`)
						let shift = <T::Real as Precision>::safe_max();
						let pivot = mul_real(&pivot, &shift);
						for i in row + 1..m {
							let x = mul_real(&p[(i, row)], &shift);
							p[(i, row)] = x / pivot.clone();
						}
					}
				}
				for c in row + 1..end - start {
					let u = -p[(row, c)].clone();
					for i in row + 1..m {
						let x = fma(&p[(i, row)], &u, &p[(i, c)]);
						p[(i, c)] = x;
					}
				}
			}
			n_trans
		}
	}
	dispatch::<T, _>(Impl {
		a,
		start,
		end,
		trans,
	})
}

/// The leaf on `backend` with a stack of its plan's scratch, allocated for the call: what a
/// caller without scratch of its own runs. The columns `start..end` of `a` are factored in place
/// on the calling thread (see the [module documentation](self)), and the number of
/// transpositions that are not the identity is returned.
///
/// # Panics
///
/// As [`Backend::lu_leaf_run`].
#[track_caller]
pub fn lu_leaf<T: ComplexField, B: Backend<T>>(
	backend: &B,
	a: MatMut<'_, T, usize, usize>,
	start: usize,
	end: usize,
	trans: &mut [usize],
) -> usize {
	let call = LuLeafCall::new(
		a.nrows(),
		a.ncols(),
		start,
		end,
		a.row_stride(),
		a.col_stride(),
	);
	let plan = backend.lu_leaf_plan(call, ParShape::Seq);
	backend.lu_leaf_run_alloc(&plan, a, start, end, trans, Par::Seq)
}
