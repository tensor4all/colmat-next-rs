//! The column-major LU leaf of `NativeBackend` (#78): colmat-rs's SIMD leaf for `f32` and `f64`,
//! and the scalar leaf of [`colmat_primitives::lu`] for `c32` and `c64`.
//!
//! Ported from colmat-rs `faer/src/linalg/lu/partial_pivoting/factor.rs` at `45a5be2`
//! (`first_of_max`, `leaf_step_simd` and `lu_in_place_unblocked_simd`, lines 19-228; MIT, faer's
//! notice in `LICENSE-faer`). In one SIMD pass per column, a step scales the pivot column,
//! applies the rank-one update to the leaf's later columns, and searches the next column for its
//! pivot.
//!
//! The search keeps, per lane, the largest `abs1` seen and the first row at which the lane saw
//! it, so the smallest row among the lanes tied at the maximum is the scalar search's choice,
//! whatever the lane count (`first_of_max`; colmat-rs#105). That reads the lanes of an index
//! register, so the kernel is written for the concrete register types of `f32` and `f64` here,
//! not on the generic provider. Complex scalars keep the scalar leaf, as in colmat-rs (approved
//! on #78, question 3).
//!
//! Changed in this trial:
//!
//! - **The tail register's search** selects the tail's lanes before it compares, because a masked
//!   read of this trial's providers leaves the other lanes unspecified (colmat-rs's read zeroed
//!   them). A lane past the column then holds zero, which never beats the running maximum.
//! - Registers are reached through [`SimdCtx`] and the provider's functions, as in the other
//!   ported kernels.

use colmat_base::ContiguousFwd;
use colmat_base::col::ColMut;
use colmat_base::mat::MatMut;
use colmat_base::row::RowRef;
use colmat_base::utils::bound::Dim;
use colmat_base::utils::simd::{P, SimdCtx, SimdOps, dispatch};
use colmat_base::{c32, c64};
use colmat_primitives::lu::scalar_leaf;
use colmat_traits::pulp::{Simd, WithSimd, bytemuck};
use colmat_traits::{
	ComplexField, IndexCore, Precision, SimdField, SimdLayout,
};
use reborrow::*;

/// The leaf of `NativeBackend` on a column-major `a`: the columns `start..end` factored in place
/// (the contract of [`colmat_primitives::lu`]); returns the number of transpositions that are not
/// the identity.
pub(crate) trait ColMajorLeaf: ComplexField {
	/// Whether this scalar uses a SIMD column-major leaf (true for `f32` and `f64`, false for
	/// complex types).
	#[cfg(feature = "tuning")]
	const HAS_SIMD: bool;

	fn col_major_leaf(
		a: MatMut<'_, Self, usize, usize, ContiguousFwd>,
		start: usize,
		end: usize,
		trans: &mut [usize],
	) -> usize;
}

#[cfg(feature = "tuning")]
#[inline]
pub(crate) fn scalar_col_major_leaf<T: ComplexField>(
	a: MatMut<'_, T, usize, usize, ContiguousFwd>,
	start: usize,
	end: usize,
	trans: &mut [usize],
) -> usize {
	scalar_leaf(a.as_dyn_stride_mut(), start, end, trans)
}

impl ColMajorLeaf for c64 {
	#[cfg(feature = "tuning")]
	const HAS_SIMD: bool = false;

	#[inline]
	fn col_major_leaf(
		a: MatMut<'_, Self, usize, usize, ContiguousFwd>,
		start: usize,
		end: usize,
		trans: &mut [usize],
	) -> usize {
		scalar_leaf(a.as_dyn_stride_mut(), start, end, trans)
	}
}

impl ColMajorLeaf for c32 {
	#[cfg(feature = "tuning")]
	const HAS_SIMD: bool = false;

	#[inline]
	fn col_major_leaf(
		a: MatMut<'_, Self, usize, usize, ContiguousFwd>,
		start: usize,
		end: usize,
		trans: &mut [usize],
	) -> usize {
		scalar_leaf(a.as_dyn_stride_mut(), start, end, trans)
	}
}

macro_rules! simd_leaf {
	($ty:ty, $index:ty) => {
		impl ColMajorLeaf for $ty {
			#[cfg(feature = "tuning")]
			const HAS_SIMD: bool = true;

			#[inline]
			fn col_major_leaf(
				a: MatMut<'_, Self, usize, usize, ContiguousFwd>,
				start: usize,
				end: usize,
				trans: &mut [usize],
			) -> usize {
				// colmat-rs `lu_in_place_unblocked_simd`
				if start == end {
					return 0;
				}
				let mut a = a;
				let m = a.nrows();
				let mut n_trans = 0;
				let mut imax = {
					let col = a.rb_mut().col_mut(start);
					let empty =
						MatMut::from_column_major_slice_mut(&mut [], m, 0)
							.try_as_col_major_mut()
							.expect("an empty column-major view");
					step(col, empty, RowRef::from_slice(&[]), None, true)
				};
				for j in start..end {
					let row = j - start;
					trans[row] = imax - row;
					if imax != row {
						colmat_base::perm::swap_rows_idx(
							a.rb_mut().as_dyn_stride_mut(),
							row,
							imax,
						);
						n_trans += 1;
					}
					let panel = a.rb_mut().subcols_mut(j, end - j);
					let (top, bottom) = panel.split_at_row_mut(row + 1);
					let top = top.rb();
					let pivot = top[(row, 0)];
					let (mut lhs, rest) = bottom.split_at_col_mut(1);
					let mut inv = None;
					// an exactly zero pivot column is a singular factor, not a division:
					// OpenBLAS's `getf2_k` leaves the (all zero) column alone
					if pivot != 0.0 {
						if pivot.abs() >= <$ty as Precision>::safe_min() {
							inv = Some(pivot.recip());
						} else {
							// see the scalar leaf: a subnormal pivot divides elementwise,
							// both operands rescaled by a power of two
							let shift = <$ty as Precision>::safe_max();
							let pivot = pivot * shift;
							for i in 0..lhs.nrows() {
								lhs[(i, 0)] = (lhs[(i, 0)] * shift) / pivot;
							}
						}
					}
					let urow = top.row(row).subcols(1, end - j - 1);
					let next = step(lhs.col_mut(0), rest, urow, inv, false);
					imax = row + 1 + next;
				}
				n_trans
			}
		}

		/// One column step on contiguous columns (colmat-rs `leaf_step_simd`): `lhs` scaled by
		/// `inv` when given, then `rest[.., c] -= lhs·urow[c]` for every column of `rest`, and the
		/// first row of `rest[.., 0]` with the largest `abs1` returned (the next pivot, found
		/// while that column is written). With `search_lhs`, only the search of `lhs` runs: the
		/// first column of a leaf.
		#[inline]
		fn step(
			lhs: ColMut<'_, $ty, usize, ContiguousFwd>,
			rest: MatMut<'_, $ty, usize, usize, ContiguousFwd>,
			urow: RowRef<'_, $ty, usize>,
			inv: Option<$ty>,
			search_lhs: bool,
		) -> usize {
			struct Impl<'a, 'M, 'N> {
				lhs: ColMut<'a, $ty, Dim<'M>, ContiguousFwd>,
				rest: MatMut<'a, $ty, Dim<'M>, Dim<'N>, ContiguousFwd>,
				urow: RowRef<'a, $ty, Dim<'N>>,
				inv: Option<$ty>,
				search_lhs: bool,
			}
			impl WithSimd for Impl<'_, '_, '_> {
				type Output = usize;

				#[inline(always)]
				fn with_simd<S: Simd>(self, simd: S) -> usize {
					type Pr = P<$ty>;
					let Self {
						mut lhs,
						mut rest,
						urow,
						inv,
						search_lhs,
					} = self;
					let m = lhs.nrows();
					let n = rest.ncols();
					let simd = SimdCtx::<$ty, S>::new(simd, m);
					let ctx = &simd.ctx;
					let (body, tail) = simd.indices();
					let inc = <Pr as SimdLayout<$ty>>::index_splat(
						ctx,
						<$index as IndexCore>::truncate(simd.lanes()),
					);
					let iota = <Pr as SimdLayout<$ty>>::iota(ctx);
					let zero = simd.zero();
					let mut best_val = zero;
					let mut best_idx = <Pr as SimdLayout<$ty>>::index_splat(
						ctx,
						<$index as IndexCore>::truncate(0),
					);
					// the running maximum of each lane, and the first row it was seen at; the
					// tail's lanes past the column are zeroed first (see the module docs)
					let mut track = |x, idx, in_tail: bool| {
						let mut v = <Pr as SimdField<$ty>>::abs1(ctx, x);
						if in_tail {
							v = <Pr as SimdLayout<$ty>>::select(
								ctx,
								simd.tail_mask(),
								v,
								zero,
							);
						}
						let better = <Pr as SimdField<$ty>>::greater_than(
							ctx, v, best_val,
						);
						best_val = <Pr as SimdLayout<$ty>>::select(
							ctx, better, v, best_val,
						);
						best_idx = <Pr as SimdLayout<$ty>>::index_select(
							ctx, better, idx, best_idx,
						);
					};
					if let Some(inv) = inv {
						let inv = simd.splat(&inv);
						for i in body.clone() {
							let x = simd.read(lhs.rb(), i);
							simd.write(lhs.rb_mut(), i, simd.mul(x, inv));
						}
						if let Some(i) = tail {
							let x = simd.read(lhs.rb(), i);
							simd.write(lhs.rb_mut(), i, simd.mul(x, inv));
						}
					}
					if search_lhs {
						let mut idx = iota;
						for i in body.clone() {
							track(simd.read(lhs.rb(), i), idx, false);
							idx = <Pr as SimdLayout<$ty>>::index_add(
								ctx, idx, inc,
							);
						}
						if let Some(i) = tail {
							track(simd.read(lhs.rb(), i), idx, true);
						}
						return first_of_max::<S>(ctx, best_val, best_idx);
					}
					let lhs = lhs.rb();
					// `x - l·u` in one fused multiply-add: the rounding of the scalar leaf, so the
					// factor and the pivots of near ties do not depend on the layout
					for j in n.indices() {
						let u = simd.splat(&-urow[j]);
						let mut dst = rest.rb_mut().col_mut(j);
						let first = *j == 0;
						let mut idx = iota;
						for i in body.clone() {
							let x = simd.mul_add(
								simd.read(lhs, i),
								u,
								simd.read(dst.rb(), i),
							);
							simd.write(dst.rb_mut(), i, x);
							if first {
								track(x, idx, false);
								idx = <Pr as SimdLayout<$ty>>::index_add(
									ctx, idx, inc,
								);
							}
						}
						if let Some(i) = tail {
							let x = simd.mul_add(
								simd.read(lhs, i),
								u,
								simd.read(dst.rb(), i),
							);
							simd.write(dst.rb_mut(), i, x);
							if first {
								track(x, idx, true);
							}
						}
					}
					if *n == 0 {
						0
					} else {
						first_of_max::<S>(ctx, best_val, best_idx)
					}
				}
			}

			/// The first row of the largest `abs1` among the lanes (colmat-rs `first_of_max`):
			/// each lane holds the first row at which it saw its maximum, so the smallest tied
			/// row is the column's first. 0 when every value is zero or NaN.
			#[inline(always)]
			fn first_of_max<S: Simd>(
				ctx: &<P<$ty> as SimdLayout<$ty>>::Ctx<S>,
				val: <P<$ty> as SimdLayout<$ty>>::Vec<S>,
				idx: <P<$ty> as SimdLayout<$ty>>::IndexVec<S>,
			) -> usize {
				type Pr = P<$ty>;
				let best = <Pr as SimdField<$ty>>::reduce_max(ctx, val);
				let is_best = <Pr as SimdField<$ty>>::greater_than_or_equal(
					ctx,
					val,
					<Pr as SimdLayout<$ty>>::splat(ctx, &best),
				);
				let tied = <Pr as SimdLayout<$ty>>::index_select(
					ctx,
					is_best,
					idx,
					<Pr as SimdLayout<$ty>>::index_splat(
						ctx,
						<$index as IndexCore>::MAX,
					),
				);
				let lanes = bytemuck::cast_slice::<_, $index>(
					core::slice::from_ref(&tied),
				);
				lanes.iter().map(|i| i.zx()).min().unwrap_or(0)
			}

			colmat_base::with_dim!(M, lhs.nrows());
			colmat_base::with_dim!(N, rest.ncols());
			dispatch::<$ty, _>(Impl {
				lhs: lhs.as_row_shape_mut(M),
				rest: rest.as_shape_mut(M, N),
				urow: urow.as_col_shape(N),
				inv,
				search_lhs,
			})
		}
	};
}

mod f64_leaf {
	use super::*;
	simd_leaf!(f64, u64);
}

mod f32_leaf {
	use super::*;
	simd_leaf!(f32, u32);
}
